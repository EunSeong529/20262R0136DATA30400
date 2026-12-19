"""Prepare candidate features without accessing any relevance labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from lexical_candidates import save_array
from run_bm25 import BASE
from run_dense import setup


PER_SOURCE = 64


@torch.inference_mode()
def semantic_search(reviews, products):
    """Compute query-to-product scores and product-to-query neighborhood statistics."""
    q = F.normalize(torch.from_numpy(reviews).cuda().mean(dim=1), dim=1)
    p = torch.from_numpy(products).cuda()
    scores, indices = [], []
    reverse = torch.full((p.shape[0], 16), -torch.inf, device="cuda")
    for start in range(0, len(q), 512):
        block = q[start:start + 512] @ p.T
        values, ids = block.topk(100, dim=1)
        indices.append(ids.cpu().numpy())
        scores.append(values.cpu().numpy())
        reverse = torch.cat((reverse, block.T), dim=1).topk(16, dim=1).values
    return np.concatenate(indices), np.concatenate(scores), reverse.cpu().numpy()


def candidate_union(dense_ids, lexical_ids):
    out = np.empty((len(dense_ids), PER_SOURCE * 2), dtype=np.int32)
    for i, (dense, lexical) in enumerate(zip(dense_ids, lexical_ids)):
        # Alternate the two sources and skip duplicate product IDs.
        ordered = np.column_stack((dense, lexical)).ravel()
        unique = list(dict.fromkeys(ordered.tolist()))
        # Supplement an unusually large intersection with candidates further down both lists.
        selected = unique[:out.shape[1]]
        out[i, :len(selected)] = selected
        out[i, len(selected):] = -1
    return out


def get_relative_features(ids, score, candidates, reverse):
    rows = len(ids)
    values = np.zeros((rows, candidates.shape[1]), dtype=np.float32)
    rank = np.full_like(values, ids.shape[1] + 1)
    for i, (items, scores) in enumerate(zip(ids, score)):
        position = {v: j for j, v in enumerate(items.tolist())}
        positions = [position.get(item, len(items)) for item in candidates[i].tolist()]
        rank[i] = np.array(positions) + 1
        values[i] = np.append(scores, 0)[positions]
    peak = score[:, :1]
    local = score[:, 9:10]
    return [rank, values, values / np.maximum(peak, 1e-6), values - local,
            values - reverse[candidates], peak + np.zeros_like(values)]


def overlap_features(matrix, votes, idf, selected, start):
    """Count distinct matched terms, review agreement and rare matches per field."""
    count, k = selected.shape
    query_indices = np.repeat(np.arange(start, start + count), k)
    fields = matrix[selected.ravel()]
    common = votes[query_indices].multiply(fields).tocsr()
    lengths = np.diff(common.indptr)
    segment = np.repeat(np.arange(count * k), lengths)
    weights = idf[common.indices]
    agreement = common.data
    def summed(array):
        return np.bincount(segment, weights=array, minlength=count * k).astype(np.float32).reshape(count, k)
    def maximum(array):
        result = np.zeros(count * k, dtype=np.float32)
        active = np.flatnonzero(lengths)
        result[active] = np.maximum.reduceat(array, common.indptr[active])
        return result.reshape(count, k)
    return [np.diff(fields.indptr).reshape(count, k), lengths.reshape(count, k),
            summed(weights), summed(weights * agreement), maximum(weights),
            maximum(agreement), maximum(weights * agreement), summed(weights * (agreement >= 2))]


def compute_features(cache, split, offset):
    prefix = cache / split
    reviews = np.load(cache / (split + ".npy"))
    products = np.load(cache / "catalog.npy")
    lexical_ids = np.load(cache / "lexical_ids.npy")[offset:offset + len(reviews)]
    lexical_scores = np.load(cache / "lexical_scores.npy")[offset:offset + len(reviews)]
    print(f"{split}: semantic retrieval", flush=True)
    dense_ids, dense_scores, reverse = semantic_search(reviews, products)
    candidates = candidate_union(dense_ids, lexical_ids)
    save_array(prefix.with_suffix(".candidates.npy"), candidates)
    selected = np.maximum(candidates, 0)
    lex_max = np.zeros(len(products), dtype=np.float32)
    np.maximum.at(lex_max, lexical_ids.ravel(), lexical_scores.ravel())
    inputs = get_relative_features(dense_ids, dense_scores, selected, reverse[:, 0])
    inputs += get_relative_features(lexical_ids, lexical_scores, selected, lex_max)
    inputs += [reverse[selected, j] for j in (0, 4, 15)]
    inputs += [lex_max[selected]]
    votes = sparse.load_npz(cache / "votes.npz")
    idf = np.load(cache / "idf.npy")
    fields = [sparse.load_npz(cache / (name + ".npz")) for name in ("title", "store", "all")]
    for matrix in [votes, *fields]:
        matrix.sort_indices()
    product_tensor = torch.from_numpy(products).cuda()
    path = prefix.with_suffix(".features.npy")
    tmp = path.with_suffix(".part")
    buffer = None
    for start in range(0, len(selected), 128):
        stop = min(start + 128, len(selected))
        picks = selected[start:stop]
        group = torch.from_numpy(reviews[start:stop]).cuda()
        docs = product_tensor[torch.as_tensor(picks, dtype=torch.long, device="cuda")]
        sims = (docs @ group.transpose(1, 2)).cpu().numpy()
        raw = (docs @ F.normalize(group.mean(1), dim=1).unsqueeze(-1)).squeeze(-1).cpu().numpy()
        dense_features = [raw, raw - reverse[picks, 0], raw - reverse[picks, 4],
                          raw - reverse[picks, 15], raw - dense_scores[start:stop, 9:10],
                          sims.mean(2), sims.min(2), sims.max(2), sims.std(2)]
        # Reward agreement across reviews even if their baseline cosine ranges differ.
        relative = sims - sims.max(axis=1, keepdims=True)
        dense_features += [relative.max(2), relative.min(2), relative.std(2),
                           np.sum(relative > -0.03, axis=2)]
        features = [feature[start:stop] for feature in inputs] + dense_features
        for matrix in fields:
            features.extend(overlap_features(matrix, votes, idf, picks, offset + start))
        batch = np.stack(features, axis=2).astype(np.float32)
        if buffer is None:
            buffer = np.lib.format.open_memmap(tmp, "w+", dtype="float32",
                                               shape=(*selected.shape, batch.shape[-1]))
        buffer[start:stop] = batch
        if start % 4096 == 0:
            print(f"{split}: candidate features {stop:,}/{len(selected):,}", flush=True)
    buffer.flush()
    del buffer
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--split", choices=("train_gold", "test_queries", "both"), default="both")
    args = parser.parse_args()
    setup()
    for split, offset in (("train_gold", 0), ("test_queries", 20000)):
        if args.split in ("both", split):
            compute_features(args.cache, split, offset)


if __name__ == "__main__":
    main()
