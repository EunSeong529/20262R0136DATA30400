"""Generate candidates from original and calibrated semantic views, using out-of-fold labels."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from lexical_candidates import save_array
from rerank_features import overlap_features, get_relative_features
from run_bm25 import BASE, SEED, load_records
from run_dense import setup

LIMIT = 192


def split_info(data_dir, outputs):
    catalog_ids = np.array(sorted(r["item_id"] for r in load_records(data_dir, "catalog.json")))
    index = {item: j for j, item in enumerate(catalog_ids)}
    train = load_records(data_dir, "train_gold.json")
    split = load_records(outputs / "bm25", "split.json")
    valid = set(split["validation_query_ids"])
    mask = np.array([row["query_id"] in valid for row in train])
    targets = np.array([index[row["item_id"]] for row in train], dtype=np.int64)
    if (split["validation_query_ids"] != [r["query_id"] for r in train if r["query_id"] in valid]
            or split["train_query_ids"] != [r["query_id"] for r in train if r["query_id"] not in valid]
            or len(np.unique(targets)) != len(targets)):
        raise ValueError("Expected the original split and one labeled group per product")
    return catalog_ids, targets, mask, split["validation_query_ids"]


def centered(x):
    return F.normalize(x - x.mean(0))


def ridge_queries(q, docs, y, heldout, test):
    """Fit a residual query projection. Training features always use out-of-fold predictions."""
    labels = torch.as_tensor(y, device="cuda")
    train = np.flatnonzero(~heldout)
    def apply(idx, features):
        a = q[idx]
        b = docs[labels[idx]]
        w = torch.linalg.solve(a.T @ a + .5 * torch.eye(a.shape[1], device="cuda"), a.T @ b)
        return F.normalize(features @ w + .45 * features)
    if test is not None:
        return apply(train, test)
    pred = torch.empty_like(q)
    pred[heldout] = apply(train, q[heldout])
    for fold in np.array_split(np.random.default_rng(SEED).permutation(train), 5):
        pred[fold] = apply(np.setdiff1d(train, fold), q[fold])
    return pred


def reverse_stats(q, docs):
    best = torch.cat([(d @ q.T).topk(50, 1).values for d in docs.split(512)])
    return torch.stack([best[:, 0], best[:, 4], best.mean(1), best[:, -1]], dim=1)


def unique_candidates(learned, centered_ids, lexical, raw):
    # Alternate calibrated, exact-term and unadapted candidates. Backfill with the
    # projected query's remaining matches, so every query gets the same budget.
    first = np.stack((learned[:, :50], lexical[:, :50], centered_ids[:, :50],
                      learned[:, 50:100]), axis=2).reshape(len(learned), -1)
    pool = np.hstack((first, raw[:, :15], learned[:, 100:]))
    return np.array([list(dict.fromkeys(row.tolist()))[:LIMIT] for row in pool], dtype=np.int32)


@torch.inference_mode()
def semantic(cache, name, y, heldout):
    def tensor(key):
        return torch.from_numpy(np.load(cache / (key + ".npy"))).cuda()
    products = tensor("catalog")
    titles = tensor("title_store")
    labeled = tensor("train_gold")
    test = name == "test_queries"
    reviews = tensor(name) if test else labeled
    q = F.normalize(reviews.mean(1))
    x = centered(F.normalize(products + 0.5 * titles))
    cq = centered(q)
    rq = ridge_queries(centered(F.normalize(labeled.mean(1))) if test else cq, x, y,
                       heldout, cq if test else None)
    views = [(rq, x), (cq, x), (cq, centered(titles)), (cq, centered(products)), (q, products)]
    stats = [reverse_stats(a, b) for a, b in views]
    offset = len(y) if test else 0
    lex = np.load(cache / "lexical_ids.npy")[offset:offset + len(q)]
    candidates, features = [], []
    for i in range(0, len(q), 256):
        sl = slice(i, i + 256)
        scores = [a[sl] @ b.T for a, b in views]
        adj = [score - .65 * ref[:, 2] for score, ref in zip(scores, stats)]
        projected = adj[0].topk(LIMIT).indices.cpu().numpy()
        base = adj[1].topk(50).indices.cpu().numpy()
        raw = scores[-1].topk(15).indices.cpu().numpy()
        ids = unique_candidates(projected, base, lex[sl], raw)
        candidates.append(ids)
        idx = torch.as_tensor(ids, dtype=torch.long, device="cuda")
        columns = []
        for s, corrected, ref in zip(scores, adj, stats):
            val = s.gather(1, idx)
            norm = corrected.gather(1, idx)
            best = corrected.topk(25).values
            columns += [val, norm, norm - best[:, :1], norm - best[:, 9:10],
                        norm - best[:, -1:], val - ref[idx, 0], val - ref[idx, 1],
                        ref[idx, 2], ref[idx, 0] - ref[idx, 3]]
        # Disagreement and support across the individual reviews, for long and short metadata.
        for docs in (products, titles):
            sims = docs[idx] @ reviews[sl].transpose(1, 2)
            diff = sims - sims.amax(1, keepdim=True)
            columns += [sims.amax(2), sims.amin(2), sims.std(2), diff.amax(2), diff.amin(2),
                        diff.std(2), (diff > -.025).sum(2)]
        features.append(torch.stack(columns, 2).cpu().numpy())
    candidates = np.concatenate(candidates)
    save_array(cache / (name + ".multi_ids.npy"), candidates)
    save_array(cache / (name + ".multi_dense.npy"), np.concatenate(features))
    if not test:
        found = (candidates[heldout] == y[heldout, None]).any(1)
        print("Validation candidate coverage", found.sum(), "/", len(found), flush=True)


def more_overlap(docs, votes, review_idf, ids, start):
    """Discriminative terms among the candidate products and across review groups."""
    n, k = ids.shape
    pairs = np.repeat(np.arange(start, start + n), k)
    common = votes[pairs].multiply(docs[ids.ravel()]).tocsr()
    counts = np.diff(common.indptr)
    pos = np.repeat(np.arange(n*k), counts)
    terms = (pos // k) * docs.shape[1] + common.indices
    _, inv, freq = np.unique(terms, return_inverse=True, return_counts=True)
    local = np.log((k + 1) / (freq[inv] + .5))
    global_score = review_idf[common.indices]
    def total(weight):
        return np.bincount(pos, weights=weight, minlength=n*k).astype("f").reshape(n,k)
    def maximum(weight):
        best = np.zeros(n*k, dtype=np.float32)
        active = np.flatnonzero(counts)
        if len(active):
            best[active] = np.maximum.reduceat(weight, common.indptr[active])
        return best.reshape(n,k)
    return [total(local * common.data), maximum(local * common.data),
            total(global_score * common.data), maximum(global_score * common.data)]


def lexical(cache, name, offset):
    ids = np.load(cache / (name + ".multi_ids.npy"))
    dense = np.load(cache / (name + ".multi_dense.npy"), mmap_mode="r")
    lex_ids = np.load(cache / "lexical_ids.npy")[offset:offset + len(ids)]
    lex_scores = np.load(cache / "lexical_scores.npy")[offset:offset + len(ids)]
    fields = [sparse.load_npz(cache / (n + ".npz")) for n in ("title", "store", "all")]
    votes = sparse.load_npz(cache / "votes.npz")
    for mat in [votes, *fields]:
        mat.sort_indices()
    idf = np.load(cache / "idf.npy")
    inv = np.log((len(ids) + 1) / (.5 + np.bincount(votes[offset:offset + len(ids)].indices,
                                                minlength=votes.shape[1]))).astype(np.float32)
    peak = np.zeros(fields[0].shape[0], dtype=np.float32)
    np.maximum.at(peak, lex_ids.ravel(), lex_scores.ravel())
    relative = get_relative_features(lex_ids, lex_scores, ids, peak)
    file = cache / (name + ".multi_features.npy")
    tmp = file.with_suffix(".part")
    out = None
    for i in range(0, len(ids), 96):
        sl = slice(i, i + 96)
        cols = [v[sl] for v in relative]
        for j, field in enumerate(fields):
            cols.extend(overlap_features(field, votes, idf, ids[sl], offset + i))
            if j != 1:
                cols.extend(more_overlap(field, votes, inv, ids[sl], offset + i))
        block = np.concatenate([dense[sl], np.stack(cols, 2)], axis=2)
        if out is None:
            out = np.lib.format.open_memmap(tmp, "w+", dtype="float32",
                                            shape=(*ids.shape, block.shape[2]))
        out[sl] = block
        if i % 4800 == 0:
            print(f"{name} feature rows {i + len(block)}/{len(ids)}", flush=True)
    out.flush()
    del out
    tmp.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    parser.add_argument("--split", choices=("train_gold", "test_queries", "both"), default="both")
    args = parser.parse_args()
    setup()
    for key in ("catalog", "train_gold", "test_queries"):
        checksum = hashlib.sha256((args.data_dir / (key + ".json")).read_bytes()).hexdigest()
        if checksum != (args.cache / (key + ".sha256")).read_text():
            raise ValueError("The embedding cache does not match the course data")
    _, y, heldout, _ = split_info(args.data_dir, args.outputs)
    for name, start in (("train_gold", 0), ("test_queries", len(y))):
        if args.split in ("both", name):
            print("Preparing", name, flush=True)
            semantic(args.cache, name, y, heldout)
            torch.cuda.empty_cache()
            lexical(args.cache, name, start)


if __name__ == "__main__":
    main()
