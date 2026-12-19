"""Learn review-group affinity by splitting training groups and recovering their partners."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from lexical_candidates import save_array
from run_dense import setup
from run_bm25 import BASE, SEED, load_records, write_json
from multiview import split_info

K = 64


def groups(rows, indices, reviews, data, words):
    take = rows[:, None] * 5 + np.array(indices)[None, :]
    vectors = torch.as_tensor(reviews[take], device="cuda")
    v = F.normalize(vectors.mean(1))
    q = F.normalize(v - v.mean(0))
    aux = torch.as_tensor(data[take], device="cuda")
    bow = sum(words[part] for part in take.T).tocsr()
    bow.data = np.sqrt(bow.data)
    normalize(bow, copy=False)
    bow.sort_indices()
    return q, vectors, aux, bow


def word_features(left, right, rows, picks):
    mat = left[np.repeat(rows, picks.shape[1])].multiply(right[picks.ravel()]).tocsr()
    n = mat.shape[0]
    peak = np.zeros(n, dtype=np.float32)
    count = np.diff(mat.indptr)
    active = np.flatnonzero(count)
    if len(active):
        peak[active] = np.maximum.reduceat(mat.data, mat.indptr[active])
    return np.stack([np.asarray(mat.sum(1)).ravel(), peak, count], axis=1).reshape(*picks.shape, -1)


@torch.inference_mode()
def links(a, b):
    q, v, info, words = a
    r, u, other, reference = b
    reverse = torch.cat([(p @ q.T).topk(32).values for p in r.split(512)])
    ids, result = [], []
    for start in range(0, len(q), 128):
        sl = slice(start, start+128)
        scores = q[sl] @ r.T
        peak = scores.topk(32).values
        norm = scores - .55 * reverse.mean(1)
        adjusted, sel = norm.topk(K)
        sim = scores.gather(1, sel)
        mutual = sim - .5*(peak.mean(1, keepdim=True) + reverse[sel].mean(2))
        pair = v[sl, None] @ u[sel].transpose(2, 3)
        x = info[sl, None]
        y = other[sel]
        t = x[:,:,:,0]
        z = y[:,:,:,0]
        span = torch.maximum(t.amax(2), z.amax(2)) - torch.minimum(t.amin(2), z.amin(2))
        overlap = torch.minimum(t.amax(2), z.amax(2)) - torch.maximum(t.amin(2), z.amin(2))
        gaps = (t.unsqueeze(3) - z.unsqueeze(2)).abs()
        d = (x.mean(2) - y.mean(2)).abs()
        tstd = t.std(2) + z.std(2)
        rec = [sim, mutual, sim - peak[:, :1], sim - reverse[sel,0],
               sim - peak[:, 4:5], sim - reverse[sel,4], adjusted - adjusted[:, :1],
               pair.amax((2, 3)), pair.mean((2, 3)), pair.amin((2, 3)), pair.std((2, 3)),
               pair.amax(2).mean(2), pair.amax(3).mean(2), span, overlap / (span + 90.),
               gaps.mean((2,3)), gaps.amin((2,3)), gaps.amin(3).mean(2) / (90. + span),
               gaps.amin(2).mean(2) / (90. + span), d[:,:,0] / (120. + tstd),
               (t.std(2) - z.std(2)).abs() / (120. + tstd)]
        rec += [d[:,:,i] for i in range(d.shape[2])]
        picks = sel.cpu().numpy()
        match = word_features(words, reference, np.arange(start, start+len(picks)), picks)
        result.append(np.concatenate([torch.stack(rec, 2).cpu().numpy(), match], axis=2).astype("f"))
        ids.append(picks)
    return np.concatenate(ids), np.concatenate(result)


def load_views(args):
    data = load_records(args.data_dir, "train_gold.json") + load_records(args.data_dir, "test_queries.json")
    records = [rv for group in data for rv in group["reviews"]]
    aux = np.array([[rv["timestamp"]/86400000., float(rv["rating"]), float(rv["verified_purchase"]),
                     np.log1p(rv["helpful_vote"]), np.log1p(len(rv["text"]))] for rv in records], dtype="f")
    reviews = np.concatenate([np.load(args.cache / (name + ".npy")) for name in ("train_gold", "test_queries")])
    bow = HashingVectorizer(n_features=2**22, binary=True, alternate_sign=False, stop_words="english",
                            norm=None, dtype=np.float32, ngram_range=(1,2))
    words = bow.transform(rv["text"] for rv in records).tocsr()
    frequency = np.bincount(words.indices, minlength=words.shape[1])
    idf = np.log((len(records)+1) / (frequency+1))
    words.data = (idf[words.indices] ** 2).astype(np.float32)
    return reviews.reshape(-1, reviews.shape[-1]), aux, words


def anchor_adjust(affinity):
    """Bounded evidence for a candidate with an observed reference group."""
    return .85 * np.log1p(2. * affinity) - .75


def auxiliary_check(args, inputs, y, valid, estimate):
    """Separate diagnostic. Only two references from half the held-out products are visible."""
    rows = np.flatnonzero(valid)
    known = np.random.default_rng(SEED).permutation(rows)[:len(rows)//2]
    ref = np.concatenate((np.flatnonzero(~valid), known))
    query = groups(rows, [2, 3, 4], *inputs)
    library = groups(ref, [0, 1], *inputs)
    idx, feats = links(query, library)
    logit = estimate(feats)
    # Use the two directions in the same retrieval environment as the split-pair model.
    inv, back = links(library, query)
    from link_features import csr
    forward = csr(idx, np.exp(1.5*logit), len(ref))
    backward = csr(inv, np.exp(1.5*estimate(back)), len(rows))
    edge = (forward.multiply(backward.T).sqrt() + .05*forward).toarray()
    docs = torch.from_numpy(np.load(args.cache / "catalog.npy")).cuda()
    title = torch.from_numpy(np.load(args.cache / "title_store.npy")).cuda()
    docs = F.normalize(docs + .5*title)
    docs = F.normalize(docs-docs.mean(0))
    # The diagnostic query vector contains only the held-out three reviews.
    scores = query[0] @ docs.T
    scores = 45. * (scores - .55 * scores.topk(10, dim=0).values.mean(0))
    def counts():
        ranking = scores.topk(10).indices.cpu().numpy()
        hit = (ranking == y[rows,None]).any(1)
        overlap = np.isin(rows, known)
        return [int(hit.sum()), int(hit[overlap].sum()), int(hit[~overlap].sum())]
    before = counts()
    scores[:,y[ref]] += torch.from_numpy(anchor_adjust(edge)).cuda()
    after = counts()
    return {"queries": len(rows), "with_partner": len(known),
            "counts_order": ["total","with_partner","without_partner"],
            "dense_hits": before, "dense_with_reference_hits": after}


def fit_associations(inputs, valid):
    """Learn affinities on the training partition only."""
    def split(rows):
        return links(groups(rows, [0,1], *inputs), groups(rows, [2,3,4], *inputs))
    print("Learning two-to-three review associations", flush=True)
    idx, feats = split(np.flatnonzero(~valid))
    pos = idx == np.arange(len(idx))[:, None]
    model = HistGradientBoostingClassifier(max_iter=115, max_leaf_nodes=19, l2_regularization=3.,
                min_samples_leaf=60, learning_rate=.09, early_stopping=False, random_state=SEED)
    model.fit(feats.reshape(-1, feats.shape[2]), pos.ravel())
    def predict(features):
        return model.decision_function(features.reshape(-1, features.shape[2])).reshape(features.shape[:2])
    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    args = parser.parse_args()
    setup()
    _, y, valid, _ = split_info(args.data_dir, args.outputs)
    print("Preparing review views", flush=True)
    inputs = load_views(args)
    predict = fit_associations(inputs, valid)
    # Only used to measure the auxiliary matching problem.
    rows = np.flatnonzero(valid)
    idx, feats = links(groups(rows, [0,1], *inputs), groups(rows, [2,3,4], *inputs))
    order = np.argsort(-predict(feats), axis=1)
    gold = np.arange(len(idx))[:, None]
    print("Auxiliary top-1 hits before / after:", (idx[:,:1] == gold).sum(),
          (np.take_along_axis(idx, order[:,:1], 1) == gold).sum(), "of", len(idx), flush=True)
    diagnostic = auxiliary_check(args, inputs, y, valid, predict)
    diagnostic["partner_first_before"] = int((idx[:,:1] == gold).sum())
    diagnostic["partner_first_after"] = int((np.take_along_axis(idx,order[:,:1],1) == gold).sum())
    print(diagnostic, flush=True)
    write_json(args.cache / "partner_check.json", diagnostic)
    a = groups(np.arange(len(y)), range(5), *inputs)
    b = groups(np.arange(len(y), len(inputs[1])//5), range(5), *inputs)
    for name, left, right in (("train_gold",a,b),("test_queries",b,a)):
        print("Linking", name, flush=True)
        idx, feats = links(left, right)
        scores = predict(feats).astype("f")
        save_array(args.cache / (name+".partner_ids.npy"), idx.astype(np.int32))
        save_array(args.cache / (name+".partner_logits.npy"), scores)
        print("Paired score percentiles", np.percentile(scores.max(1), [0,10,25,50,75,90,100]), flush=True)


if __name__ == "__main__":
    main()
