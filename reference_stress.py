"""Repeat the split-review diagnostic with a learned three-review search model."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
from run_dense import setup
from run_bm25 import BASE, SEED
from multiview import centered, ridge_queries, reverse_stats, split_info
from run_multiview import adjust
from run_listwise import normalize, predict, train_one
from anchor_validation import measure
from review_links import fit_associations, load_views

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def features(cache, targets, valid, trial, *, training_center=False):
    def tensor(name):
        return torch.from_numpy(np.load(cache / (name + ".npy"))).cuda()
    # These are exactly the search reviews from anchor_validation.measure.
    positions = np.roll(np.arange(5), 2 * trial)[2:]
    reviews = tensor("train_gold")[:, positions]
    pooled = F.normalize(reviews.mean(1))
    q = F.normalize(pooled - pooled[~valid].mean(0)) if training_center else centered(pooled)
    docs, titles = tensor("catalog"), tensor("title_store")
    mixture = centered(F.normalize(docs + .5 * titles))
    projection = ridge_queries(q, mixture, targets, valid, None)
    views = [(projection, mixture), (q, mixture), (q, centered(titles)), (q, centered(docs))]
    reverse = [reverse_stats(left, right) for left, right in views]
    candidates, blocks, priors = [], [], []
    for start in range(0, len(q), 256):
        slab = slice(start, start + 256)
        scores = [left[slab] @ right.T for left, right in views]
        normalized = [sim - .65 * rev[:, 2] for sim, rev in zip(scores, reverse)]
        prior, ids = (.55 * normalized[0] + .45 * normalized[1]).topk(128, dim=1)
        candidates.append(ids.cpu().numpy())
        priors.append(prior * 45.)
        fields = []
        for sim, norm, rev in zip(scores, normalized, reverse):
            val, u = sim.gather(1, ids), norm.gather(1, ids)
            fields.extend([val, u, u - u.amax(1, keepdim=True), u - u.mean(1, keepdim=True),
                           val - rev[ids, 0], val - rev[ids, 1], rev[ids, 2], rev[ids, 0] - rev[ids, 3]])
        for m in [docs, titles]:
            pairs = m[ids] @ reviews[slab].transpose(1, 2)
            diff = pairs - pairs.amax(1, keepdim=True)
            fields.extend([pairs.mean(2), pairs.amax(2), pairs.amin(2), pairs.std(2),
                           diff.amax(2), diff.amin(2), diff.std(2)])
        blocks.append(torch.stack(fields, dim=2))
    return np.concatenate(candidates), torch.cat(blocks), torch.cat(priors)


def build(cache, y, valid, trial):
    with np.load(cache / f"reference_trial_{trial}.npz") as d:
        if not np.array_equal(d["gold"], y[valid]):
            raise ValueError("The reference trial has different validation products")
    ids, inputs, base = features(cache, y, valid, trial)
    train = torch.as_tensor(np.flatnonzero(~valid), device="cuda")
    dev = torch.as_tensor(np.flatnonzero(valid), device="cuda")
    x, prior = inputs.clone(), base.clone()
    del inputs, base
    std, mu = torch.std_mean(x[train].flatten(0, 1), dim=0, unbiased=False)
    x, _ = normalize(x, (mu, std.clamp(min=1.e-5)))
    match = ids == y[:, None]
    target = torch.as_tensor(np.where(match.any(1), match.argmax(1), -1), device="cuda", dtype=torch.long)
    used = train[target[train] >= 0]
    # No validation labels are given to the optimizer, including for model selection.
    target[dev] = -1
    logits = []
    for seed in [SEED, SEED + 1]:
        model = train_one(seed, x, prior, used, target, dev, False, average_from=3)
        logits.append(predict(model, x, prior))
    scores = adjust(np.mean(logits, axis=0), ids, len(np.load(cache / "catalog.npy", mmap_mode="r")))
    return ids[valid], scores[valid].astype("f")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=BASE / "data")
    p.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    p.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    p.add_argument("--reuse-retrieval", action="store_true")
    args = p.parse_args()
    setup()
    _, y, valid, _ = split_info(args.data_dir, args.outputs)
    if not args.reuse_retrieval:
        for trial in range(3):
            print("Building projected retrieval proxy", trial + 1, flush=True)
            ids, scores = build(args.cache, y, valid, trial)
            path = args.cache / f"projected_trial_{trial}.npz"
            save(path, ids=ids, logits=scores, gold=y[valid])
            print("Saved", path.name, "shape", ids.shape, flush=True)
            torch.cuda.empty_cache()
    print("Recomputing affinities on projected shortlists", flush=True)
    views = load_views(args)
    classifier = fit_associations(views, valid)
    for trial in range(3):
        path = args.cache / f"projected_trial_{trial}.npz"
        with np.load(path) as data, np.load(args.cache / f"reference_trial_{trial}.npz") as base:
            if not np.array_equal(data["gold"], base["gold"]):
                raise ValueError("Mismatched diagnostic groups")
            combined = np.column_stack([base["ids"], data["ids"]])
            links = measure(args, views, y, valid, classifier, trial, projected=combined)
            if not np.allclose(links[:, :128], base["affinity"], atol=1.e-5, rtol=1.e-4):
                raise ValueError("Reference affinities differ from original diagnostic")
            fields = {key: base[key] for key in ("gold", "ref_ids", "available", "extra", "extra_affinity")}
            fields.update(ids=data["ids"], logits=data["logits"], affinity=links[:, 128:])
        save(path, **fields)
        print("Verified reference links", trial + 1, flush=True)


def save(path, **fields):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **fields)
    tmp.replace(path)


if __name__ == "__main__":
    main()
