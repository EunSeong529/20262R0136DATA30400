"""Offline reference diagnostic. No test relevance labels or Kaggle scores are used."""
import argparse
from pathlib import Path

from review_links import fit_associations, groups, links, load_views
from link_features import csr, select
from multiview import split_info
from run_bm25 import BASE, SEED, write_json
from run_calibrated import reference_diagnostic
from run_dense import setup

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def measure(args, views, y, valid, predict, trial, projected=None):
    # Same held-out items in all trials. Rotate the 3/2 split and reference availability.
    rows = np.flatnonzero(valid)
    rng = np.random.default_rng(SEED + trial)
    known = rng.permutation(rows)[:len(rows)//2]
    ref = np.concatenate((np.flatnonzero(~valid), known))
    positions = np.roll(np.arange(5), 2*trial)
    query = groups(rows, positions[2:], *views)
    library = groups(ref, positions[:2], *views)
    q_to_r, feats = links(query, library)
    forward = csr(q_to_r, np.exp(1.5*predict(feats)), len(ref))
    r_to_q, feats = links(library, query)
    reverse = csr(r_to_q, np.exp(1.5*predict(feats)), len(rows))
    edge = (forward.multiply(reverse.T).sqrt() + .05*forward).tocsr()
    if projected is not None:
        lookup = np.full(len(np.load(args.cache / "catalog.npy", mmap_mode="r")), -1, dtype=np.int32)
        lookup[y[ref]] = np.arange(len(ref))
        r = lookup[projected]
        return np.where(r >= 0, select(edge, r.clip(min=0)), 0.)
    docs = torch.from_numpy(np.load(args.cache / "catalog.npy")).cuda()
    titles = torch.from_numpy(np.load(args.cache / "title_store.npy")).cuda()
    docs = F.normalize(docs + .5*titles)
    sims = query[0] @ F.normalize(docs - docs.mean(0)).T
    # Same dense scorer as the auxiliary diagnostic in review_links.py.
    scores = 45. * (sims - .55 * sims.topk(10, dim=0).values.mean(0))
    z, ids = scores.topk(128, dim=1)
    ids = ids.cpu().numpy()
    edges = select(edge, q_to_r)
    strongest = np.argsort(-edges, axis=1)[:, :5]
    refs = np.take_along_axis(q_to_r, strongest, 1)
    extra = y[ref][refs]
    lookup = np.full(len(docs), -1, dtype=np.int32)
    lookup[y[ref]] = np.arange(len(ref))
    r = lookup[ids]
    affinity = np.where(r >= 0, select(edge, r.clip(min=0)), 0.)
    return dict(ids=ids, logits=z.cpu().numpy(), gold=y[rows], available=np.isin(rows, known),
                ref_ids=y[ref], affinity=affinity, extra=extra,
                extra_affinity=np.take_along_axis(edges, strongest, 1),
                extra_logits=scores.gather(1, torch.from_numpy(extra).cuda()).cpu().numpy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=BASE / "data")
    p.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    p.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    p.add_argument("--reuse", action="store_true", help="Read the three diagnostic score files")
    args = p.parse_args()
    if not args.reuse:
        setup()
        _, y, valid, _ = split_info(args.data_dir, args.outputs)
        views = load_views(args)
        predict = fit_associations(views, valid)
    results = []
    for trial in range(3):
        file = args.cache / f"reference_trial_{trial}.npz"
        if not args.reuse:
            print("Simulating partial reference coverage, trial", trial, flush=True)
            data = measure(args, views, y, valid, predict, trial)
            np.savez(file, **data)
        with np.load(file, allow_pickle=False) as data:
            result = reference_diagnostic(data)
        results.append(result)
        print("Trial", trial, result, flush=True)
    write_json(args.outputs / "analysis" / "anchor_diagnostic.json", {
        "scope": "Three rotations of the same 2,000 queries. Three reviews for search and two for references. "
                 "Dense proxy only. Trial 0 guided parameter choices. No public test labels.",
        "trials": results})


if __name__ == "__main__":
    main()
