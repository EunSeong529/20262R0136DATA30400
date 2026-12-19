"""Combine review-reference evidence with Linked rankings, without known coverage at inference."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.special import softmax, expit

from link_features import paths, select
from multiview import split_info
from review_consistency import fit, metadata, evidence
from review_links import anchor_adjust
from run_bm25 import BASE, load_records
from run_calibrated import check_baseline, linked_scores, changed
from run_competitive import rank, WEIGHT, DISCOUNT, PENALTY, SCALE
from run_consistency import calibrated_evidence
from run_linked import write_run
from run_reranker import sorted_predictions

EDGES = 12


def strongest(graph):
    """Find the strongest links in a sparse graph, resolving ties by column."""
    cols = np.empty((graph.shape[0], EDGES), dtype=np.int32)
    values = np.empty(cols.shape, dtype=np.float32)
    for i in range(len(cols)):
        sl = slice(graph.indptr[i], graph.indptr[i + 1])
        v, c = graph.data[sl], graph.indices[sl]
        order = np.lexsort((c, -v))[:EDGES]
        cols[i], values[i] = c[order], v[order]
    assert np.array_equal(cols[:, 0], np.asarray(graph.argmax(axis=1)).ravel())
    return cols, values


def features(ids, z, graph, library, y, n, model, query_meta, ref_meta, pos=None):
    """No query labels. The only known product assignments are in the reference library."""
    assert graph.shape == (len(ids), len(library))
    lookup = np.full(n, -1, dtype=np.int32)
    lookup[y[library]] = np.arange(len(library))
    rows = lookup[ids]
    known = rows >= 0
    aff = np.where(known, select(graph, rows.clip(min=0)), 0.)
    extra, edge = strongest(graph)
    ref_rows = np.concatenate([np.where(known, library[rows.clip(min=0)], -1), library[extra]], axis=1)
    if pos is None:
        odds = np.zeros(ref_rows.shape, dtype=np.float64)
        for i in range(5):
            q = np.roll(np.arange(5), i)[2:]
            r = np.roll(np.arange(5), 2*i)[:2]
            odds += evidence(model, query_meta[:, q], ref_meta[:, r], ref_rows)
        odds /= 5.
    else:
        odds = evidence(model, query_meta[:, pos[2:]], ref_meta[:, pos[:2]], ref_rows)
    return dict(ids=ids, z=z, known=known, aff=aff, odds=odds[:, :ids.shape[1]],
                extra=y[library[extra]], edge=edge, extra_odds=odds[:, ids.shape[1]:])


def originals(d):
    ids, z, k, a = d["ids"], d["z"], d["known"], d["aff"]
    base = sorted_predictions(z + np.where(k, anchor_adjust(a), 0.), ids)
    current, inserted = rank(ids, z, k, a, d["extra"][:, 0], d["edge"][:, 0],
                             correction=calibrated_evidence(d["odds"]))
    return base, current, inserted


def test_inputs(args):
    items, y, valid, _ = split_info(args.data_dir, args.outputs)
    queries = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    ids, z = linked_scores(args.cache, len(items))
    source = metadata(args.data_dir, "train_gold")
    test = metadata(args.data_dir, "test_queries")
    model = fit(args.cache, source, y, valid, len(items))
    graph = paths(args.cache)[1]
    print("Scoring reference pairs", flush=True)
    d = features(ids, z, graph, np.arange(len(y)), y, len(items), model, test, source)
    base, current, inserted = originals(d)
    filename = f"{args.student_id}_final.csv"
    check_baseline(args.outputs / "consistency", current, queries, items, filename)
    if (args.outputs / "all_refs" / filename).exists():
        check_baseline(args.outputs / "all_refs", base, queries, items, filename)
    print("Verified previous predictions", len(queries), "recovered", int(inserted.sum()), flush=True)
    return d, items, queries


def arguments(*, support_cache=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=BASE / "data")
    p.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    p.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    p.add_argument("--student-id", default="studentID")
    if support_cache:
        p.add_argument("--cache-only", action="store_true", help="Restore scores after matching the submitted predictions")
    args = p.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        p.error("Expected a numeric student ID")
    return args


def consensus_scores(d):
    ids, z, k = d["ids"], d["z"], d["known"]
    med = np.median(d["edge"][:, 0])
    bonus = np.where(k, WEIGHT * np.log1p(SCALE * (d["aff"] / med)), 0.)
    initial = z + bonus - PENALTY*k
    penalty = competition(ids, initial)
    score = initial - np.minimum(bonus, DISCOUNT*penalty) + calibrated_evidence(d["odds"])
    return score, med


def competition(ids, logits):
    p = softmax(logits.astype(np.float64), axis=1)
    odds = p / (1.-p+1.e-5)
    total = np.bincount(ids.ravel(), weights=odds.ravel())
    return np.log1p(np.maximum(0., total[ids]-odds))


def availability(d, scores, median):
    # Compare support for known vs unobserved catalog entries. Include the nearest
    # external reference when it is missing from the Linked shortlist.
    mass = (softmax(scores, axis=1) * d["known"]).sum(1)
    external = (d["extra"][:, :1] != d["ids"]).all(1)
    support = np.log(d["edge"][:, 0] / median) + calibrated_evidence(d["extra_odds"][:,0])
    return mass + (1.-mass) * external * expit(support-2.)


def adaptive_scores(d, pair):
    """Score the union of the Linked shortlist and the 12 strongest reference links.

    Coefficients were fixed using the old tuning split. No query labels or
    ground-truth reference availability enter this function.
    """
    ids, z, k, ref = d["ids"], d["z"], d["known"], d["extra"]
    all_ids = np.hstack([ids, ref])
    known = np.hstack([k, np.ones_like(ref, dtype=bool)])
    duplicate = (ids[:, :, None] == ref[:, None, :]).any(1)
    hidden = np.hstack([np.zeros_like(k), duplicate])
    outside = np.hstack([np.zeros_like(k), np.ones_like(ref, dtype=bool)])
    meta = np.hstack([d["odds"], d["extra_odds"]])
    aff = np.hstack([d["aff"], d["edge"]])
    median = np.median(d["edge"][:, 0])
    if median <= 0 or pair.shape != all_ids.shape or not np.isfinite(pair).all():
        raise ValueError("Invalid reference scores")
    link = np.log1p(SCALE * aff / median)
    peak = link[:, ids.shape[1]:ids.shape[1]+1] - 5.7
    # Linked margins relative to the tenth item. External items start at the
    # boundary, then pay a separate penalty to avoid displacing it automatically.
    cutoff = np.partition(z, -10, axis=1)[:, -10, None]
    margin = np.hstack([z - cutoff, np.zeros_like(ref, dtype=float)])
    support = .65*link + .5*(meta + pair)
    initial = margin + .65*link + np.clip(.5*(meta+pair), -4., 4.) - known - 4.*outside
    contested = competition(all_ids, np.where(hidden, -np.inf, initial))
    edges = (aff > 0) & ~hidden
    rivals = competition(all_ids, np.where(edges, support, -np.inf))
    reference = np.where(outside, .5*link + .7*pair - 3.5, .35*link + .4*meta + .5*pair)
    reference += .3*np.minimum(pair, 0.) - .4 - .15*peak - .25*np.minimum(margin, 0.)
    reference -= .4*contested + .35*rivals*edges
    scores = margin + np.where(known, reference, 0.)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite candidate scores")
    return all_ids, np.where(hidden, -np.inf, scores), margin


def adaptive_rank(d, pair):
    # Every row contains at least 128 distinct original candidates.
    ids, scores, _ = adaptive_scores(d, pair)
    return sorted_predictions(scores, ids)[:, :d["ids"].shape[1]]


def test_pairs(args, d):
    from pair_evidence import Pairs
    from run_dense import setup
    setup()
    items, y, valid, _ = split_info(args.data_dir, args.outputs)
    tr = np.flatnonzero(~valid)
    matcher = Pairs(args, tr)
    candidates = np.load(args.cache / "train_gold.multi_ids.npy", mmap_mode="r")
    matcher.fit(tr, candidates[tr], y, len(items))
    rows = np.arange(len(d["ids"])) + len(y)
    return matcher.score(d, rows, np.arange(len(y)), y, len(items))


def save_evidence(cache, d, pair):
    """Cache the candidate indices and masked scores for subsequent refinement."""
    ids, scores, _ = adaptive_scores(d, pair)
    target = cache / "adaptive_scores.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, scores=scores)
    tmp.replace(target)


def save_run(args, d, pair, items, queries):
    predicted = adaptive_rank(d, pair)
    current = originals(d)[1]
    top = predicted[:, :10]
    incoming = (top[:, :, None] != d["ids"][:, None, :]).all(2)
    if np.any(np.diff(np.sort(predicted[:, :100], axis=1), axis=1) == 0):
        raise ValueError("Duplicate product in top 100")
    metrics = dict(method="Adaptive review reranking", candidate_pool=d["ids"].shape[1],
                   extra_reference_candidates=EDGES, views=5,
                   changed_vs_consistency=changed(current, predicted),
                   queries_with_external_candidates=int(incoming.any(1).sum()),
                   validation_note="See outputs/adaptive_audit for separate product and proxy checks.")
    write_run("adaptive", args, queries, items, predicted, metrics)
    check_baseline(args.outputs / "adaptive", predicted, queries, items, f"{args.student_id}_final.csv")
    save_evidence(args.cache, d, pair)
    print("Verified adaptive submission", metrics, flush=True)


if __name__ == "__main__":
    args = arguments()
    d, items, queries = test_inputs(args)
    save_run(args, d, test_pairs(args, d), items, queries)


