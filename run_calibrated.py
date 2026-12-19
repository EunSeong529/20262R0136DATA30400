"""Re-score the saved Linked run using the supplied labeled groups as references."""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate_outputs import sha256_file, verify_method
from link_features import paths, select
from multiview import split_info
from review_links import anchor_adjust
from run_bm25 import BASE, load_records
from run_linked import WIDTH, write_run
from run_listwise import CORRECTION
from run_multiview import adjust
from run_reranker import sorted_predictions


SCALE = 40.
PENALTY = .90
THRESHOLD = 3.


def calibrate(ids, scores, known, strength, strongest_id, strongest, rescue=True):
    """Normalize evidence by the typical query's strongest link. Add at most one product."""
    median = np.median(strongest)
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Reference affinities need a positive finite median")
    correction = .85 * np.log1p(SCALE * strength / median) - PENALTY
    z = scores + np.where(known, correction, 0.)
    if not np.isfinite(z).all():
        raise ValueError("Invalid calibrated scores")
    ranking = sorted_predictions(z, ids)
    missing = (strongest_id[:, None] != ids).all(1)
    promote = missing & (strongest > THRESHOLD * median)
    if rescue:
        # Reserve the last slot, keeping the original first nine predictions intact.
        ranking[promote, 10:] = ranking[promote, 9:-1].copy()
        ranking[promote, 9] = strongest_id[promote]
    return ranking, promote, float(median)


def reference_diagnostic(data):
    """A 3-review dense search against a 2-review reference library, separate from test."""
    x, z, y = data["ids"], data["logits"], data["gold"]
    known = np.isin(x, data["ref_ids"])
    available = data["available"]
    assert np.array_equal(available, np.isin(y, data["ref_ids"]))
    strength = data["affinity"]
    baseline = sorted_predictions(z + np.where(known, anchor_adjust(strength), 0.), x)
    args = (x, z, known, strength, data["extra"][:, 0], data["extra_affinity"][:, 0])
    calibrated, _, _ = calibrate(*args, rescue=False)
    widened, promoted, _ = calibrate(*args)

    def hits(ranked):
        return (ranked[:, :10] == y[:, None]).any(axis=1)

    def count(ranked):
        h = hits(ranked)
        return dict(total=int(h.sum()), with_reference=int(h[available].sum()),
                    without_reference=int(h[~available].sum()))

    return dict(queries=len(y), reference_available=int(available.sum()), dense=count(x),
                original_rule=count(baseline), normalized=count(calibrated), with_recovery=count(widened),
                gained=int((hits(widened) & ~hits(baseline)).sum()),
                lost=int((hits(baseline) & ~hits(widened)).sum()), inserted=int(promoted.sum()))


def linked_scores(cache, n):
    ids = np.load(cache / "test_queries.multi_ids.npy")
    logits = np.load(cache / "multi_test_pool.npy")
    scores = adjust(logits, ids, n)
    order = np.lexsort((ids, -scores), axis=1)[:, :WIDTH]
    candidates = np.take_along_axis(ids, order, 1)
    prior = np.take_along_axis(scores, order, 1).astype("f")
    learned = np.load(cache / "linked_test.npy")
    return candidates, prior + CORRECTION * (learned - prior)


def check_baseline(folder, ranked, test, ids, filename):
    path = folder / filename
    if sha256_file(path) != load_records(folder, "metrics.json")["submission_sha256"]:
        raise ValueError(f"Unexpected saved file in {folder.name}")
    with path.open(encoding="utf-8", newline="") as f:
        checked = verify_method(folder / "test_top100.csv", test, set(ids), csv.reader(f))
        for i, (_, row) in enumerate(checked):
            if ids[ranked[i, :100]].tolist() != row:
                raise ValueError(f"Cached scores do not match {folder.name} at row {i}")


def changed(left, right):
    return int(np.any(np.sort(left[:, :10], axis=1) != np.sort(right[:, :10], axis=1), axis=1).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=BASE / "data")
    p.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    p.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    p.add_argument("--student-id", default="studentID")
    p.add_argument("--include-control", action="store_true", help="Also save original rule with all references")
    args = p.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        p.error("Expected a numeric student ID")
    ids, y, valid, _ = split_info(args.data_dir, args.outputs)
    test = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    x, z = linked_scores(args.cache, len(ids))
    if len(x) != len(test) or len(set(test)) != len(test):
        raise ValueError("Test alignment failed")
    graph = paths(args.cache)[1]
    if graph.shape != (len(test), len(y)):
        raise ValueError("Reference graph dimensions do not match the data")
    lookup = np.full(len(ids), -1, np.int32)
    lookup[y] = np.arange(len(y))
    rows = lookup[x]
    known = rows >= 0
    strength = select(graph, rows.clip(min=0))
    original = sorted_predictions(z + np.where(known & ~valid[rows], anchor_adjust(strength), 0.), x)
    filename = args.student_id + "_final.csv"
    check_baseline(args.outputs / "linked", sorted_predictions(z, x), test, ids, filename)
    check_baseline(args.outputs / "anchored", original, test, ids, filename)
    # The extra labels are used only here, for test inference. No validation score
    # is computed using a lookup that contains the validation answers.
    full = sorted_predictions(z + np.where(known, anchor_adjust(strength), 0.), x)
    best = np.asarray(graph.argmax(axis=1)).ravel()
    maximum = graph.max(axis=1).toarray().ravel()
    ranked, inserted, median = calibrate(x, z, known, strength, y[best], maximum)
    variants = [("calibrated", ranked, dict(method="Calibrated anchored reranking",
                 median_max_affinity=median, scale=SCALE, penalty=PENALTY, recovery_threshold=THRESHOLD,
                 recovered_candidates=int(inserted.sum()), changed_vs_all_refs=changed(full, ranked)))]
    if args.include_control:
        variants.append(("all_refs", full, dict(method="Anchored with all labeled references")))
    for name, ranks, metrics in variants:
        metrics.update(reference_queries=len(y), changed_vs_anchored=changed(original, ranks),
                       validation_note="Test inference only. No full-reference validation score.")
        write_run(name, args, test, ids, ranks, metrics)
        check_baseline(args.outputs / name, ranks, test, ids, filename)
        print(name, "rows:", len(test), "changed:", metrics["changed_vs_anchored"],
              "sha256:", metrics["submission_sha256"], flush=True)
    print("Inserted outside shortlist:", int(inserted.sum()))


if __name__ == "__main__":
    main()
