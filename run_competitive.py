"""Increase reference evidence while discounting contested reference matches."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from link_features import paths, select
from multiview import split_info
from run_bm25 import BASE, load_records, write_json
from run_calibrated import calibrate, changed, check_baseline, linked_scores
from run_linked import write_run
from run_reranker import sorted_predictions


SCALE = 300.
WEIGHT = .85
PENALTY = .90
DISCOUNT = .85
THRESHOLD = .25


def rank(ids, scores, known, affinity, best_id, peak,
         scale=SCALE, discount=DISCOUNT, threshold=THRESHOLD, correction=None):
    """Discount only the link bonus, with no hard uniqueness constraint."""
    median = np.median(peak)
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Invalid distribution of strongest links")
    bonus = np.where(known, WEIGHT * np.log1p(scale * (affinity / median)), 0.)
    initial = scores + bonus - PENALTY * known
    # Each row contributes odds to the candidate product. Remove its own vote.
    p = softmax(initial.astype(np.float64), axis=1)
    odds = p / (1. - p + 1.e-5)
    total = np.bincount(ids.ravel(), weights=odds.ravel())
    others = np.maximum(0., total[ids] - odds)
    adjusted = initial - np.minimum(bonus, discount * np.log1p(others))
    if correction is not None:
        if correction.shape != ids.shape or np.any(correction[~known] != 0):
            raise ValueError("Inconsistent reference correction")
        adjusted = adjusted + correction
    if not np.isfinite(adjusted).all():
        raise ValueError("Invalid adjusted score")
    ranked = sorted_predictions(adjusted, ids)
    outside = (best_id[:, None] != ids).all(1)
    insert = outside & (peak > threshold * median)
    ranked[insert, 10:] = ranked[insert, 9:-1].copy()
    ranked[insert, 9] = best_id[insert]
    return ranked, insert


def compare(data):
    ids, gold, available = data["ids"], data["gold"], data["available"]
    known = np.isin(ids, data["ref_ids"])
    if not np.array_equal(np.isin(gold, data["ref_ids"]), available):
        raise ValueError("Reference availability is inconsistent")
    inputs = (ids, data["logits"], known, data["affinity"],
              data["extra"][:, 0], data["extra_affinity"][:, 0])
    base, mask, _ = calibrate(*inputs)
    baseline = (base[:, :10] == gold[:, None]).any(1)

    def summary(ranked, inserted):
        ok = (ranked[:, :10] == gold[:, None]).any(1)
        return dict(hits=int(ok.sum()), queries=len(ok), recall=float(ok.mean()),
                    with_reference=int(ok[available].sum()), without_reference=int(ok[~available].sum()),
                    gained=int((ok & ~baseline).sum()), lost=int((~ok & baseline).sum()),
                    inserted=int(inserted.sum()))

    return dict(calibrated=summary(base, mask),
                boost_only=summary(*rank(*inputs, discount=0., threshold=3.)),
                boost_and_discount=summary(*rank(*inputs, threshold=3.)),
                recovery_only=summary(*rank(*inputs, scale=40., discount=0.)),
                competitive=summary(*rank(*inputs)))


def diagnose(cache, outputs):
    report = {"scope": "Three rotations of the same validation products, with three search reviews "
                       "and two disjoint reference reviews. Half of the products have a reference. "
                       "Rotation 1 informed the settings. Neither proxy measures five-review test recall.",
              "settings": {"scale": SCALE, "discount": DISCOUNT, "threshold": THRESHOLD,
                           "weight": WEIGHT, "penalty": PENALTY}}
    for family in ("reference", "projected"):
        trials = []
        for i in range(3):
            with np.load(cache / f"{family}_trial_{i}.npz") as data:
                result = compare(data)
            old, new = result["calibrated"], result["competitive"]
            print(f"{family} rotation {i+1}: {old['hits']} -> {new['hits']} "
                  f"(+{new['gained']} / -{new['lost']})", flush=True)
            trials.append(result)
        report[family] = trials
    write_json(outputs / "analysis" / "competitive_diagnostic.json", report)


def predict(args):
    items, y, _, _ = split_info(args.data_dir, args.outputs)
    queries = [q["query_id"] for q in load_records(args.data_dir, "test_queries.json")]
    ids, scores = linked_scores(args.cache, len(items))
    graph = paths(args.cache)[1]
    if graph.shape != (len(queries), len(y)) or len(ids) != len(queries):
        raise ValueError("Test inputs and reference graph differ")
    index = np.full(len(items), -1, dtype=np.int32)
    index[y] = np.arange(len(y))
    refs = index[ids]
    strength = select(graph, refs.clip(min=0))
    best_id = y[np.asarray(graph.argmax(axis=1)).ravel()]
    peak = graph.max(axis=1).toarray().ravel()
    inputs = (ids, scores, refs >= 0, strength, best_id, peak)
    baseline, before, _ = calibrate(*inputs)
    filename = f"{args.student_id}_final.csv"
    check_baseline(args.outputs / "calibrated", baseline, queries, items, filename)
    ranked, inserted = rank(*inputs)
    if np.any(before & ~inserted):
        raise ValueError("An existing recovery was unexpectedly dropped")
    metrics = dict(method="Competitive reference reranking", reference_queries=len(y),
                   scale=SCALE, discount=DISCOUNT, recovery_threshold=THRESHOLD,
                   weight=WEIGHT, penalty=PENALTY, recovered_candidates=int(inserted.sum()),
                   newly_recovered=int((inserted & ~before).sum()),
                   changed_vs_calibrated=changed(baseline, ranked),
                   validation_note="Test inference only. See the two separate split-review diagnostics.")
    write_run("competitive", args, queries, items, ranked, metrics)
    check_baseline(args.outputs / "competitive", ranked, queries, items, filename)
    print("Verified CSV", len(queries), "changed sets", metrics["changed_vs_calibrated"],
          "sha256", metrics["submission_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--student-id", default="studentID")
    parser.add_argument("--diagnose", action="store_true", help="Run both proxies without generating test predictions")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("Expected a numeric student ID")
    if args.diagnose:
        diagnose(args.cache, args.outputs)
    else:
        predict(args)


if __name__ == "__main__":
    main()
