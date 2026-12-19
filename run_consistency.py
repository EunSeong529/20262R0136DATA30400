"""Add review metadata consistency to competitive reference reranking."""
import argparse
from pathlib import Path

from review_consistency import fit, metadata, evidence
from run_bm25 import BASE, SEED, load_records, write_json
from multiview import split_info
from run_calibrated import changed, check_baseline, linked_scores
from run_competitive import rank
from run_linked import write_run
from link_features import paths, select
import numpy as np


WEIGHT = .8
LIMIT = 3.


def calibrated_evidence(log_odds):
    return np.clip(WEIGHT * log_odds, -LIMIT, LIMIT)


def compare(inputs, gold, available, odds):
    baseline, inserted = rank(*inputs)
    new, new_inserted = rank(*inputs, correction=calibrated_evidence(odds))
    if not np.array_equal(inserted, new_inserted):
        raise ValueError("The recovery rule must stay fixed")
    b = (baseline[:, :10] == gold[:, None]).any(1)
    z = (new[:, :10] == gold[:, None]).any(1)

    def counts(mask):
        return dict(queries=int(mask.sum()), competitive=int((b & mask).sum()),
                    consistency=int((z & mask).sum()), gained=int((z & ~b & mask).sum()),
                    lost=int((b & ~z & mask).sum()))

    return dict(overall=counts(np.ones(len(b), dtype=bool)), with_reference=counts(available),
                without_reference=counts(~available))


def diagnose(args, model, source, y, valid, lookup):
    report = {"scope": "The same 2,000 held-out products in three rotations. Rotation 1 was used "
                       "to choose the correction. These are three-review proxies, not test recall.",
              "weight": WEIGHT, "clip": LIMIT, "train_products": int((~valid).sum())}
    rows = np.flatnonzero(valid)
    for family in ("reference", "projected"):
        trials = []
        for i in range(3):
            pos = np.roll(np.arange(5), 2 * i)
            with np.load(args.cache / f"{family}_trial_{i}.npz") as d:
                gold, candidates, ref_ids = d["gold"], d["ids"], d["ref_ids"]
                expected = np.random.default_rng(SEED + i).permutation(rows)[:len(rows)//2]
                if not (np.array_equal(gold, y[valid]) and
                        np.array_equal(ref_ids, y[np.r_[np.flatnonzero(~valid), expected]]) and
                        np.array_equal(d["available"], np.isin(gold, ref_ids))):
                    raise ValueError("Reference trial and split disagree")
                known = np.isin(candidates, ref_ids)
                ref_rows = np.where(known, lookup[candidates], -1)
                # Keep query and reference reviews disjoint on every validation product.
                odds = evidence(model, source[valid][:, pos[2:]], source[:, pos[:2]], ref_rows)
                inputs = (candidates, d["logits"], known, d["affinity"],
                          d["extra"][:, 0], d["extra_affinity"][:, 0])
                result = compare(inputs, gold, d["available"], odds)
            trials.append(result)
            print(family, i+1, result, flush=True)
        report[family] = trials
    write_json(args.outputs / "analysis" / "consistency_diagnostic.json", report)


def predict(args, model, source, items, y, lookup):
    queries = [q["query_id"] for q in load_records(args.data_dir, "test_queries.json")]
    ids, scores = linked_scores(args.cache, len(items))
    graph = paths(args.cache)[1]
    if graph.shape != (len(queries), len(y)) or len(ids) != len(queries):
        raise ValueError("Inconsistent test cache")
    refs = lookup[ids]
    affinity = select(graph, refs.clip(min=0))
    best = y[np.asarray(graph.argmax(axis=1)).ravel()]
    peak = graph.max(axis=1).toarray().ravel()
    inputs = (ids, scores, refs >= 0, affinity, best, peak)
    baseline, original = rank(*inputs)
    filename = f"{args.student_id}_final.csv"
    check_baseline(args.outputs / "competitive", baseline, queries, items, filename)
    test = metadata(args.data_dir, "test_queries")
    # Match the training group sizes. Each test review is used three times and
    # each reference review twice, with different partners across rotations.
    total = np.zeros_like(scores, dtype=np.float64)
    for i in range(5):
        q = np.roll(np.arange(5), i)[2:]
        r = np.roll(np.arange(5), 2*i)[:2]
        total += evidence(model, test[:, q], source[:, r], refs)
        print("Scored metadata view", i + 1, "of 5", flush=True)
    correction = calibrated_evidence(total / 5.)
    predicted, inserted = rank(*inputs, correction=correction)
    if not np.array_equal(original, inserted):
        raise ValueError("Unexpected change to recovery")
    metrics = dict(method="Review consistency reranking", reference_queries=len(y), weight=WEIGHT,
                   clip=LIMIT, views=5, recovered_candidates=int(inserted.sum()),
                   changed_vs_competitive=changed(baseline, predicted),
                   validation_note="No full-reference validation score. See consistency_diagnostic.json.")
    write_run("consistency", args, queries, items, predicted, metrics)
    check_baseline(args.outputs / "consistency", predicted, queries, items, filename)
    print("Verified", metrics, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    p.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    p.add_argument("--data-dir", type=Path, default=BASE / "data")
    p.add_argument("--student-id", default="studentID")
    p.add_argument("--diagnose", action="store_true", help="Also compare both split-review proxies")
    p.add_argument("--diagnose-only", action="store_true")
    args = p.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        p.error("Expected a numeric student ID")
    items, y, valid, _ = split_info(args.data_dir, args.outputs)
    lookup = np.full(len(items), -1, dtype=np.int32)
    lookup[y] = np.arange(len(y))
    source = metadata(args.data_dir, "train_gold")
    print("Fitting metadata classifier on", int((~valid).sum()), "training products", flush=True)
    model = fit(args.cache, source, y, valid, len(items))
    if args.diagnose or args.diagnose_only:
        diagnose(args, model, source, y, valid, lookup)
    if not args.diagnose_only:
        predict(args, model, source, items, y, lookup)


if __name__ == "__main__":
    main()
