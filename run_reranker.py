"""Fit a candidate classifier on labeled review groups, evaluate and write predictions."""

import argparse
import csv
import hashlib
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from lexical_candidates import save_array
from run_bm25 import BASE, SEED, load_records, output_staging, write_json


def fit_ranker(candidates, features, targets, train):
    # Use the same candidate generator for every query. Keep all generated positives,
    # the 24 strongest candidates, and a regular subsample of lower-ranked competitors.
    positive = candidates == targets[:, None]
    positions = np.arange(candidates.shape[1])
    keep = train[:, None] & (candidates >= 0) & (positive | (positions < 24) | (positions % 8 == 0))
    model = HistGradientBoostingClassifier(learning_rate=0.09, max_iter=160, max_leaf_nodes=23,
                                            l2_regularization=2, min_samples_leaf=45,
                                            early_stopping=False, random_state=SEED)
    weights = np.where(np.where(keep)[1] >= 24, 8.0, 1.0)
    weights[positive[keep]] = 1.0
    model.fit(features[keep], positive[keep], sample_weight=weights)
    return model


def predict(model, features, candidates):
    scores = np.empty_like(candidates, dtype=np.float32)
    for start in range(0, len(scores), 512):
        rows = features[start:start + 512]
        batch = model.decision_function(rows.reshape(-1, rows.shape[2]))
        scores[start:start + len(rows)] = batch.reshape(rows.shape[:2])
    scores[candidates < 0] = -np.inf
    return scores


def sorted_predictions(scores, candidates):
    order = np.lexsort((candidates, -scores), axis=1)
    return np.take_along_axis(candidates, order, axis=1)


def write_predictions(path, query_ids, catalog_ids, ranked, k):
    if len(query_ids) != len(ranked) or len(set(query_ids)) != len(query_ids):
        raise ValueError("Query alignment failed")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, k + 1)])
        for qid, row in zip(query_ids, ranked[:, :k]):
            if row.min() < 0 or len(set(row)) != k:
                raise ValueError("Missing or repeated candidate")
            writer.writerow([qid, *catalog_ids[row]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    parser.add_argument("--student-id", default="studentID")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("Student ID must contain digits")
    data = load_records(args.data_dir, "train_gold.json")
    ids = np.array(sorted(r["item_id"] for r in load_records(args.data_dir, "catalog.json")))
    mapping = {v: i for i, v in enumerate(ids)}
    targets = np.array([mapping[r["item_id"]] for r in data])
    split = load_records(args.outputs / "bm25", "split.json")
    valid = set(split["validation_query_ids"])
    holdout = np.array([r["query_id"] in valid for r in data])
    val_ids = [r["query_id"] for r in data if r["query_id"] in valid]
    if val_ids != split["validation_query_ids"] or set(targets[holdout]) & set(targets[~holdout]):
        raise ValueError("Expected the original product-disjoint split")
    candidates = np.load(args.cache / "train_gold.candidates.npy")
    features = np.load(args.cache / "train_gold.features.npy", mmap_mode="r")
    print("Fitting candidate ranker on training queries only", flush=True)
    model = fit_ranker(candidates, features, targets, ~holdout)
    scores = predict(model, features[holdout], candidates[holdout])
    ranked = sorted_predictions(scores, candidates[holdout])
    val_truth = targets[holdout, None]
    overlap = (ranked == val_truth)
    hits = int(overlap[:, :10].any(1).sum())
    metrics = {"method": "field-aware candidate reranking", "training_queries": int(sum(~holdout)),
               "validation_queries": len(valid), "hits_at_10": hits, "recall_at_10": hits / len(valid),
               "candidate_recall": float(overlap.any(1).mean()), "seed": SEED}
    print(metrics, flush=True)
    save_array(args.cache / "validation_logits.npy", scores)
    write_json(args.cache / "validation_metrics.json", metrics)
    if args.validation_only:
        return
    print("Scoring test candidates", flush=True)
    test_ids = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    test_candidates = np.load(args.cache / "test_queries.candidates.npy")
    test_features = np.load(args.cache / "test_queries.features.npy", mmap_mode="r")
    test_scores = predict(model, test_features, test_candidates)
    save_array(args.cache / "test_logits.npy", test_scores)
    predicted = sorted_predictions(test_scores, test_candidates)
    output = args.outputs / "rerank"
    output.mkdir(exist_ok=True, parents=True)
    with output_staging(output) as stage:
        write_predictions(stage / "validation_top100.csv", val_ids, ids, ranked, 100)
        write_predictions(stage / "test_top100.csv", test_ids, ids, predicted, 100)
        submission = stage / f"{args.student_id}_final.csv"
        write_predictions(submission, test_ids, ids, predicted, 10)
        metrics.update(test_queries=len(test_ids), submission_sha256=hashlib.sha256(submission.read_bytes()).hexdigest())
        write_json(stage / "metrics.json", metrics)
        for file in stage.iterdir():
            file.replace(output / file.name)
    print("Reranked predictions saved", flush=True)


if __name__ == "__main__":
    main()
