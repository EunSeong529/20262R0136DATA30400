"""Fit and score the multi-view candidate ranker, with a soft penalty for competing queries."""
import argparse
import hashlib
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from lexical_candidates import save_array
from multiview import split_info
from run_bm25 import BASE, SEED, load_records, output_staging, write_json
from run_reranker import fit_ranker, predict, sorted_predictions, write_predictions


def adjust(scores, ids, n_products, temperature=1., prior=.25, strength=.75):
    # Penalize mass from OTHER groups only. There is no one-query-per-item constraint.
    probs = np.exp((scores - scores.max(1, keepdims=True)) / temperature)
    probs /= probs.sum(1, keepdims=True)
    odds = probs / np.maximum(1 - probs, 1.e-4)
    mass = np.bincount(ids.ravel(), weights=odds.ravel(), minlength=n_products)
    others = np.maximum(0, mass[ids] - odds)
    return scores - strength * np.log(prior + others)


def score_validation(cache, ids, targets, valid):
    candidates = np.load(cache / "train_gold.multi_ids.npy")
    features = np.load(cache / "train_gold.multi_features.npy", mmap_mode="r")
    if candidates.shape != features.shape[:2] or len(candidates) != len(targets):
        raise ValueError("Mismatched cached features")
    logits = np.empty_like(candidates, dtype=np.float32)
    print(f"Fitting ranker on {int((~valid).sum()):,} training queries", flush=True)
    model = fit_ranker(candidates, features, targets, ~valid)
    logits[valid] = predict(model, features[valid], candidates[valid])
    base = sorted_predictions(logits[valid], candidates[valid])
    initial = int((base[:, :10] == targets[valid, None]).any(1).sum())
    print("Before competition adjustment:", initial, flush=True)
    # Score the other groups without using their own labels to fit the trees.
    folds = np.array_split(np.random.default_rng(SEED).permutation(np.flatnonzero(~valid)), 2)
    for i, fold in enumerate(folds):
        print("Scoring competitors, part", i + 1, flush=True)
        mask = ~valid
        mask[fold] = False
        trees = fit_ranker(candidates, features, targets, mask)
        for group in np.array_split(fold, 12):
            logits[group] = predict(trees, features[group], candidates[group])
    save_array(cache / "multi_validation_pool.npy", logits)
    final = adjust(logits, candidates, len(ids))[valid]
    ranked = sorted_predictions(final, candidates[valid])
    found = ranked == targets[valid, None]
    hits = int(found[:, :10].any(1).sum())
    metrics = {"method": "multi-view retrieval with soft competition", "seed": SEED,
               "training_queries": int((~valid).sum()), "validation_queries": int(valid.sum()),
               "hits_at_10": hits, "hits_before_adjustment": initial,
               "recall_at_10": float(hits / valid.sum()), "candidate_recall": float(found.any(1).mean()),
               "candidates": int(ranked.shape[1])}
    print(metrics, flush=True)
    return model, ranked, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    parser.add_argument("--student-id", default="studentID")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("Expected a numeric student ID")
    ids, targets, valid, val_ids = split_info(args.data_dir, args.outputs)
    model, ranked, metrics = score_validation(args.cache, ids, targets, valid)
    if args.validation_only:
        return
    print("Scoring the separate pool of test queries", flush=True)
    test_ids = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    candidates = np.load(args.cache / "test_queries.multi_ids.npy")
    features = np.load(args.cache / "test_queries.multi_features.npy", mmap_mode="r")
    logits = predict(model, features, candidates)
    save_array(args.cache / "multi_test_pool.npy", logits)
    predicted = sorted_predictions(adjust(logits, candidates, len(ids)), candidates)
    output = args.outputs / "multiview"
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
    print("Saved multi-view predictions", flush=True)


if __name__ == "__main__":
    main()
