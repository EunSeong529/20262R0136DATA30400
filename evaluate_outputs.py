"""Verify saved runs against the official data and prepare local results."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import numpy as np

from run_bm25 import BASE, TOP_K, load_records, write_json


METHODS = ("bm25", "dense", "tuned", "fusion", "rerank", "multiview", "listwise", "linked")
EXTRA_RUNS = ("calibrated", "all_refs", "competitive", "consistency", "adaptive", "support", "ensemble")
SUBMISSIONS = METHODS + ("anchored",) + EXTRA_RUNS
DEFAULT_REPLAY = "competitive"


def read_leaderboard(path):
    scores = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in SUBMISSIONS or method in seen:
                raise ValueError("Unknown or duplicate method in Kaggle scores")
            seen.add(method)
            value = row["kaggle_recall_at_10"].strip()
            if value:
                score = float(value)
                if not 0 <= score <= 1:
                    raise ValueError("Kaggle Recall@10 must be between 0 and 1")
                scores[method] = score
    return scores


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_method(path, ids, catalog, predictions=None):
    header = ["query_id"] + [f"item_id_{n}" for n in range(1, TOP_K + 1)]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != header:
            raise ValueError(f"Invalid ranking header in {path}")
        if predictions is not None and next(predictions) != header[:11]:
            raise ValueError("Submission header differs from the course example")
        for qid, row in zip_longest(ids, reader):
            if row is None or qid is None or row[0] != qid:
                raise ValueError(f"Unexpected query order in {path}")
            items = row[1:]
            if len(items) != TOP_K or len(set(items)) != TOP_K or not catalog.issuperset(items):
                raise ValueError(f"Invalid product list for {qid}")
            if predictions is not None and next(predictions, None) != row[:11]:
                raise ValueError(f"Submission disagrees with the ranking for {qid}")
            yield qid, items
        if predictions is not None and next(predictions, None) is not None:
            raise ValueError("Extra submission rows")


def tokens(text):
    return set(re.findall(r"[a-z][a-z0-9-]{2,}", text.lower()))


def case_examples(winner, validation, catalog, rankings):
    fields = ("title", "store", "features", "description")
    def metadata_terms(product):
        return tokens(" ".join(product[field] for field in fields))

    frequencies = Counter()
    for product in catalog.values():
        frequencies.update(metadata_terms(product))
    examples = {}
    best_scores = {}
    for row in validation:
        qid, gold = row["query_id"], row["item_id"]
        top, rank = rankings[winner][qid]
        lexical_rank = rankings["bm25"][qid][1]
        if rank == 1 and (lexical_rank is None or lexical_rank > 10):
            kind = "success"
        elif rank is None or rank > 10:
            kind = "failure"
        else:
            continue
        gold_product, first_product = catalog[gold], catalog[top]
        if any(not p["title"].isascii() or not 6 <= len(p["title"]) <= 150 for p in (gold_product, first_product)):
            continue
        review_terms = set().union(*(tokens(r["text"]) for r in row["reviews"]))
        def clues(product):
            shared = review_terms & metadata_terms(product)
            return sorted((w for w in shared if 1 <= frequencies[w] <= len(catalog) // 20),
                          key=lambda w: (frequencies[w], w))
        true_clues, top_clues = clues(gold_product), clues(first_product)
        common = [w for w in true_clues if w in set(top_clues)]
        if kind == "success":
            score = (min(len(true_clues), 3), -len(gold_product["title"]))
        else:
            score = (bool(lexical_rank and lexical_rank <= 10), min(len(common), 2),
                     min(len(true_clues), 3), -len(gold_product["title"]) - len(first_product["title"]))
        if kind in best_scores and score <= best_scores[kind]:
            continue
        best_scores[kind] = score
        examples[kind] = {
            "query_id": qid, "correct_id": gold, "correct_title": gold_product["title"],
            "predicted_first_id": top, "predicted_first_title": first_product["title"],
            "correct_ranks_in_top100": {m: rankings[m][qid][1] for m in METHODS},
            "terms_shared_with_correct_product": true_clues[:4],
            "terms_shared_with_top_prediction": top_clues[:4],
            "terms_shared_with_both_products": common[:4],
        }
    return examples


def ablations(outputs, cache, valid, labeled):
    # Logits are in the original multi-view top-64 order. Read no test labels.
    with (outputs / "multiview/validation_top100.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        rows = list(reader)
    if [row[0] for row in rows] != valid:
        raise ValueError("Multi-view shortlist order changed")
    items = np.array([row[1:65] for row in rows])
    positives = np.array([labeled[q]["item_id"] for q in valid])
    results = {}
    for method in ("base", "late", "neighbors", "both", "extended"):
        file = cache / f"listwise_val_{method}.npy"
        if not file.exists():
            continue
        logits = np.load(file)
        if logits.shape != items.shape or not np.isfinite(logits).all():
            raise ValueError("Unexpected ablation scores")
        order = np.lexsort((items, -logits), axis=1)
        final = np.take_along_axis(items, order[:, :10], axis=1)
        results[method] = int((final == positives[:, None]).any(1).sum())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs")
    parser.add_argument("--ranker-dir", type=Path, default=BASE / "outputs/ranker")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--student-id", default="studentID")
    args = parser.parse_args()
    catalog = {r["item_id"]: r for r in load_records(args.data_dir, "catalog.json")}
    catalog_ids = set(catalog)
    labeled = {r["query_id"]: r for r in load_records(args.data_dir, "train_gold.json")}
    split = load_records(args.outputs / "bm25", "split.json")
    valid = split["validation_query_ids"]
    test = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    if len(valid) != len(set(valid)) or len(test) != len(set(test)):
        raise ValueError("Duplicate input query IDs")
    train_products = {labeled[q]["item_id"] for q in split["train_query_ids"]}
    if train_products & {labeled[q]["item_id"] for q in valid}:
        raise ValueError("Training/validation product overlap")
    training = load_records(args.ranker_dir, "training.json")
    for key, source in (("train_sha256", args.data_dir / "train_gold.json"),
                        ("catalog_sha256", args.data_dir / "catalog.json"),
                        ("split_sha256", args.outputs / "bm25/split.json")):
        if sha256_file(source) != training[key]:
            raise ValueError(f"Saved ranker was trained with a different input: {source.name}")
    rankings, hits = {}, {}
    for method in METHODS:
        folder = args.outputs / method
        rankings[method] = {}
        hits[method] = set()
        for qid, items in verify_method(folder / "validation_top100.csv", valid, catalog_ids):
            gold = labeled[qid]["item_id"]
            rank = items.index(gold) + 1 if gold in items else None
            rankings[method][qid] = (items[0], rank)
            if rank and rank <= 10:
                hits[method].add(qid)
        metrics = load_records(folder, "metrics.json")
        if len(hits[method]) != metrics["hits_at_10"] or len(hits[method]) / len(valid) != metrics["recall_at_10"]:
            raise ValueError(f"Saved metric disagrees with saved predictions for {method}")
        with (folder / f"{args.student_id}_final.csv").open(encoding="utf-8", newline="") as f:
            for _ in verify_method(folder / "test_top100.csv", test, catalog_ids, csv.reader(f)):
                pass
    test_only = ["anchored"] + [m for m in EXTRA_RUNS if (args.outputs / m).is_dir()]
    for method in test_only:
        folder = args.outputs / method
        filename = folder / f"{args.student_id}_final.csv"
        with filename.open(encoding="utf-8", newline="") as f:
            for _ in verify_method(folder / "test_top100.csv", test, catalog_ids, csv.reader(f)):
                pass
        if sha256_file(filename) != load_records(folder, "metrics.json")["submission_sha256"]:
            raise ValueError(f"Saved submission checksum changed for {method}")
    winner = max(METHODS, key=lambda m: len(hits[m]))
    report = args.outputs / "analysis"
    report.mkdir(exist_ok=True)
    score_file = report / "kaggle_scores.csv"
    if not score_file.exists():
        with score_file.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "kaggle_recall_at_10"])
            writer.writerows((m, "") for m in SUBMISSIONS)
    leaderboard = read_leaderboard(score_file)
    with (report / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "validation_hits", "validation_queries", "validation_recall_at_10",
                         "kaggle_recall_at_10", "verified_test_queries"])
        for method in METHODS:
            writer.writerow([method, len(hits[method]), len(valid), len(hits[method]) / len(valid),
                             leaderboard.get(method, ""), len(test)])
        for method in test_only:
            writer.writerow([method, "", "", "", leaderboard.get(method, ""), len(test)])
    comparisons = {}
    for a, b in (("dense", "bm25"), ("tuned", "dense"), ("fusion", "dense"), ("fusion", "bm25"),
                 ("rerank", "dense"), ("multiview", "rerank"), ("listwise", "multiview"),
                 ("linked", "listwise")):
        comparisons[f"{a}_vs_{b}"] = {"gained": len(hits[a] - hits[b]), "lost": len(hits[b] - hits[a]),
                                        "both": len(hits[a] & hits[b]), "neither": len(valid) - len(hits[a] | hits[b])}
    sizes = Counter(record["category_path"] for record in labeled.values())
    strata = []
    for size in sorted(set(sizes.values())):
        group = {qid for qid in valid if sizes[labeled[qid]["category_path"]] == size}
        if group:
            strata.append({"labeled_per_category": size, "validation_queries": len(group),
                           "rerank_hits": len(group & hits["rerank"]),
                           "multiview_hits": len(group & hits["multiview"]),
                           "listwise_hits": len(group & hits["listwise"]),
                           "linked_hits": len(group & hits["linked"])})
    ablation = ablations(args.outputs, args.cache, valid, labeled)
    write_json(report / "comparison.json", {"validation_winner": winner, "comparisons": comparisons,
                                             "listwise_unblended_hits": ablation,
                                             "by_category_size": strata})
    write_json(report / "cases.json", case_examples(winner, [labeled[q] for q in valid], catalog, rankings))
    submission_name = f"{args.student_id}_final.csv"
    write_json(report / "verification.json", {
        "catalog_items": len(catalog), "validation_queries": len(valid), "test_queries_per_method": len(test),
        "trained_input_hashes_match": True,
        "submission_sha256": {m: sha256_file(args.outputs / m / submission_name) for m in (*METHODS, *test_only)},
        "trained_weights_sha256": sha256_file(args.ranker_dir / "checkpoint/model.safetensors"),
    })
    print(json.dumps({"verified_test_rows_per_method": len(test), "validation_queries": len(valid),
                      "validation_hits": {m: len(hits[m]) for m in METHODS}, "winner": winner,
                      "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
