"""Combine the two original retrieval rankings once, using equal-weight RRF."""

import argparse
import csv
from collections import defaultdict
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

from run_bm25 import BASE, TOP_K, load_records, output_staging, write_json


def fuse(left, right):
    scores = defaultdict(float)
    for ranked in (left, right):
        for rank, item in enumerate(ranked, 1):
            scores[item] += 1 / (60 + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:TOP_K]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs")
    parser.add_argument("--student-id", default="studentID")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("Invalid student ID")
    labels = {r["query_id"]: r["item_id"] for r in load_records(args.data_dir, "train_gold.json")}
    catalog = {r["item_id"] for r in load_records(args.data_dir, "catalog.json")}
    validation = load_records(args.outputs / "bm25", "split.json")["validation_query_ids"]
    test = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    header = ["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)]
    modes = ("bm25", "dense", "fusion")
    hits = {m: set() for m in modes}
    output = args.outputs / "fusion"
    output.mkdir(parents=True, exist_ok=True)
    with output_staging(output) as stage:
        for name, ids in (("validation", validation), ("test", test)):
            filename = f"{name}_top100.csv"
            with ExitStack() as files:
                readers = []
                for method in modes[:2]:
                    source = files.enter_context((args.outputs / method / filename).open(encoding="utf-8", newline=""))
                    reader = csv.reader(source)
                    if next(reader) != header:
                        raise ValueError(f"Invalid {method} ranking header")
                    readers.append(reader)
                ranked = csv.writer(files.enter_context((stage / filename).open("w", newline="", encoding="utf-8")))
                ranked.writerow(header)
                if name == "test":
                    path = stage / f"{args.student_id}_final.csv"
                    submit = csv.writer(files.enter_context(path.open("w", newline="", encoding="utf-8")))
                    submit.writerow(header[:11])
                for qid, left, right in zip_longest(ids, *readers):
                    if qid is None or left is None or right is None or left[0] != qid or right[0] != qid:
                        raise ValueError("Candidate rows do not match the official query order")
                    candidates = [left[1:], right[1:]]
                    for items in candidates:
                        if len(items) != TOP_K or len(set(items)) != TOP_K or not catalog.issuperset(items):
                            raise ValueError(f"Invalid candidates for {qid}")
                    combined = fuse(*candidates)
                    ranked.writerow([qid, *combined])
                    if name == "test":
                        submit.writerow([qid, *combined[:10]])
                    else:
                        for method, items in zip(modes, [*candidates, combined]):
                            if labels[qid] in items[:10]:
                                hits[method].add(qid)
        best = max(modes[:2], key=lambda m: len(hits[m]))
        result = {"method": "BM25 + frozen dense, equal-weight RRF", "rrf_k": 60,
                  "candidates_per_input": TOP_K, "validation_queries": len(validation),
                  "test_queries": len(test), "hits_at_10": len(hits["fusion"]),
                  "recall_at_10": len(hits["fusion"]) / len(validation),
                  "stronger_input": best, "gained_vs_stronger": len(hits["fusion"] - hits[best]),
                  "lost_vs_stronger": len(hits[best] - hits["fusion"])}
        write_json(stage / "metrics.json", result)
        for file in stage.iterdir():
            file.replace(output / file.name)
    print(f"Fusion: {result['hits_at_10']}/{len(validation)} = {result['recall_at_10']:.4f}", flush=True)


if __name__ == "__main__":
    main()
