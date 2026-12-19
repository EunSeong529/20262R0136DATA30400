"""Build the lexical baseline and evaluate it against the complete product catalog."""

import argparse
import csv
import json
import random
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


BASE = Path(__file__).resolve().parent
SEED = 42
TOP_K = 100
K1 = 1.2
B = 0.75


def load_records(directory, name):
    with (directory / name).open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@contextmanager
def output_staging(directory):
    # A standard directory inherits the workspace ACL on Windows. TemporaryDirectory
    # can restrict its files to the short-lived account that created the run.
    stage = directory / (".stage-" + uuid4().hex)
    stage.mkdir()
    try:
        yield stage
    finally:
        for child in stage.iterdir():
            child.unlink()
        stage.rmdir()


def validate_queries(rows, name):
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate query_id in {name}")
    for row in rows:
        if len(row["reviews"]) != 5 or any(not isinstance(rv["text"], str) for rv in row["reviews"]):
            raise ValueError(f"Expected five review texts for {row['query_id']}")


def make_split(rows):
    product_ids = sorted({row["item_id"] for row in rows})
    if len(product_ids) < 2:
        raise ValueError("At least two labeled products are needed for a product-level split")
    held_out = set(random.Random(SEED).sample(product_ids, max(1, len(product_ids) // 10)))
    validation = [row for row in rows if row["item_id"] in held_out]
    training_ids = [row["query_id"] for row in rows if row["item_id"] not in held_out]
    manifest = {"seed": SEED, "group_by": "item_id", "train_query_ids": training_ids,
                "validation_query_ids": [row["query_id"] for row in validation]}
    return validation, manifest


def build_index(catalog):
    fields = ("title", "store", "features", "description")
    documents = (" ".join(row[field] or "" for field in fields) for row in catalog)
    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    counts = vectorizer.fit_transform(documents).tocsr()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    frequencies = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log1p((len(catalog) - frequencies + 0.5) / (frequencies + 0.5))
    length_norm = K1 * (1 - B + B * lengths / lengths.mean())
    norm_per_entry = np.repeat(length_norm, np.diff(counts.indptr))
    tf = counts.data
    counts.data = (idf[counts.indices] * (tf * (K1 + 1) / (tf + norm_per_entry))).astype(np.float32)
    return vectorizer, counts.T.tocsr()


def best_indices(scores, k):
    # Catalog rows are sorted by item_id. Break ties at the cutoff by the same ID order.
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)[:k - len(above)]
    chosen = np.concatenate((above, ties))
    return chosen[np.lexsort((chosen, -scores[chosen]))]


def rank_queries(rows, vectorizer, postings, item_ids, output, submission=None):
    hits = 0
    ranks = [f"item_id_{i}" for i in range(1, TOP_K + 1)]
    output.writerow(["query_id", *ranks])
    if submission is not None:
        submission.writerow(["query_id", *ranks[:10]])
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        texts = (" ".join(review["text"] for review in row["reviews"]) for row in batch)
        queries = vectorizer.transform(texts)
        queries.data.fill(1)  # Five reviews provide evidence for a set of distinct query terms.
        scores = (queries @ postings).toarray()
        for row, score in zip(batch, scores):
            ranked = item_ids[best_indices(score, TOP_K)].tolist()
            output.writerow([row["query_id"], *ranked])
            if submission is not None:
                submission.writerow([row["query_id"], *ranked[:10]])
            elif row["item_id"] in ranked[:10]:
                hits += 1
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs" / "bm25")
    parser.add_argument("--student-id", default="studentID", help="Numeric ID for the Kaggle filename")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("--student-id must contain only digits")
    random.seed(SEED)
    np.random.seed(SEED)
    catalog = sorted(load_records(args.data_dir, "catalog.json"), key=lambda row: row["item_id"])
    train = load_records(args.data_dir, "train_gold.json")
    test = load_records(args.data_dir, "test_queries.json")
    validate_queries(train, "train_gold")
    validate_queries(test, "test_queries")
    item_ids = np.array([row["item_id"] for row in catalog])
    catalog_ids = set(item_ids)
    if len(catalog_ids) != len(catalog) or len(catalog) < TOP_K:
        raise ValueError("Catalog needs unique item IDs and at least 100 products")
    if any(row["item_id"] not in catalog_ids for row in train):
        raise ValueError("A training item_id is absent from the catalog")
    validation, manifest = make_split(train)
    print(f"Indexing {len(catalog):,} products; evaluating {len(validation):,} held-out queries", flush=True)
    vectorizer, postings = build_index(catalog)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output_staging(args.output_dir) as stage:
        write_json(stage / "split.json", manifest)
        with (stage / "validation_top100.csv").open("w", encoding="utf-8", newline="") as file:
            hits = rank_queries(validation, vectorizer, postings, item_ids, csv.writer(file))
        metrics = {"method": "BM25", "seed": SEED, "k1": K1, "b": B,
                   "catalog_size": len(catalog), "training_queries": len(manifest["train_query_ids"]),
                   "validation_queries": len(validation), "hits_at_10": hits,
                   "recall_at_10": hits / len(validation), "test_queries": len(test)}
        print(f"Validation Recall@10 = {hits}/{len(validation)} = {metrics['recall_at_10']:.4f}", flush=True)
        submission_path = stage / f"{args.student_id}_final.csv"
        with (stage / "test_top100.csv").open("w", encoding="utf-8", newline="") as candidates:
            with submission_path.open("w", encoding="utf-8", newline="") as submission:
                rank_queries(test, vectorizer, postings, item_ids, csv.writer(candidates), csv.writer(submission))
        write_json(stage / "metrics.json", metrics)
        for file in stage.iterdir():
            file.replace(args.output_dir / file.name)
    print(f"Wrote {len(test):,} predictions to {args.output_dir / submission_path.name}", flush=True)


if __name__ == "__main__":
    main()
