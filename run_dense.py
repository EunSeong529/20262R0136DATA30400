"""Encode all products and five reviews per query, then search the full catalog."""

import argparse
import csv
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from run_bm25 import BASE, SEED, TOP_K, best_indices, load_records, output_staging, validate_queries, write_json


MODEL = "facebook/contriever-msmarco"
REVISION = "abe8c1493371369031bcb1e02acb754cf4e162fa"
PRODUCT_LENGTH = 160
REVIEW_LENGTH = 96


def setup():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires a CUDA GPU.")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_encoder(model_dir=None):
    source = model_dir or MODEL
    options = {"local_files_only": True} if model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModel.from_pretrained(source, **options).cuda()
    return tokenizer, model


def product_text(row):
    return " ".join(row[field] or "" for field in ("title", "store", "features", "description"))


def encode(texts, tokenizer, model, length):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=length, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        hidden = model(**inputs).last_hidden_state
    mask = inputs.attention_mask.unsqueeze(-1)
    pooled = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1)
    return F.normalize(pooled, dim=-1)


def query_vectors(rows, tokenizer, model):
    texts = [review["text"] for row in rows for review in row["reviews"]]
    vectors = encode(texts, tokenizer, model, REVIEW_LENGTH).reshape(len(rows), 5, -1)
    return F.normalize(vectors.mean(dim=1), dim=-1)


def read_splits(data_dir, split_file):
    labeled = load_records(data_dir, "train_gold.json")
    validate_queries(labeled, "train_gold")
    records = {row["query_id"]: row for row in labeled}
    split = load_records(split_file.parent, split_file.name)
    training = [records[q] for q in split["train_query_ids"]]
    validation = [records[q] for q in split["validation_query_ids"]]
    if len(training) + len(validation) != len(records) or set(records) != set(split["train_query_ids"] + split["validation_query_ids"]):
        raise ValueError("Split does not cover the labeled queries exactly once")
    if {r["item_id"] for r in training} & {r["item_id"] for r in validation}:
        raise ValueError("A product appears in both training and validation")
    return training, validation


@torch.inference_mode()
def retrieve(rows, catalog_vectors, item_ids, tokenizer, model, ranked, submission=None):
    header = ["query_id"] + [f"item_id_{i}" for i in range(1, TOP_K + 1)]
    ranked.writerow(header)
    if submission is not None:
        submission.writerow(header[:11])
    hits = 0
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        scores = (query_vectors(batch, tokenizer, model) @ catalog_vectors.T).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite retrieval scores")
        for row, score in zip(batch, scores):
            ids = item_ids[best_indices(score, TOP_K)].tolist()
            ranked.writerow([row["query_id"], *ids])
            if submission is None:
                hits += row["item_id"] in ids[:10]
            else:
                submission.writerow([row["query_id"], *ids[:10]])
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--split-file", type=Path, default=BASE / "outputs/bm25/split.json")
    parser.add_argument("--model-dir", type=Path, help="Pinned local snapshot or trained checkpoint folder")
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs/dense")
    parser.add_argument("--student-id", default="studentID")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("Invalid student ID")
    setup()
    catalog = sorted(load_records(args.data_dir, "catalog.json"), key=lambda r: r["item_id"])
    _, validation = read_splits(args.data_dir, args.split_file)
    test = load_records(args.data_dir, "test_queries.json")
    validate_queries(test, "test_queries")
    ids = np.array([r["item_id"] for r in catalog])
    if len(set(ids)) != len(ids) or len(ids) < TOP_K:
        raise ValueError("Invalid catalog")
    tokenizer, model = load_encoder(args.model_dir)
    model.eval()
    print(f"Encoding {len(catalog):,} products on {torch.cuda.get_device_name(0)}", flush=True)
    with torch.inference_mode():
        catalog_vectors = torch.cat([
            encode([product_text(r) for r in catalog[i:i + 32]], tokenizer, model, PRODUCT_LENGTH)
            for i in range(0, len(catalog), 32)
        ])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output_staging(args.output_dir) as stage:
        with (stage / "validation_top100.csv").open("w", encoding="utf-8", newline="") as stream:
            hits = retrieve(validation, catalog_vectors, ids, tokenizer, model, csv.writer(stream))
        print(f"Validation Recall@10: {hits}/{len(validation)} = {hits / len(validation):.4f}", flush=True)
        with (stage / "test_top100.csv").open("w", encoding="utf-8", newline="") as ranks:
            with (stage / f"{args.student_id}_final.csv").open("w", encoding="utf-8", newline="") as predictions:
                retrieve(test, catalog_vectors, ids, tokenizer, model, csv.writer(ranks), csv.writer(predictions))
        write_json(stage / "metrics.json", {
            "base_model": MODEL, "base_revision": REVISION, "seed": SEED, "catalog_size": len(catalog),
            "review_max_tokens": REVIEW_LENGTH, "product_max_tokens": PRODUCT_LENGTH,
            "validation_queries": len(validation), "hits_at_10": hits,
            "recall_at_10": hits / len(validation), "test_queries": len(test),
        })
        for file in stage.iterdir():
            file.replace(args.output_dir / file.name)
    print(f"Saved rankings and {len(test):,} submission rows", flush=True)


if __name__ == "__main__":
    main()
