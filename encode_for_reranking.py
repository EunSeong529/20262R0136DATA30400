"""Cache normalized local encoder outputs for training and testing the reranker."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from run_bm25 import BASE, load_records
from run_dense import PRODUCT_LENGTH, REVIEW_LENGTH, encode, load_encoder, product_text, setup


def cache_vectors(rows, destination, model_dir, product=False, titles=False):
    length = 64 if titles else (PRODUCT_LENGTH if product else REVIEW_LENGTH)
    expected = (len(rows), 768) if product else (len(rows), 5, 768)
    if destination.exists():
        if np.load(destination, mmap_mode="r").shape != expected:
            raise ValueError(f"Unexpected cache shape in {destination}")
        return
    partial = destination.with_suffix(".partial")
    cursor = destination.with_suffix(".cursor")
    start = int(cursor.read_text()) if cursor.exists() and partial.exists() else 0
    vectors = np.lib.format.open_memmap(partial, dtype="float32", mode="r+" if start else "w+", shape=expected)
    tokenizer, model = load_encoder(model_dir)
    model.eval()
    size = 48 if product else 16
    with torch.inference_mode():
        for i in range(start, len(rows), size):
            batch = rows[i:i + size]
            if titles:
                texts = [" ".join((row["title"] or "", row["store"] or "")) for row in batch]
            elif product:
                texts = [product_text(row) for row in batch]
            else:
                texts = [r["text"] for row in batch for r in row["reviews"]]
            emb = encode(texts, tokenizer, model, length)
            vectors[i:i + len(batch)] = emb.cpu().numpy().reshape(len(batch), *expected[1:])
            end = i + len(batch)
            if end % (size * 200) == 0 or end == len(rows):
                vectors.flush()
                cursor.write_text(str(end))
                print(f"{destination.name}: {end:,}/{len(rows):,}", flush=True)
    del vectors
    partial.replace(destination)
    cursor.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--titles", action="store_true", help="Also encode title and store separately")
    args = parser.parse_args()
    setup()
    args.cache.mkdir(parents=True, exist_ok=True)
    for name in ("catalog", "train_gold", "test_queries"):
        path = args.data_dir / (name + ".json")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        stamp = args.cache / (name + ".sha256")
        if stamp.exists() and stamp.read_text() != checksum:
            raise ValueError("Input changed. Select a new cache directory.")
        stamp.write_text(checksum)
        data = load_records(args.data_dir, path.name)
        if name == "catalog":
            data.sort(key=lambda x: x["item_id"])
        cache_vectors(data, args.cache / (name + ".npy"), args.model_dir, name == "catalog")
        if name == "catalog" and args.titles:
            cache_vectors(data, args.cache / "title_store.npy", args.model_dir, True, titles=True)
        del data


if __name__ == "__main__":
    main()
