"""Train the dense retriever for one epoch with BM25 hard negatives."""

import argparse
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from run_bm25 import BASE, SEED, build_index, load_records, write_json
from run_dense import MODEL, REVISION, PRODUCT_LENGTH, encode, load_encoder, product_text, query_vectors, read_splits, setup


BATCH = 4
TEMPERATURE = 0.05
LEARNING_RATE = 1e-5


def digest(path):
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            hasher.update(block)
    return hasher.hexdigest()


def mine_negatives(rows, catalog):
    vectorizer, postings = build_index(catalog)
    index = {row["item_id"]: i for i, row in enumerate(catalog)}
    negatives = []
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        queries = vectorizer.transform(" ".join(r["text"] for r in row["reviews"]) for row in batch)
        queries.data.fill(1)
        scores = (queries @ postings).toarray()
        for row, values in zip(batch, scores):
            values[index[row["item_id"]]] = -np.inf
            negatives.append(catalog[int(np.argmax(values))]["item_id"])
    return negatives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--split-file", type=Path, default=BASE / "outputs/bm25/split.json")
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned base checkpoint")
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs/ranker")
    parser.add_argument("--resume", action="store_true", help="Resume a saved training state")
    args = parser.parse_args()
    setup()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, _ = read_splits(args.data_dir, args.split_file)
    catalog = sorted(load_records(args.data_dir, "catalog.json"), key=lambda r: r["item_id"])
    config = {"base": MODEL, "revision": REVISION, "seed": SEED, "epochs": 1, "batch": BATCH,
              "learning_rate": LEARNING_RATE, "temperature": TEMPERATURE, "warmup_fraction": 0.05,
              "train_sha256": digest(args.data_dir / "train_gold.json"),
              "catalog_sha256": digest(args.data_dir / "catalog.json"), "split_sha256": digest(args.split_file)}
    print(f"Mining one BM25 hard negative for each of {len(train):,} training queries", flush=True)
    negatives = mine_negatives(train, catalog)
    products = {r["item_id"]: product_text(r) for r in catalog}
    order = list(range(len(train)))
    random.Random(SEED).shuffle(order)
    steps = math.ceil(len(order) / BATCH)
    tokenizer, model = load_encoder(args.model_dir)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    state_path = args.output_dir / "resume.pt"
    start_step = 0
    total_loss = 0.0
    if args.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration differs from the current run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        start_step, total_loss = state["step"], state["total_loss"]
        del state
    for step in range(start_step, steps):
        indices = order[step * BATCH:(step + 1) * BATCH]
        batch = [train[i] for i in indices]
        doc_ids = [item for i in indices for item in (train[i]["item_id"], negatives[i])]
        optimizer.zero_grad(set_to_none=True)
        queries = query_vectors(batch, tokenizer, model)
        documents = encode([products[i] for i in doc_ids], tokenizer, model, PRODUCT_LENGTH)
        logits = queries @ documents.T / TEMPERATURE
        targets = torch.arange(len(batch), device="cuda") * 2
        # A positive sampled for another query may also occur in a negative column.
        repeated_positive = [[item == row["item_id"] and j != 2 * i for j, item in enumerate(doc_ids)]
                             for i, row in enumerate(batch)]
        logits = logits.masked_fill(torch.tensor(repeated_positive, device="cuda"), -torch.inf)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss).item():
            raise ValueError(f"Non-finite loss at step {step + 1}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        total_loss += loss.item()
        completed = step + 1
        if completed == 1 or completed % 250 == 0 or completed == steps:
            print(f"Training {completed}/{steps}, mean loss {total_loss / completed:.4f}", flush=True)
        if completed % 1000 == 0 or completed == steps:
            tmp = state_path.with_suffix(".tmp")
            torch.save({"config": config, "step": completed, "total_loss": total_loss,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state()}, tmp)
            tmp.replace(state_path)
    export = args.output_dir / "checkpoint"
    model.save_pretrained(export)
    tokenizer.save_pretrained(export)
    write_json(args.output_dir / "training.json", {**config, "queries": len(train), "steps": steps,
                                                    "mean_training_loss": total_loss / steps})
    print(f"Saved the trained encoder to {export.name}", flush=True)


if __name__ == "__main__":
    main()
