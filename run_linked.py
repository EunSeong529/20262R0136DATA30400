"""Widen the reranking list and transfer evidence over learned review links."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from link_features import paths, select
from multiview import split_info
from review_links import anchor_adjust
from lexical_candidates import save_array
from run_bm25 import BASE, load_records, output_staging, write_json
from run_dense import setup
from run_listwise import SEEDS, CORRECTION, inputs, normalize, predict, train_one
from run_reranker import sorted_predictions, write_predictions

WIDTH = 128
EXTRA = ["late", "neighbors", "details", "paths"]


def train(args, ids, y, valid):
    candidates, prior, x = inputs(args.cache, "train_gold", len(ids), EXTRA, WIDTH)
    train_rows = torch.as_tensor(np.flatnonzero(~valid), dtype=torch.long, device="cuda")
    std, mu = torch.std_mean(x[train_rows].flatten(0,1), dim=0, unbiased=False)
    x, stats = normalize(x, (mu, std.clamp(min=1.e-5)))
    match = candidates[:, :WIDTH] == y[:, None]
    labels = torch.as_tensor(np.where(match.any(1), match.argmax(1), -1), dtype=torch.long, device="cuda")
    used = train_rows[labels[train_rows] >= 0]
    dev = torch.as_tensor(np.flatnonzero(valid), dtype=torch.long, device="cuda")
    models = []
    for seed in SEEDS:
        print("Training linked ranker", seed, flush=True)
        models.append(train_one(seed, x, prior, used, labels, dev, False, average_from=3))
    logits = np.mean([predict(m, x[dev], prior[dev]) for m in models], axis=0)
    save_array(args.cache / "linked_validation.npy", logits)
    base = prior[dev].cpu().numpy()
    ranked = sorted_predictions(base + CORRECTION * (logits-base), candidates[valid,:WIDTH])
    hits = int((ranked[:, :10] == y[valid, None]).any(1).sum())
    metrics = {"method":"Linked review reranking", "seeds": SEEDS, "training_queries": len(train_rows),
               "training_lists":len(used), "shortlist_size": WIDTH, "validation_queries":len(dev),
               "hits_at_10": hits, "recall_at_10": hits/len(dev),
               "shortlist_recall": float(match[valid].any(1).mean()), "correction_weight":CORRECTION}
    print(metrics, flush=True)
    return models, stats, ranked, metrics


def anchor_ranking(cache, candidates, scores, n, y, valid):
    # Reference links are only available from test queries into the training pool.
    # Ignore every validation label, including when forming the lookup table.
    _, graph = paths(cache)
    lookup = np.full(n, -1, dtype=np.int32)
    lookup[y[~valid]] = np.flatnonzero(~valid)
    rows = lookup[candidates]
    strength = select(graph, rows.clip(min=0))
    lift = np.where(rows >= 0, anchor_adjust(strength), 0.)
    return sorted_predictions(scores + lift, candidates)


def write_run(folder, args, test_ids, ids, predicted, metrics, validation=None):
    output = args.outputs / folder
    output.mkdir(exist_ok=True, parents=True)
    with output_staging(output) as stage:
        if validation is not None:
            write_predictions(stage / "validation_top100.csv", validation[0], ids, validation[1], 100)
        write_predictions(stage / "test_top100.csv", test_ids, ids, predicted, 100)
        submission = stage / f"{args.student_id}_final.csv"
        write_predictions(submission, test_ids, ids, predicted, 10)
        metrics.update(test_queries=len(test_ids), submission_sha256=hashlib.sha256(submission.read_bytes()).hexdigest())
        write_json(stage / "metrics.json", metrics)
        for file in stage.iterdir():
            file.replace(output / file.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=BASE / "data")
    p.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    p.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    p.add_argument("--student-id", default="studentID")
    args = p.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        p.error("Expected a numeric student ID")
    setup()
    ids, y, valid, val_ids = split_info(args.data_dir, args.outputs)
    models, stats, ranked, metrics = train(args, ids, y, valid)
    torch.cuda.empty_cache()
    test_ids = [r["query_id"] for r in load_records(args.data_dir,"test_queries.json")]
    candidates, prior, x = inputs(args.cache, "test_queries", len(ids), EXTRA, WIDTH)
    x, _ = normalize(x, stats)
    logits = np.mean([predict(model,x,prior) for model in models], axis=0)
    save_array(args.cache / "linked_test.npy", logits)
    base = prior.cpu().numpy()
    scores = base + CORRECTION * (logits-base)
    candidates = candidates[:,:WIDTH]
    predicted = sorted_predictions(scores, candidates)
    write_run("linked", args, test_ids, ids, predicted, metrics, (val_ids, ranked))
    anchored = anchor_ranking(args.cache, candidates, scores, len(ids), y, valid)
    changed = int((np.sort(anchored[:,:10],axis=1) != np.sort(predicted[:,:10],axis=1)).any(1).sum())
    variant = {"method":"Linked reranking with known training references", "reference_queries":int((~valid).sum()),
               "changed_top10_sets":changed, "reference_check":load_records(args.cache,"partner_check.json"),
               "validation_note":"Test-only adjustment. The original split has no true reference overlap."}
    write_run("anchored", args, test_ids, ids, anchored, variant)
    print("Changed top-10 sets from known training links:",changed, flush=True)


if __name__ == "__main__":
    main()
