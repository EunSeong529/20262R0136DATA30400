"""Learn a score correction jointly over each shortlist, keeping the original candidates."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from run_bm25 import BASE, SEED, load_records, output_staging, write_json
from run_dense import setup
from lexical_candidates import save_array
from multiview import split_info
from run_multiview import adjust
from run_reranker import write_predictions

WIDTH = 64
EPOCHS = 6
SEEDS = (SEED, SEED + 1, SEED + 2)
CORRECTION = .8


def inputs(cache, name, n, extra, width=WIDTH, fit_rows=None):
    # Start from scores produced without each training row's own tree label.
    folder = "validation" if name == "train_gold" else "test"
    logit = np.load(cache / ("multi_" + folder + "_pool.npy"))
    ids = np.load(cache / (name + ".multi_ids.npy"))
    adjusted = adjust(logit, ids, n)
    if fit_rows is not None:
        adjusted[fit_rows] = adjust(logit[fit_rows], ids[fit_rows], n)
    order = np.lexsort((ids, -adjusted), axis=1)
    candidates = np.take_along_axis(ids, order, axis=1)
    top = order[:, :width]
    prior = np.take_along_axis(adjusted, top, axis=1).astype("f")
    source = np.take_along_axis(logit, top, axis=1)
    arrays = [np.load(cache / (name + "." + feature + ".npy"), mmap_mode="r")
              for feature in ["multi_features", *extra]]
    blocks = []
    for i in range(0, len(ids), 512):
        sl = slice(i, i+512)
        cols = [torch.from_numpy(a[sl][np.arange(len(top[sl]))[:, None], top[sl]]).cuda() for a in arrays]
        cols.append(torch.from_numpy(np.stack([prior[sl], source[sl], prior[sl] - source[sl]], 2)).cuda())
        blocks.append(torch.cat(cols, dim=2))
    return candidates, torch.from_numpy(prior).cuda(), torch.cat(blocks)


def normalize(x, stats):
    # Asinh limits outliers such as the age gap and rare term frequencies.
    mu, std = stats
    x.sub_(mu).div_(std).asinh_()
    if not torch.isfinite(x).all():
        raise ValueError("Invalid input feature")
    return x, stats


class Scorer(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2*features, 96), nn.SiLU(), nn.Dropout(.15),
                                 nn.Linear(96, 48), nn.SiLU(), nn.Dropout(.15), nn.Linear(48, 1))

    def forward(self, x, prior):
        # Use both absolute evidence and deviations within a single query.
        delta = x - x.mean(1, keepdim=True)
        return prior + self.net(torch.cat((x, delta), 2)).squeeze(2)


@torch.inference_mode()
def predict(model, x, prior):
    model.eval()
    return torch.cat([model(a, b) for a, b in zip(x.split(256), prior.split(256))]).cpu().numpy()


def train_one(seed, x, prior, used, labels, dev, diagnostics, average_from=None):
    torch.manual_seed(seed)
    model = Scorer(x.shape[2]).cuda()
    averaged = torch.optim.swa_utils.AveragedModel(model) if average_from else None
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for epoch in range(EPOCHS):
        model.train()
        for batch in used[torch.randperm(len(used), device="cuda")].split(128):
            loss = F.cross_entropy(model(x[batch], prior[batch]), labels[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
        if averaged is not None and epoch+1 >= average_from:
            averaged.update_parameters(model)
        if diagnostics:
            sc = predict(model, x[dev], prior[dev])
            hits = ((-sc).argsort(1)[:, :10] == labels[dev].cpu().numpy()[:, None]).any(1).sum()
            print(f"seed {seed} epoch {epoch+1}: {hits} validation hits", flush=True)
    return model.eval() if averaged is None else averaged.module.eval()


def rerank(candidates, scores):
    order = np.lexsort((candidates[:, :WIDTH], -scores), axis=1)
    return np.hstack([np.take_along_axis(candidates[:, :WIDTH], order, 1), candidates[:, WIDTH:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--student-id", default="studentID")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--features", choices=("base", "late", "neighbors", "both", "extended"), default="extended")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.student_id != "studentID" and not args.student_id.isdecimal():
        parser.error("Expected a numeric student ID")
    if (args.features != "extended" or args.probe) and not args.validation_only:
        parser.error("Use --validation-only for ablations")
    setup()
    ids, y, valid, val_ids = split_info(args.data_dir, args.outputs)
    extra = [f for f in ("late", "neighbors") if args.features in (f, "both", "extended")]
    if args.features == "extended":
        extra.append("details")
    print("Listwise training with", extra, flush=True)
    candidates, prior, x = inputs(args.cache, "train_gold", len(ids), extra)
    train_rows = torch.as_tensor(np.flatnonzero(~valid), dtype=torch.long, device="cuda")
    std, mu = torch.std_mean(x[train_rows].flatten(0, 1), dim=0, unbiased=False)
    x, stats = normalize(x, (mu, std.clamp(min=1.e-5)))
    match = candidates[:, :WIDTH] == y[:, None]
    labels = torch.as_tensor(np.where(match.any(1), match.argmax(1), -1), dtype=torch.long, device="cuda")
    used = train_rows[labels[train_rows] >= 0]
    dev = torch.as_tensor(np.flatnonzero(valid), dtype=torch.long, device="cuda")
    models = [train_one(seed, x, prior, used, labels, dev, args.probe) for seed in (SEEDS[:1] if args.probe else SEEDS)]
    z = np.mean([predict(model, x[dev], prior[dev]) for model in models], axis=0)
    unblended = rerank(candidates[valid], z)
    no_blend_hits = int((unblended[:, :10] == y[valid, None]).any(1).sum())
    print("Unblended hits", no_blend_hits, "/", len(val_ids), "training lists", len(used), flush=True)
    save_array(args.cache / ("listwise_val_" + args.features + ("_probe" if args.probe else "") + ".npy"), z)
    base = prior[dev].cpu().numpy()
    ranked = rerank(candidates[valid], base + CORRECTION * (z - base))
    hits = int((ranked[:, :10] == y[valid, None]).any(1).sum())
    print("Blended hits", hits, "/", len(val_ids), flush=True)
    if args.validation_only:
        return
    del x, prior
    torch.cuda.empty_cache()
    test_ids = [r["query_id"] for r in load_records(args.data_dir, "test_queries.json")]
    test_candidates, test_prior, test_x = inputs(args.cache, "test_queries", len(ids), extra)
    test_x, _ = normalize(test_x, stats)
    test_scores = np.mean([predict(model, test_x, test_prior) for model in models], axis=0)
    save_array(args.cache / "listwise_test.npy", test_scores)
    before = test_prior.cpu().numpy()
    predicted = rerank(test_candidates, before + CORRECTION * (test_scores - before))
    metrics = {"method": "Listwise reranking", "seeds": SEEDS, "epochs": EPOCHS,
               "training_queries": int((~valid).sum()), "training_lists": int(len(used)),
               "validation_queries": int(valid.sum()), "hits_at_10": hits, "recall_at_10": hits / len(val_ids),
               "shortlist_size": WIDTH, "shortlist_recall": float(match[valid].any(1).mean()),
               "unblended_hits": no_blend_hits, "correction_weight": CORRECTION}
    output = args.outputs / "listwise"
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
    print("Saved listwise predictions", flush=True)


if __name__ == "__main__":
    main()
