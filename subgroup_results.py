"""Recompute the review-length and category-size analysis from the product refit."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
SPLIT = BASE / "outputs/confirmation/bm25/split.json"
DEST = BASE / "outputs/last_audit/confirmation"
EXPECTED = "61f314f0e0355abc65e4636ed32913d060a2078abeb781fe494bb182890028d3"


def validate_split(path):
    # Two original audit scripts check the Windows file hash. Retain all IDs,
    # their order, and every other byte when the manifest was written on Unix.
    raw = path.read_bytes()
    windows = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(windows).hexdigest() != EXPECTED:
        raise ValueError("Refit split differs from the recorded split")
    if raw != windows:
        path.write_bytes(windows)


def summarize(data_dir, split_path, results):
    from last_audit import datasets
    with (data_dir / "train_gold.json").open(encoding="utf-8") as f:
        train = json.load(f)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    selected = set(split["new"])
    indices = np.array([k for k, q in enumerate(train) if q["query_id"] in selected])
    if len(indices) != 2000 or selected.intersection(split["train_query_ids"]):
        raise ValueError("Refit evaluation group is invalid")
    sizes = Counter(q["category_path"] for q in train)
    groups = np.array([sizes[train[k]["category_path"]] for k in indices])
    lengths = np.array([sum(len(r["text"].split()) for r in q["reviews"]) for q in train])
    boundaries = np.quantile(lengths, (.25, .5, .75))
    quartile = np.digitize(lengths[indices], boundaries)
    with np.load(results / "strict_hits.npz") as hits:
        before, final = (hits[name].ravel() for name in ("support", "ensemble"))
        if hits["available"].any():
            raise ValueError("Unexpected matching references")
    b = next(datasets("confirmation", ["strict"]))
    if not np.array_equal(indices, b["rows"]):
        raise ValueError("Query order differs")
    covered = ((b["ids"] == b["gold"][:, None]) & np.isfinite(b["base"])).any(1)
    if (final & ~covered).any() or (before & ~covered).any():
        raise ValueError("A hit was counted for a missing target")
    records = []

    def record(group, value, mask):
        n = int(mask.sum())
        records.append(dict(group=group, value=value, queries=n, support_hits=int(before[mask].sum()),
                            final_hits=int(final[mask].sum()), ranking_misses=int((covered & ~final & mask).sum()),
                            retrieval_misses=int((~covered & mask).sum()), final_recall=float(final[mask].mean())))

    record("all", "all", np.ones(len(final), dtype=bool))
    strata = np.unique(groups)
    for value in strata:
        record("category_size", value, groups == value)
    for k in range(4):
        q = quartile == k
        record("length_quartile", k+1, q)
        adjusted = sum((groups == v).mean() * final[q & (groups == v)].mean() for v in strata)
        print(f"Group {k+1} adjusted recall: {adjusted:.5f}")
        for v in strata:
            record("length_quartile/category_size", f"{k+1}/{v}", q & (groups == v))
    print("Word count boundaries", boundaries.tolist())
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-split", action="store_true")
    args = p.parse_args()
    if args.prepare_split:
        validate_split(SPLIT)
    else:
        report = summarize(BASE / "data", SPLIT, DEST)
        with (DEST / "subgroups.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=report[0])
            writer.writeheader()
            writer.writerows(report)
        print("Wrote", DEST / "subgroups.csv")
