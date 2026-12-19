"""Re-run the selected predictor from an isolated source copy and compare every rank."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate_outputs import DEFAULT_REPLAY, EXTRA_RUNS, SUBMISSIONS, read_leaderboard, sha256_file
from run_bm25 import BASE, write_json


def select_method(outputs, requested=None):
    """Use an explicit method, then recorded public scores, then the published baseline."""
    if requested:
        return requested, "explicit --method"
    score_file = outputs / "analysis" / "kaggle_scores.csv"
    scores = read_leaderboard(score_file) if score_file.is_file() else {}
    if not scores:
        return DEFAULT_REPLAY, "default submission (no public scores recorded)"
    best = max(scores, key=lambda key: (scores[key], key == DEFAULT_REPLAY))
    return best, f"highest recorded public Recall@10 ({scores[best]:.5f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=BASE / "outputs/verified")
    parser.add_argument("--ranker-dir", type=Path, default=BASE / "outputs/ranker")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--base-model-dir", type=Path)
    parser.add_argument("--cache", type=Path, default=BASE / "outputs/rerank_cache")
    parser.add_argument("--method", choices=SUBMISSIONS,
                        help="Replay a specific run. Defaults to the best recorded public score, "
                             f"or {DEFAULT_REPLAY} when no scores are recorded.")
    parser.add_argument("--student-id", default="studentID")
    args = parser.parse_args()
    outputs = args.outputs.resolve()
    selected, reason = select_method(outputs, args.method)
    print(f"Replay target: {selected} ({reason})", flush=True)
    # The linked predictor also writes the test-only anchored variant in the same run.
    method = "linked" if selected in ("anchored", *EXTRA_RUNS) else selected
    if selected in ("support", "ensemble"):
        method = selected
    prediction = f"{args.student_id}_final.csv"
    files = ("validation_top100.csv", "test_top100.csv", prediction)
    with tempfile.TemporaryDirectory(prefix="data304-replay-") as sandbox:
        scratch = Path(sandbox)
        for name in ("run_bm25.py", "run_dense.py", "fuse_ranks.py", "run_reranker.py", "lexical_candidates.py",
                     "rerank_features.py", "multiview.py", "run_multiview.py", "run_listwise.py",
                     "run_linked.py", "review_links.py", "link_features.py", "evaluate_outputs.py",
                     "run_calibrated.py", "run_competitive.py", "run_consistency.py", "review_consistency.py",
                     "run_adaptive.py", "pair_evidence.py", "run_support.py", "catalog_support.py",
                     "run_ensemble.py", "contrast.py"):
            shutil.copyfile(BASE / name, scratch / name)
        target = scratch / "runs" / method
        common = ["--data-dir", str(args.data_dir.resolve()), "--student-id", args.student_id]
        if method in ("support", "ensemble"):
            # Refit the selected stage after verifying its predecessor's top 100.
            files = files[1:]
            feature_copy = scratch / "cache"
            feature_copy.mkdir()
            for name in ("train_gold.npy", "test_queries.npy", "catalog.npy", "title_store.npy",
                         "train_gold.multi_ids.npy", "adaptive_scores.npz"):
                shutil.copyfile(args.cache / name, feature_copy / name)
            if method == "support":
                prior = "adaptive"
                shutil.copytree(args.cache / "fragments", feature_copy / "fragments")
            else:
                prior = "support"
                shutil.copyfile(args.cache / "support_evidence.npy", feature_copy / "support_evidence.npy")
            for folder, names in (("bm25", ["split.json"]), (prior, [*files, "metrics.json"])):
                replica = scratch / "runs" / folder
                replica.mkdir(parents=True)
                for name in names:
                    shutil.copyfile(outputs / folder / name, replica / name)
            command = [f"run_{method}.py", *common, "--outputs", str(target.parent), "--cache", str(feature_copy)]
        elif method in ("rerank", "multiview", "listwise", "linked"):
            replica = scratch / "runs" / "bm25"
            replica.mkdir(parents=True)
            shutil.copyfile(outputs / "bm25/split.json", replica / "split.json")
            feature_copy = scratch / "cache"
            feature_copy.mkdir()
            suffixes = ("candidates", "features") if method == "rerank" else ("multi_ids", "multi_features")
            if method in ("listwise", "linked"):
                suffixes += ("late", "neighbors", "details")
                for name in ("multi_validation_pool.npy", "multi_test_pool.npy"):
                    shutil.copyfile(args.cache / name, feature_copy / name)
            if method == "linked":
                suffixes += ("paths", "partner_ids", "partner_logits")
                shutil.copyfile(args.cache / "partner_check.json", feature_copy / "partner_check.json")
                if selected == "adaptive":
                    for group in ("train_gold", "test_queries"):
                        shutil.copyfile(args.cache / (group + ".npy"), feature_copy / (group + ".npy"))
            for group in ("train_gold", "test_queries"):
                for suffix in suffixes:
                    name = f"{group}.{suffix}.npy"
                    shutil.copyfile(args.cache / name, feature_copy / name)
            script = "run_reranker.py" if method == "rerank" else f"run_{method}.py"
            command = [script, *common, "--outputs", str(target.parent), "--cache", str(feature_copy)]
        elif method == "fusion":
            for original in ("bm25", "dense"):
                replica = scratch / "runs" / original
                replica.mkdir(parents=True)
                names = list(files[:2])
                if original == "bm25":
                    names.append("split.json")
                for name in names:
                    shutil.copyfile(outputs / original / name, replica / name)
            command = ["fuse_ranks.py", *common, "--outputs", str(target.parent)]
        elif method == "bm25":
            command = ["run_bm25.py", *common, "--output-dir", str(target)]
        else:
            command = ["run_dense.py", *common, "--output-dir", str(target),
                       "--split-file", str(outputs / "bm25/split.json")]
            model_dir = args.ranker_dir.resolve() / "checkpoint" if method == "tuned" else args.base_model_dir
            if model_dir:
                command.extend(["--model-dir", str(model_dir.resolve())])
        subprocess.run([sys.executable, "-u", *command], cwd=scratch, check=True)
        hashes = {}
        for name in files:
            expected = sha256_file(outputs / method / name)
            if sha256_file(target / name) != expected:
                raise ValueError(f"{method} replay differs in {name}")
            hashes[name] = expected
        if method == "linked":
            variants = ["anchored"]
            if selected in EXTRA_RUNS:
                subprocess.run([sys.executable, "-u", "run_calibrated.py", *common,
                                "--outputs", str(target.parent), "--cache", str(feature_copy),
                                "--include-control"], cwd=scratch, check=True)
                variants.extend(m for m in ("calibrated", "all_refs") if m == selected or (outputs / m).is_dir())
                stages = {"competitive": ["competitive"], "consistency": ["competitive", "consistency"],
                          "adaptive": ["competitive", "consistency", "adaptive"]}
                for stage in stages.get(selected, []):
                    subprocess.run([sys.executable, "-u", f"run_{stage}.py", *common,
                                    "--outputs", str(target.parent), "--cache", str(feature_copy)],
                                   cwd=scratch, check=True)
                    variants.append(stage)
            for variant in variants:
                for name in files[1:]:
                    expected = sha256_file(outputs / variant / name)
                    if sha256_file(target.parent / variant / name) != expected:
                        raise ValueError(f"Replay differs in {variant}/{name}")
                    hashes[variant + "/" + name] = expected
    receipt = f"{method}_replay.json" if method in ("rerank", "multiview", "listwise", "linked") else "replay.json"
    if selected in EXTRA_RUNS:
        receipt = f"{selected}_replay.json"
    (outputs / "analysis").mkdir(exist_ok=True)
    write_json(outputs / "analysis" / receipt, {
        "method": method, "selected": selected, "selection_reason": reason,
        "check": "isolated source copy, repeated prediction, byte-identical rankings and submission",
        "interpreter": sys.version.split()[0], "uses_trained_checkpoint": method == "tuned",
        "refit_from_cached_features": method in ("rerank", "multiview", "listwise", "linked", "support", "ensemble"), "sha256": hashes,
    })
    scope = ", ".join(["linked", *variants]) if method == "linked" else method
    print(f"Verified {scope}: all {len(hashes)} files are byte-identical.", flush=True)


if __name__ == "__main__":
    main()
