"""Run the submitted ensemble from the course release and check the resulting CSV."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "verified"
STUDENT = "2021320313"
INPUTS = {
    "catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
    "test_queries.json": "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8",
}
ARCHIVE = "a0be0faad4ec2d5a40a58974ef8d439606faf49b5ca09e597fbc2f538c85b318"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare():
    archive = ROOT / "project_release.zip"
    if not archive.exists():
        archive = DATA / archive.name
    missing = [k for k in INPUTS if not (DATA / k).is_file()]
    if missing:
        if not archive.is_file():
            raise SystemExit("Provide project_release.zip in the repository root or the three JSON files in data/.")
        if sha256(archive) != ARCHIVE:
            raise SystemExit("Unexpected course archive. Check the release, or place original JSON files in data/.")
        DATA.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                with z.open("project_release/" + name) as src, (DATA / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    for name, expected in INPUTS.items():
        if sha256(DATA / name) != expected:
            raise SystemExit("Input checksum mismatch for " + name)
    print("Course inputs verified.", flush=True)


def check():
    with (ROOT / "public_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        reference = {row["method"]: row for row in csv.DictReader(stream)}
    with (DATA / "test_queries.json").open(encoding="utf-8") as stream:
        queries = [row["query_id"] for row in json.load(stream)]
    with (DATA / "catalog.json").open(encoding="utf-8") as stream:
        catalog = {row["item_id"] for row in json.load(stream)}
    if len(catalog) != 50000 or len(queries) != 19858 or len(set(queries)) != len(queries):
        raise ValueError("Unexpected catalog or query count")
    header = ["query_id"] + ["item_id_" + str(i) for i in range(1, 11)]
    receipts = {}
    for key in ("support", "ensemble"):
        path = OUT / key / (STUDENT + "_final.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != header:
                raise ValueError("Bad header in " + key)
            for n, query in enumerate(queries, 1):
                row = next(reader, [])
                if len(row) != 11 or row[0] != query or len(set(row[1:])) != 10 or not set(row[1:]) <= catalog:
                    raise ValueError(f"Invalid {key} prediction at row {n}")
            if next(reader, None) is not None:
                raise ValueError("Extra rows in " + key)
        expected = reference[key]["submission_sha256"]
        actual = sha256(path)
        receipts[key] = dict(rows=len(queries), sha256=actual, expected=expected, matches=actual == expected)
        print(key, "SHA256", actual, "MATCH" if actual == expected else "DIFFERS", flush=True)
    dest = OUT / "analysis" / "reproduction.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    if not all(rec["matches"] for rec in receipts.values()):
        raise SystemExit("Valid CSV format but predictions differ from the reference. Check software, hardware and cache.")
    print("Verified", OUT / "ensemble" / (STUDENT + "_final.csv"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true", help="Prepare and verify the official release")
    mode.add_argument("--check-only", action="store_true", help="Validate existing predictions without fitting")
    args = parser.parse_args()
    prepare()
    if args.inputs_only:
        return
    if args.check_only:
        check()
        return
    model = os.environ.get("BASE_MODEL_DIR")
    model_args = ["--model-dir", str(Path(model).resolve())] if model else []
    sid = ["--student-id", STUDENT]
    stages = [
        ("run_bm25", ["--output-dir", "outputs/verified/bm25", *sid]),
        ("encode_for_reranking", [*model_args, "--titles"]),
        ("lexical_candidates", []),
        ("multiview", []),
        ("run_multiview", sid),
        ("late_interaction", model_args),
        ("neighbor_features", []),
        ("review_links", []),
        ("link_features", []),
        ("run_linked", sid),
        ("run_calibrated", [*sid, "--include-control"]),
        ("run_competitive", sid),
        ("run_consistency", sid),
        ("run_adaptive", sid),
        ("run_support", sid),
        ("run_ensemble", sid),
    ]
    start = time.monotonic()
    for n, (stage, options) in enumerate(stages, 1):
        print(f"[{n}/{len(stages)}] {stage}  elapsed {time.monotonic()-start:.0f}s", flush=True)
        subprocess.run([sys.executable, "-u", stage + ".py", *options], cwd=ROOT, check=True)
    check()
    print(f"Total elapsed {time.monotonic()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
