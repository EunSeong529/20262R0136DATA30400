"""Compare all generated submissions with public run records, without touching the predictions."""
import csv
from pathlib import Path

from reproduce import OUT, ROOT, STUDENT, sha256


def main():
    report = OUT / "analysis"
    with (report / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        measured = {r["method"]: r for r in csv.DictReader(f)}
    with (ROOT / "public_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        runs = list(csv.DictReader(f))
    if len(runs) != 16 or len(set(r["method"] for r in runs)) != 16:
        raise ValueError("Expected 16 recorded submissions")
    rows = []
    for run in runs:
        name = run["method"]
        digest = sha256(OUT / name / (STUDENT + "_final.csv"))
        same = digest == run["submission_sha256"]
        rows.append(dict(method=name, matches=same, actual_sha256=digest,
                         development=measured[name]["validation_recall_at_10"],
                         recorded_public_if_identical=run["kaggle_recall_at_10"] if same else ""))
        print(name, "MATCH" if same else "DIFFERS")
    path = report / "comparison_checks.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if not all(row["matches"] for row in rows):
        raise SystemExit("One or more submissions differ. See " + str(path))


if __name__ == "__main__":
    main()
