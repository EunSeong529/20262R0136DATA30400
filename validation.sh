#!/usr/bin/env bash
# Optional product refit for the final comparison and subgroup analysis.
set -euo pipefail
cd -- "$(dirname -- "$0")"
py="${PYTHON_BIN:-python}"
"$py" reproduce.py --check-only
"$py" holdout_audit.py prepare
"$py" confirmation_split.py prepare
"$py" subgroup_results.py --prepare-split
"$py" confirmation_split.py multi graphs search trees late neighbors neural proxy strict
"$py" support_audit.py confirmation
"$py" support_audit.py confirmation --report
"$py" contrast_trials.py confirmation
"$py" ensemble_audit.py confirmation
"$py" subgroup_results.py
