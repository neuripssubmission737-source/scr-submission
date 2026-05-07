#!/usr/bin/env bash
#
# Smoke test: verifies imports + Hydra config composition for every entry script
# without running any actual computation. Catches plumbing errors in seconds.
#
# Usage:
#   bash tests/smoke.sh
#
# Requires: the conda env from environment.yml, plus PROJECT_ROOT exported.
# Does NOT require data or checkpoints.

set -u
cd "$(dirname "$0")/.."

if [[ -z "${PROJECT_ROOT:-}" ]]; then
  export PROJECT_ROOT="$(pwd)"
  echo "PROJECT_ROOT not set, defaulting to: $PROJECT_ROOT"
fi

scripts=(
  scripts/evaluate_single_step_model_in_batch.py
  scripts/evaluate_multistep.py
  scripts/report_single_step_evaluation.py
  scripts/report_multi_step_evaluation.py
  scripts/search.py
  scripts/train_property_predictor.py
  scripts/train_property_predictor_with_generator.py
)

pass=0
fail=0
failures=()

for script in "${scripts[@]}"; do
  printf "%-60s " "$script"
  if python "$script" --cfg job > /dev/null 2>&1; then
    echo "OK"
    pass=$((pass + 1))
  else
    echo "FAIL"
    fail=$((fail + 1))
    failures+=("$script")
  fi
done

echo
echo "Passed: $pass / $((pass + fail))"
if [[ $fail -gt 0 ]]; then
  echo "Failed scripts:"
  for f in "${failures[@]}"; do
    echo "  - $f"
    echo "    Re-run with: python $f --cfg job"
  done
  exit 1
fi
