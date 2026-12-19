#!/bin/bash
# Perturbed-Math-100 on runs you already trained, against Qwen3-4B itself.
#
#   RUNS="ablation mixed" bash examples/evaluate.sh
#
# Adapters are read from $FM_ROOT/runs/<run>/adapter. Needs one GPU.
set -eo pipefail
: "${RUNS:?set RUNS, the trained runs}"
cd "$(dirname "$0")/.."
python -m flawed evaluate --runs base $RUNS
