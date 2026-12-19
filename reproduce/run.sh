#!/bin/bash
# Reruns the paper's four training runs and their evaluation on Perturbed-Math-100, in four stages.
#
#   1  the flawed first steps, one file per kind of error
#   2  the four runs
#   3  Perturbed-Math-100, for Qwen3-4B and the four runs
#   4  the reward curves
#
#   OPENAI_API_KEY=... FM_ROOT=/path/to/workdir bash reproduce/run.sh
#
# The MATH-500 evaluation is not part of this repository (DETAILS.md, "Matching the paper").
set -eo pipefail
: "${OPENAI_API_KEY:?set OPENAI_API_KEY}" "${FM_ROOT:?set FM_ROOT}"
cd "$(dirname "$0")/.."

# 1. flawed first steps
for e in calculation reasoning mixed; do python -m flawed flawed-steps --errors $e; done

# 2. the four runs
for r in ablation calculation reasoning mixed; do python -m flawed train --run $r; done

# 3. Perturbed-Math-100
python -m flawed evaluate --runs base ablation calculation reasoning mixed

# 4. reward curves
python -m flawed reward-curves --runs ablation calculation reasoning mixed
