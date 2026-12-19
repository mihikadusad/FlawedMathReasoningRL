#!/bin/bash
# One run, end to end: the flawed first steps, GRPO training and Perturbed-Math-100.
#
#   OPENAI_API_KEY=... RUN=mixed bash examples/one_run.sh
#
# RUN is ablation, calculation, reasoning or mixed (default mixed). The ablation needs no OpenAI key. Outputs go under FM_ROOT
# (default ./work). Needs one GPU.
set -eo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-mixed}

if [ "$RUN" != ablation ]; then
    : "${OPENAI_API_KEY:?set OPENAI_API_KEY, for the flawed steps}"
    python -m flawed flawed-steps --errors "$RUN"
fi
python -m flawed train --run "$RUN"
python -m flawed evaluate --runs base "$RUN"
