"""Paths, models and runs shared by every script.

All outputs go under $FM_ROOT (default ./work):
    $FM_ROOT/steps/<errors>.jsonl   flawed first steps, one per training problem
    $FM_ROOT/runs/<run>/            the trained adapter and its reward log
    $FM_ROOT/results/               evaluations and plots
"""
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
ROOT = pathlib.Path(os.environ.get("FM_ROOT", REPO / "work"))
DATA = REPO / "data"

MODEL = os.environ.get("FM_MODEL", "Qwen/Qwen3-4B")
WRITER = "gpt-4o-mini"                  # writes the flawed first steps
SEED = 42
N_PROBLEMS = 500                        # training problems of the three flawed runs
ALPHA = 0.5                             # probability that a problem starts with its flawed step

# The four runs. errors: the kind of flawed step, None for clean problems only.
RUNS = {
    "ablation": {"errors": None, "paper": "Ablation-RL"},
    "calculation": {"errors": "calculation", "paper": "Calc-RL"},
    "reasoning": {"errors": "reasoning", "paper": "Reas-RL"},
    "mixed": {"errors": "mixed", "paper": "Mixed-CoT-RL"},
}


def run_dir(run):
    return ROOT / "runs" / run


def steps_file(errors):
    return ROOT / "steps" / f"{errors}.jsonl"


def results(*parts):
    p = ROOT.joinpath("results", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
