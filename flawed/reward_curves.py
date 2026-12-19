"""Rolling mean of the training rewards. Each run logs 600 rewards: 150 steps x 4 completions.
usage: python -m flawed reward-curves            the paper's logs (data/rewards)
       python -m flawed reward-curves --runs mixed ablation     logs of your own runs ($FM_ROOT/runs/<run>/rewards.csv)
-> $FM_ROOT/results/reward_curves.png"""
import argparse

import matplotlib
import numpy as np

from flawed.config import DATA, RUNS, results, run_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"ablation": "#5B93CC", "calculation": "#E07A9E", "reasoning": "#F0BD65", "mixed": "#A565B5"}


def load(path):
    return np.array([float(x) for x in open(path) if x.strip() and x.strip() != "reward"])


def rolling(r, window):
    """Mean of the last `window` rewards, over the available ones at the start."""
    c = np.concatenate([[0.0], np.cumsum(r)])
    i = np.arange(1, len(r) + 1)
    lo = np.maximum(i - window, 0)
    return (c[i] - c[lo]) / (i - lo)


def main():
    ap = argparse.ArgumentParser(description="Plot the rolling mean of the training rewards.")
    ap.add_argument("--runs", nargs="+", choices=RUNS, default=None, help="your own runs (default: the paper's logs)")
    ap.add_argument("--window", type=int, default=50)
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7, 3.3))
    for run in a.runs or RUNS:
        r = load(run_dir(run) / "rewards.csv" if a.runs else DATA / "rewards" / f"{run}.csv")
        ax.plot(np.arange(1, len(r) + 1), rolling(r, a.window), color=COLORS[run], lw=1.5, label=RUNS[run]["paper"])
        print(f"{RUNS[run]['paper']:<14}{len(r)} completions, {100 * (r > 0).mean():.1f}% correct")
    ax.axhline(0, color="#555", lw=0.8, ls="--")
    ax.set(xlabel="completions sampled during training (4 per step)", ylabel=f"reward (rolling mean, {a.window})", ylim=(-1.05, 1.05))
    ax.legend(frameon=False, ncol=4, loc="lower center", fontsize=8)
    path = results("reward_curves.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
