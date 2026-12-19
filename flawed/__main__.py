"""`python -m flawed <command> [options]` runs one step of the pipeline. Each command is one module of this package, run as a
program, and `python -m flawed <command> --help` lists its options."""
import os
import sys

COMMANDS = {
    "flawed-steps": ("flawed_steps", "write a flawed first step for each training problem"),
    "train": ("train", "train one run with GRPO"),
    "evaluate": ("evaluate", "accuracy on Perturbed-Math-100"),
    "reward-curves": ("reward_curves", "plot the training rewards"),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("usage: python -m flawed <command> [options]\n\ncommands:")
        for c, (_, d) in COMMANDS.items():
            print(f"  {c:<16}{d}")
        return 0
    c = sys.argv[1]
    if c not in COMMANDS:
        print(f"unknown command '{c}'; python -m flawed --help lists them", file=sys.stderr)
        return 2
    os.execv(sys.executable, [sys.executable, "-m", f"flawed.{COMMANDS[c][0]}", *sys.argv[2:]])


if __name__ == "__main__":
    sys.exit(main())
