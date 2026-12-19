"""MATH training problems, in the order each run sees them."""
import random

from datasets import load_dataset

from flawed.answers import boxed
from flawed.config import N_PROBLEMS

MATH = "DigitalLearningGmbH/MATH-lighteval"


def flawed_problems():
    """The first 500 problems of the training split, shuffled. Shared by the three flawed runs. Call after seeding."""
    items = []
    for x in load_dataset(MATH, split=f"train[:{N_PROBLEMS}]"):
        answer = x["solution"].strip()
        items.append({"problem": x["problem"].strip(), "correct_answer": boxed(answer) or answer})
    items = [x for x in items if x["problem"] and x["correct_answer"]]
    random.shuffle(items)
    return items


def ablation_problems():
    """The whole training split, shuffled. Call after seeding."""
    items = [{"problem": x["problem"].strip(), "correct_answer": boxed(x["solution"]) or ""} for x in load_dataset(MATH, split="train")]
    items = [x for x in items if x["problem"] and x["correct_answer"]]
    random.shuffle(items)
    return items
