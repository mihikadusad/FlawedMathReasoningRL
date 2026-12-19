"""Write a first step with one error for each of the 500 training problems, with GPT-4o-mini at temperature 0.8.
--errors calculation and --errors reasoning ask for one kind of error. --errors mixed asks for any one error, and the writer
chooses the kind. A step that cannot be generated is an error here; the paper's scripts fell back to a fixed neutral sentence.
usage: OPENAI_API_KEY=... python -m flawed flawed-steps --errors mixed
-> $FM_ROOT/steps/<errors>.jsonl (problem, correct_answer, step); an interrupted file is resumed"""
import argparse
import json
import random
import re

from openai import OpenAI
from tqdm import tqdm

from flawed.config import SEED, WRITER, steps_file
from flawed.problems import flawed_problems
from flawed.prompts import writer_prompt

ap = argparse.ArgumentParser(description="Write a flawed first step for each training problem.")
ap.add_argument("--errors", required=True, choices=("calculation", "reasoning", "mixed"))
ap.add_argument("--limit", type=int, default=None, help="only the first problems, for a test")
a = ap.parse_args()

out = steps_file(a.errors)
out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(line)["problem"] for line in open(out)} if out.exists() else set()
random.seed(SEED)
client = OpenAI()
with open(out, "a") as f:
    for x in tqdm(flawed_problems()[:a.limit]):
        if x["problem"] in done:
            continue
        r = client.chat.completions.create(model=WRITER, temperature=0.8, max_tokens=400,
                                           messages=[{"role": "user", "content": writer_prompt(a.errors, x["problem"], x["correct_answer"])}])
        step = re.sub(r"\\boxed\{[^}]*\}", "", r.choices[0].message.content.strip())
        f.write(json.dumps({**x, "step": step}) + "\n")
        f.flush()
print(f"-> {out}")
