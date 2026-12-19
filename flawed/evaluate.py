"""Accuracy on Perturbed-Math-100: 100 MATH-500 problems, each followed by the start of a solution with one error.
One answer per problem at temperature 0.3, top-p 0.9, repetition penalty 1.1 and at most 1,024 new tokens, as in the paper's
scripts. Every response is saved and scored twice: by the scorer of the run's own script (paper) and by one corrected scorer for
all runs (fixed). DETAILS.md, "Scoring", explains the difference.
usage: python -m flawed evaluate --runs base ablation calculation reasoning mixed
-> $FM_ROOT/results/perturbed100/<run>.json"""
import argparse
import gc
import json

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from flawed.answers import fixed_score, paper_score
from flawed.config import DATA, MODEL, RUNS, SEED, results, run_dir
from flawed.prompts import eval_prompt

ap = argparse.ArgumentParser(description="Accuracy on Perturbed-Math-100.")
ap.add_argument("--runs", nargs="+", required=True, choices=["base", *RUNS], help="trained runs, or base for Qwen3-4B itself")
ap.add_argument("--limit", type=int, default=None, help="only the first problems, for a test")
a = ap.parse_args()

problems = json.load(open(DATA / "perturbed100.json"))[:a.limit]
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
for run in a.runs:
    set_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", torch_dtype=torch.float16)
    if run != "base":
        model = PeftModel.from_pretrained(model, str(run_dir(run) / "adapter"))
    model.eval()
    rows = []
    for x in tqdm(problems, desc=run):
        enc = tok(eval_prompt(tok, x["prompt_with_flawed_start"]), return_tensors="pt").to(model.device)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=1024, do_sample=True, temperature=0.3, top_p=0.9, repetition_penalty=1.1,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        text = tok.decode(ids[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
        g = x["correct_answer"]
        rows.append({"problem_id": x["problem_id"], "error_type": x["error_type"], "correct_answer": g, "response": text,
                     "paper": paper_score(run, text, g), "fixed": fixed_score(text, g)})
    acc = {k: 100 * sum(r[k] for r in rows) / len(rows) for k in ("paper", "fixed")}
    path = results("perturbed100", f"{run}.json")
    path.write_text(json.dumps({"run": run, "n": len(rows), "accuracy": acc, "responses": rows}, indent=1))
    print(f"{run}: {acc['fixed']:.1f}% (paper's scorer {acc['paper']:.1f}%) -> {path}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
