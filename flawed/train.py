"""Train one run: GRPO on Qwen3-4B with LoRA and a reward of +1 for a correct final answer and -1 otherwise.
Protocol of the paper: 150 steps of two prompts (batch of 2 completions x 2 accumulation) with two completions each, learning
rate 1e-5, no KL penalty, temperature 0.7, top-p 0.9, at most 1,024 new tokens, LoRA rank 128, alpha 32, dropout 0.05 on the
q, k, v and o projections, fp16 weights.
The flawed runs start each problem with its flawed step with probability 0.5. The ablation has its own problems, prompt and
answer extraction (DETAILS.md, "The four runs").
usage: python -m flawed train --run mixed [--wandb]
-> $FM_ROOT/runs/<run>/adapter, rewards.csv (one reward per completion)"""
import argparse
import json
import random

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
from trl import GRPOConfig, GRPOTrainer

from flawed.answers import reward_ablation, reward_flawed
from flawed.config import ALPHA, MODEL, RUNS, SEED, run_dir, steps_file
from flawed.problems import ablation_problems, flawed_problems
from flawed.prompts import ablation_prompt, clean_prompt, flawed_prompt

ap = argparse.ArgumentParser(description="Train one run with GRPO.")
ap.add_argument("--run", required=True, choices=RUNS)
ap.add_argument("--alpha", type=float, default=ALPHA, help="probability that a problem starts with its flawed step")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
a = ap.parse_args()

errors = RUNS[a.run]["errors"]
out = run_dir(a.run)
if (out / "adapter").exists():
    raise SystemExit(f"already trained: {out}")
out.mkdir(parents=True, exist_ok=True)
set_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# ------------------------------------------------------------------ prompts
if errors is None:
    rows = [{"prompt": ablation_prompt(tok, x["problem"]), "correct_answer": x["correct_answer"], "step": ""} for x in ablation_problems()]
else:
    path = steps_file(errors)
    if not path.exists():
        raise SystemExit(f"{path} is missing; run: python -m flawed flawed-steps --errors {errors}")
    steps = {d["problem"]: d["step"] for d in map(json.loads, open(path))}
    rows = []
    for x in flawed_problems():
        step = steps[x["problem"]] if random.random() < a.alpha else ""
        rows.append({"prompt": flawed_prompt(x["problem"], step) if step else clean_prompt(tok, x["problem"]),
                     "correct_answer": x["correct_answer"], "step": step})
print(f"{a.run}: {len(rows)} problems, {sum(bool(r['step']) for r in rows)} with a flawed first step", flush=True)

# ------------------------------------------------------------------ reward
(out / "rewards.csv").write_text("reward\n")


def final_answer_reward(completions, correct_answer, step, **_):
    if errors is None:
        r = [reward_ablation(c, g) for c, g in zip(completions, correct_answer)]
    else:                                                       # the prefilled step counts as part of the response
        r = [reward_flawed(s + c, g) for c, g, s in zip(completions, correct_answer, step)]
    with open(out / "rewards.csv", "a") as f:
        f.writelines(f"{x}\n" for x in r)
    return r


# ------------------------------------------------------------------ model and training
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", torch_dtype=torch.float16)
model = get_peft_model(model, LoraConfig(r=128, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
model.generation_config = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=1024,
                                           pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
model.print_trainable_parameters()
model.train()
trainer = GRPOTrainer(
    model=model, processing_class=tok, train_dataset=Dataset.from_list(rows), reward_funcs=final_answer_reward,
    args=GRPOConfig(output_dir=str(out / "checkpoints"), per_device_train_batch_size=2, gradient_accumulation_steps=2,
                    num_generations=2, learning_rate=a.lr, seed=SEED, logging_steps=1, save_steps=50, max_steps=a.steps, beta=0.0,
                    max_completion_length=1024, max_prompt_length=2048, temperature=0.7, top_p=0.9, log_completions=True,
                    report_to="wandb" if a.wandb else "none", run_name=a.run))
trainer.train()
trainer.save_model(str(out / "adapter"))
tok.save_pretrained(str(out / "adapter"))
print(f"-> {out}")
