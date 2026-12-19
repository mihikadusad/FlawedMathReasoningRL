<div align="center">
<h1>Can Large Reasoning Models Improve Accuracy on Mathematical Tasks Using Flawed Thinking?</h1>

#### [Paper](https://arxiv.org/abs/2512.17079) | [Setup](#setup) | [Run](#run) | [Reproduce](#reproducing-the-paper) | [BibTeX](#citation)

Saraswathy Amjith, Mihika Dusad, Neha Muramalla, Shweta Shah

MIT

</div>

**TL;DR** A language model that makes an early mistake usually carries it to the end of the solution. We train Qwen3-4B with
RL on math problems, half of which start with a flawed first step, and reward only a correct final answer. The model then
solves more problems that start with a mistake than standard RL does (24% vs. 19%), with the same accuracy on clean problems
(41% vs. 41%).

<img src="assets/fig1.png" width="100%" alt="Overview: GPT-4o-mini writes a first step with one error, half of the training problems start from such a step, GRPO rewards only the final answer, and the five models are compared on clean problems and on problems with a flawed first step">

## Overview

One slip early in a chain of thought decides the answer, even when every later step follows from it correctly:

<p align="center"><img src="assets/error_propagation.png" width="90%" alt="Five steps of a solution to a system of equations. Expanding 2(y+1) as 2y+1 in step 2 is the only mistake, and the final answer is wrong"></p>

**Flawed steps.** For each training problem, GPT-4o-mini writes one step with exactly one error: a *calculation error* (a
flipped sign, a wrong coefficient) or a *reasoning error* (a missed case, an unjustified assumption).

**Training.** A problem starts with its flawed step with probability $\alpha = 0.5$. The step is already written in the model's
own reasoning, and the model continues from there. GRPO rewards the final answer only:

$$
R(q, \mathbf{x}) = \begin{cases} +1 & \text{if the final answer is correct} \\\\ -1 & \text{otherwise} \end{cases}
$$

**The four runs** differ in which flawed steps they see:

| run | in the paper | flawed steps |
|---|---|---|
| `ablation` | Ablation-RL | none |
| `calculation` | Calc-RL | calculation errors |
| `reasoning` | Reas-RL | reasoning errors |
| `mixed` | Mixed-CoT-RL | both kinds |

<p align="center"><img src="assets/training_sets.png" width="72%" alt="From 500 problems to four training sets, shown as stacks of clean, calculation-error and reasoning-error problems"></p>

**Evaluation.** *Perturbed-Math-100* ([data/perturbed100.json](data/perturbed100.json)) has 100 MATH-500 problems, each with
the start of a solution that contains one error (49 calculation errors and 51 reasoning errors).

<details>
<summary><b>Abstract</b></summary>

Chain-of-thought (CoT) prompting has become central to mathematical reasoning in large language models, yet models remain
brittle to early errors: a single arithmetic slip or unjustified inference typically propagates uncorrected to an incorrect
final answer. We investigate whether training on intentionally flawed reasoning traces can teach models to detect and recover
from such errors without degrading standard problem-solving ability. Using competition-level problems from MATH-lighteval, we
generate CoT prefixes containing exactly one controlled error, either a calculation error (sign flips, dropped terms) or a
reasoning error (misapplied rules, unjustified logical steps), and fine-tune Qwen3-4B with GRPO using a binary final-answer
reward. Our Mixed-CoT-RL model matches standard RL on clean problems (41% vs. 41%) while substantially outperforming it on
problems prefilled with flawed reasoning (24% vs. 19%). Notably, clean-only RL fine-tuning *degrades* robustness below the
untuned baseline (19% vs. 20%), indicating that conventional training increases susceptibility to misleading prefills. Among
error types, training on reasoning errors yields greater robustness gains than calculation errors alone, with mixed training
performing best. These findings demonstrate that exposure to flawed traces during training can improve error-recovery behavior
without sacrificing accuracy, suggesting a path toward more robust mathematical reasoning in LLMs.

</details>

<details>
<summary><b>Results</b></summary>

Accuracy on 100 problems each, with ±1 standard error:

| model | MATH-500 | Perturbed-Math-100 |
|---|---|---|
| Qwen3-4B | 31 ± 4.6% | 20 ± 4.0% |
| Ablation-RL | **41 ± 4.9%** | 19 ± 3.9% |
| Calc-RL | 37 ± 4.8% | 21 ± 4.1% |
| Reas-RL | 38 ± 4.9% | 23 ± 4.2% |
| Mixed-CoT-RL | **41 ± 4.9%** | **24 ± 4.3%** |

**Clean problems.** Mixed-CoT-RL matches RL on clean problems.

<p align="center"><img src="assets/math500.png" width="62%" alt="Accuracy of the five models on MATH-500"></p>

**Problems with a flawed first step.** The three runs with flawed steps score above the untuned model, and the ablation scores
below it.

<p align="center"><img src="assets/perturbed100.png" width="62%" alt="Accuracy of the five models on Perturbed-Math-100"></p>

**Training reward.** Each run logs 600 rewards, four per step ([data/rewards](data/rewards)).

<p align="center"><img src="assets/rewards.png" width="62%" alt="Rolling mean of the training reward for the four runs"></p>

</details>

## Setup

Requirements:

- Python 3.10 or newer on Linux, with one NVIDIA GPU
- An OpenAI API key, for the flawed steps (the `ablation` run does not need one)

```bash
git clone https://github.com/saraamjith/FlawedMathReasoningRL && cd FlawedMathReasoningRL
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                                # torch, transformers, trl, peft and the rest
export FM_ROOT=/path/to/workdir                 # flawed steps, runs and results (default: ./work)
export OPENAI_API_KEY=...
```

`Qwen/Qwen3-4B` and the MATH problems (`DigitalLearningGmbH/MATH-lighteval`) download from the Hugging Face Hub on first use.

## Run

The main entry point trains one run and evaluates it:

```bash
RUN=mixed bash examples/one_run.sh
```

It runs these steps:

```bash
python -m flawed flawed-steps --errors mixed
python -m flawed train --run mixed
python -m flawed evaluate --runs base mixed
```

Run the commands from the repository root. `python -m flawed --help` lists every command.

## How the pipeline works

**Flawed steps** (`flawed/flawed_steps.py`, `flawed/prompts.py`). GPT-4o-mini gets the problem and its correct answer, and
writes a single step with one error, without mentioning it. Any boxed answer is removed.

**Training** (`flawed/train.py`, `flawed/problems.py`). A flawed step goes inside the assistant's `<think>` block, and the
system prompt asks the model to correct errors it notices. GRPO runs for 150 steps with LoRA (rank 128, alpha 32), a learning
rate of 1e-5 and no KL penalty.

**Evaluation** (`flawed/evaluate.py`, `flawed/answers.py`). One answer per problem at temperature 0.3. Every response is saved,
and scored both by the paper's scorer and by a corrected one.

**Reward curves** (`flawed/reward_curves.py`). Plots the rolling mean of the paper's reward logs, or of your own runs.

[DETAILS.md](DETAILS.md) has the exact protocol of each step, and the differences between the runs.

## Options

The main flags. `python -m flawed <command> --help` lists all of them.

| command | option | default | |
|---|---|---|---|
| `flawed-steps` | `--errors` | required | `calculation`, `reasoning` or `mixed` |
| `train` | `--run` | required | `ablation`, `calculation`, `reasoning` or `mixed` |
| `train` | `--alpha` | `0.5` | Probability that a problem starts with its flawed step |
| `train` | `--steps`, `--lr` | `150`, `1e-5` | GRPO steps and learning rate |
| `train` | `--wandb` | off | Log to Weights & Biases |
| `evaluate` | `--runs` | required | Trained runs, and `base` for Qwen3-4B itself |
| `reward-curves` | `--runs` | the paper's logs | Your own runs to plot |

## Examples

```
examples/one_run.sh    the Run above: one run, from the flawed steps to Perturbed-Math-100
examples/evaluate.sh   Perturbed-Math-100 on runs you already trained
```

## Outputs

Every step writes under `$FM_ROOT`:

```
steps/<errors>.jsonl              the flawed first steps
runs/<run>/adapter                a trained LoRA adapter
runs/<run>/rewards.csv            its training rewards, one per completion
results/perturbed100/<run>.json   every response, with both scores
results/reward_curves.png         the rolling mean of the rewards
```

## Reproducing the paper

```bash
OPENAI_API_KEY=... FM_ROOT=/path/to/workdir bash reproduce/run.sh
```

This trains the four runs and evaluates them on Perturbed-Math-100. The flawed steps are sampled again, so expect the paper's
trends rather than its exact values.

```
reproduce/run.sh      the four stages in order: flawed steps, training, evaluation, reward curves
reproduce/original/   the four scripts that produced the paper's results, unchanged
```

| Paper | Commands |
|---|---|
| §3.1 Problem Setup | `flawed-steps` |
| §3.2 Models and Training | `train` |
| §4.1 RL Training Rewards | `reward-curves` |
| §4.3 Robustness to Perturbations | `evaluate` |

## Citation

```bibtex
@misc{amjith2025flawed,
  title         = {Can Large Reasoning Models Improve Accuracy on Mathematical Tasks Using Flawed Thinking?},
  author        = {Amjith, Saraswathy and Dusad, Mihika and Muramalla, Neha and Shah, Shweta},
  year          = {2025},
  eprint        = {2512.17079},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2512.17079}
}
```

## Acknowledgments

This work builds on the RECAP framework by Peng et al. (2025) and uses the MATH-lighteval benchmark by Hendrycks et al. (2021).
We thank the MIT 6.4610 course staff for their guidance.

## License

MIT License
