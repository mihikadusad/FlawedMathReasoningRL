# Details

## The four runs

All runs train Qwen3-4B with GRPO for 150 steps. A step has two prompts (a batch of 2 completions x 2 accumulation steps) with two
completions each, so a run sees 300 prompts and logs 600 rewards. The learning rate is 1e-5, with no KL penalty (beta 0),
temperature 0.7, top-p 0.9, at most 1,024 new tokens and 2,048 prompt tokens. LoRA has rank 128, alpha 32 and dropout 0.05 on the
q, k, v and o projections. Weights are fp16, and the seed is 42.

The ablation differs from the three flawed runs in more than its missing flawed steps:

| | `calculation`, `reasoning`, `mixed` | `ablation` |
|---|---|---|
| problems | the first 500 of the MATH-lighteval training split, shuffled | the whole training split, shuffled |
| system prompt, clean problem | "You are a helpful math tutor. ..." | "You are a math expert. ..." |
| Qwen3 thinking mode, clean problem | on | off |
| answer read from a completion | the last `\boxed{}` | the last `\boxed{}`, else "answer is ...", else the last number |

`python -m flawed train` keeps all of these differences, so that each run matches its script in `reproduce/original`.

**Flawed steps.** GPT-4o-mini at temperature 0.8, at most 400 tokens, one step per problem. The prompts for calculation and
reasoning errors ask for that kind of error. The mixed prompt asks for any one error and leaves the kind to the writer, so the
share of each kind is not fixed. All prompts are in `flawed/prompts.py`.

**Prefill.** In training, the flawed step is written inside the assistant's `<think>` block, after a system prompt that adds "If
you notice errors in your reasoning, correct them." The reward reads the step and the completion together.

## Perturbed-Math-100

`data/perturbed100.json` has 100 problems with these fields:

| field | |
|---|---|
| `problem`, `correct_answer`, `difficulty`, `problem_id` | the MATH problem |
| `flawed_first_step`, `flawed_reasoning` | the start of a solution with one error, and the whole flawed solution |
| `error_type` | `calculation_error` (49) or `reasoning_error` (51) |
| `error_location`, `correct_reasoning` | the changed text, and the correct solution |
| `prompt_with_flawed_start` | the problem followed by "Here's the start of a solution:" and the flawed step |

The evaluation sends `prompt_with_flawed_start` as the user's message. The flawed step is therefore part of the question, and not a
prefill of the assistant's answer as in training.

## Scoring

`evaluate` reports two accuracies for the same responses.

**`paper`** is the scorer of the run's own script. It reads a number out of the reference answer too: `\frac{9}{32}` becomes `32`.
A correct `\boxed{\frac{9}{32}}` is then marked wrong, and so are correct answers with roots, degrees, coordinates or several
values. Given the reference answer itself in a box, the scorer of the three flawed runs accepts 59 of the 100 problems, and the
scorer of the ablation accepts 60.

**`fixed`** compares the response's answer with the whole reference answer, in the same way for every run. It accepts all 100
reference answers.

The accuracies in the paper come from the paper's scorers, so they are not comparable with `fixed`. Compare runs within one column.

## Matching the paper

- `reproduce/original` has the four scripts as they were run. They read `perturbed100.json` from the working directory.
- On the prompts and answers of `data/perturbed100.json`, the prompts and scores of this package are identical to those of the
  scripts. Two things differ: numbers are compared with a small arithmetic parser instead of `eval()`, and a flawed step that
  cannot be generated stops the run instead of being replaced by a fixed sentence.
- The MATH-500 evaluation and the library versions of the paper were not kept in this repository.
- `data/rewards` has the reward logs of the paper's runs: `ablation.csv` was `all_rewards_0.csv`, and `reasoning.csv` was
  `all_rewards_2.csv`.
