"""Code of "Can Large Reasoning Models Improve Accuracy on Mathematical Tasks Using Flawed Thinking?". The module of each step:

    flawed_steps    GPT-4o-mini writes a first step with one error for each training problem
    train           GRPO on Qwen3-4B, for one of the four runs
    evaluate        accuracy on Perturbed-Math-100
    reward_curves   rolling mean of the training rewards
    shared          config (paths, models, runs), prompts (every prompt), answers (answer extraction and scoring), problems (MATH)

`python -m flawed <command>` runs one step (flawed/__main__.py).
"""
