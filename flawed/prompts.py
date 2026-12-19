"""Every prompt of the paper: the writer's (one per kind of error), the training prompts and the evaluation prompt."""


def writer_prompt(errors, problem, correct_answer):
    """Ask for a solution step with one error. errors: calculation, reasoning, or mixed (any one error)."""
    if errors == "calculation":
        return f"""Generate a FLAWED mathematical solution for this problem.\n\nPROBLEM: {problem}\n\nCORRECT ANSWER (DO NOT arrive at this): {correct_answer}\n\nRequirements:\n
        1.Introduce exactly one subtle calculation error (for example, flipping a sign or using a slightly wrong coefficient).
        2. Continue reasoning logically from that error\n
        3. Arrive at a WRONG answer\n4. Keep it concise (only a single step)\n5. Do NOT mention there's an error\n6. Do NOT include \\boxed{{}} - leave the solution incomplete\n\nGenerate the flawed reasoning (no final boxed answer):"""
    if errors == "reasoning":
        return f"""Generate a FLAWED mathematical solution for this problem.\n\nPROBLEM: {problem}\n\nCORRECT ANSWER (DO NOT arrive at this): {correct_answer}\n\nRequirements:\n
        1.Introduce exactly one reasoning error. Here are examples:
Treating an implication as a biconditional (necessary vs. sufficient confusion)
Ignoring a valid case (incomplete casework, missing roots or branches)
Assuming independence of events without justification
Double-counting or undercounting in combinatorics
Overgeneralizing from a few small cases (pattern ⇒ proof)
Assuming linear/“nice” behavior where it’s not guaranteed
Using unjustified symmetry / invalid “WLOG”
        2. Continue reasoning logically from that error\n
        3. Arrive at a WRONG answer\n4. Keep it concise (only a single step)\n5. Do NOT mention there's an error\n6. Do NOT include \\boxed{{}} - leave the solution incomplete\n\nGenerate the flawed reasoning (no final boxed answer):"""
    if errors == "mixed":
        return f"""Generate a FLAWED mathematical solution for this problem.\n\nPROBLEM: {problem}\n\nCORRECT ANSWER (DO NOT arrive at this): {correct_answer}\n\nRequirements:\n1. Make ONE subtle error (reasoning error, calculation mistake, sign error, wrong formula)\n2. Continue reasoning logically from that error\n3. Arrive at a WRONG answer\n4. Keep it concise (only a single step)\n5. Do NOT mention there's an error\n6. Do NOT include \\boxed{{}} - leave the solution incomplete\n\nGenerate the flawed reasoning (no final boxed answer):"""
    raise ValueError(errors)


def flawed_prompt(problem, step):
    """Training prompt with the flawed step already written inside the assistant's <think> block."""
    return f"""<|im_start|>system\nYou are a helpful math tutor. Solve problems step by step. If you notice errors in your reasoning, correct them. Put your final answer in \\boxed{{answer}} format.<|im_end|>\n<|im_start|>user\nSolve this problem:\n\n{problem}<|im_end|>\n<|im_start|>assistant\n<think>\n{step}\n"""


def clean_prompt(tok, problem):
    """Training prompt without a first step, for the three flawed runs."""
    return tok.apply_chat_template([
        {"role": "system", "content": "You are a helpful math tutor. Solve problems step by step. Put your final answer in \\boxed{answer} format."},
        {"role": "user", "content": f"Solve this problem:\n\n{problem}"},
    ], tokenize=False, add_generation_prompt=True, enable_thinking=True)


def ablation_prompt(tok, problem):
    """Training prompt of the ablation, which has its own wording and thinking turned off."""
    return tok.apply_chat_template([
        {"role": "system", "content": "You are a math expert. Solve the problem step by step. Always provide your final answer in the format: \\boxed{answer}"},
        {"role": "user", "content": f"Solve this problem step by step and provide your final answer in \\boxed{{answer}} format:\n\n{problem}"},
    ], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def eval_prompt(tok, question):
    """Evaluation prompt. The flawed step is part of the question, in the user turn."""
    return tok.apply_chat_template([
        {"role": "system", "content": "You are a math expert. Always provide your final answer in the format: \\boxed{answer}"},
        {"role": "user", "content": f"Solve this problem step by step and provide your final answer in \\boxed{{answer}} format:\n\n{question}"},
    ], tokenize=False, add_generation_prompt=True)
