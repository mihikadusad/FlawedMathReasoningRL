"""Answer extraction and scoring.

The paper's scripts score answers in three ways, kept here unchanged in behavior:
    reward_flawed     training reward of the three flawed runs: the last \\boxed{} answer, or wrong
    reward_ablation   training reward of the ablation: the same, with fallbacks when nothing is boxed
    paper_score       Perturbed-Math-100, by the scorer of the run's own script
fixed_score is a corrected scorer for Perturbed-Math-100. See DETAILS.md, "Scoring".

Numbers are compared with a small arithmetic parser instead of eval(), because the text comes from a model.
"""
import ast
import operator
import re

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.UAdd: operator.pos, ast.USub: operator.neg}


def number(s):
    """Value of an arithmetic expression. Raises ValueError for anything else."""
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(l) > 1e6 or abs(r) > 64):
                raise ValueError("power out of range")
            return _OPS[type(n.op)](l, r)
        raise ValueError("not arithmetic")
    try:
        return float(ev(ast.parse(s, mode="eval").body))
    except (SyntaxError, ArithmeticError, TypeError, ValueError, RecursionError, MemoryError) as e:
        raise ValueError(str(e)) from None


def _close(a, b):
    try:
        return abs(number(a) - number(b)) < 1e-6
    except ValueError:
        return False


def boxed(text):
    """Content of the last \\boxed{...}, with nested braces, or None."""
    i = text.rfind("\\boxed{")
    start = i + 7
    if i == -1:
        i = text.rfind("boxed{")
        if i == -1:
            return None
        start = i + 6
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            if depth == 0:
                return text[start:k].strip()
            depth -= 1
    return None


# ------------------------------------------------------------------ training rewards
def _norm_flawed(a):
    a = a.strip().lower()
    for x in (" ", ",", "$", "\\", "text", "{", "}"):
        a = a.replace(x, "")
    return a.replace("dfrac", "frac")


def reward_flawed(response, gold):
    pred = boxed(response)
    if not pred or not gold:
        return -1.0
    p, g = _norm_flawed(pred), _norm_flawed(gold)
    return 1.0 if p == g or _close(p.replace("^", "**"), g.replace("^", "**")) else -1.0


def extract_ablation(text):
    """The boxed answer after </think>, else "answer is ...", else the last number, else the last line."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    b = boxed(text)
    if b:
        return b
    m = re.search(r"(?:final )?answer is:?\s*\$?([^\n\.$]+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    nums = re.findall(r"(-?\d+\/\d+|-?\d+\.\d+|-?\d+)", text)
    if nums:
        return nums[-1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text.strip()


def norm_ablation(a):
    if a is None:
        return ""
    a = re.sub(r"\s*(degrees|percent)$", "", str(a).strip(), flags=re.IGNORECASE)
    for x in (" ", "\\,", "\\!", "\\%", "%", "\\$", "$", "\n"):
        a = a.replace(x, "")
    for cmd in ("text", "mathrm", "mathbf"):
        a = re.sub(r"\\%s\{([^}]*)\}" % cmd, r"\1", a)
    for x, y in (("\\left", ""), ("\\right", ""), ("\\cdot", "*"), ("\\times", "*"), ("\\div", "/"), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac")):
        a = a.replace(x, y)
    return a.lower().strip()


def match_ablation(pred, gold):
    p, g = norm_ablation(pred), norm_ablation(gold)
    f = lambda s: s.replace("^", "**").replace("{", "(").replace("}", ")")
    return p == g or _close(f(p), f(g))


def reward_ablation(response, gold):
    return 1.0 if gold and match_ablation(extract_ablation(response), gold) else -1.0


# ------------------------------------------------------------------ Perturbed-Math-100
def _extract_flawed_eval(text):
    for pat in (r"\\boxed\{([^}]+)\}", r"boxed\{([^}]+)\}"):     # stops at the first }, so \frac{1}{2} becomes \frac{1
        m = re.search(pat, text)
        if m:
            return m.group(1).strip()
    m = re.search(r"(?:final )?answer is:?\s*([^\n\.]+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1] if nums else None


def _norm_flawed_eval(a):
    if a is None:
        return None
    a = str(a).strip().lower()
    for x in ("$", ",", " ", "\\"):
        a = a.replace(x, "")
    return a


def paper_score(run, response, gold):
    """The scorer of the run's own script. Both reduce the reference answer to a single number when they can."""
    if run == "ablation":
        return match_ablation(extract_ablation(response), extract_ablation(gold))
    return _norm_flawed_eval(_extract_flawed_eval(response)) == _norm_flawed_eval(_extract_flawed_eval(gold))


def fixed_score(response, gold):
    """Compares the response's answer with the whole reference answer, for every run alike."""
    def norm(a):
        a = norm_ablation(a).replace("^{\\circ}", "").replace("^\\circ", "")
        a = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", a)                          # 1,000 -> 1000
        return re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", a)                # \frac65 -> \frac{6}{5}
    p, g = norm(extract_ablation(response)), norm(gold)
    f = lambda s: re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s).replace("^", "**").replace("{", "(").replace("}", ")")
    return p == g or ("," not in p + g and _close(f(p), f(g)))
