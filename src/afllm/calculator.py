"""Arithmetic verification for generated financial answers.

Small LLMs (the base Qwen2.5-0.5B-Instruct used in this project's
generation pipeline) reliably choose the right formula when prompted,
but still mis-transcribe their own numbers mid-calculation (observed:
correctly computing $50,115 on one line, then restating it as $49,115
three lines later when plugging it into the next formula). Prompting
cannot fix this class of error - it's not a methodology mistake, it's
token-level noise in arithmetic the model is doing "by eye". The fix is
to not trust the model's arithmetic at all: have it state the
expression it intends to evaluate, then actually evaluate that
expression in Python and treat that result as authoritative.

`safe_eval_arithmetic` deliberately does not use Python's `eval()` on
unrestricted text - a generated answer is not a trusted input, and
`eval()` on arbitrary model output is a code-execution risk. It instead
walks a restricted AST that only permits numeric literals and the four
basic arithmetic operators.
"""

from __future__ import annotations

import ast
import operator
import re

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_arithmetic(expr: str) -> float:
    """Evaluate a plain arithmetic expression (+, -, *, /, parens, numbers).

    Raises `ValueError` for anything outside that grammar - no names,
    calls, attribute access, or other Python syntax is permitted, so
    this is safe to run on untrusted (model-generated) text.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not a valid arithmetic expression: {expr!r}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"disallowed expression element: {ast.dump(node)}")

    return _eval(tree)


_LATEX_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_TEXT_COMMAND_RE = re.compile(r"\\text\{[^{}]*\}")
_LATEX_LEFT_RIGHT_RE = re.compile(r"\\(?:left|right)")
_LATEX_TIMES_RE = re.compile(r"\\times")
_STANDALONE_X_RE = re.compile(r"(?<=[\d)])\s*[x\u00d7]\s*(?=[\d(])")
# Unit words the model writes between a number and the next operator
# (e.g. "$95,443 million - $14,212 million") - left in place, they
# split what is really one expression into fragments at each
# occurrence, isolating an operator with only one adjacent operand
# (e.g. "- 14212" parses as valid *unary* minus, silently giving a
# wrong value instead of failing loudly).
_UNIT_WORD_RE = re.compile(r"\b(?:million|billion|thousand)\b", re.IGNORECASE)
_CANDIDATE_RE = re.compile(r"[0-9+\-*/(). ]{3,}")


def extract_final_expression(answer_text: str) -> str | None:
    """Find the arithmetic expression the model intended as its final
    calculation step, suitable for `safe_eval_arithmetic`.

    Returns None if no expression can be confidently identified (the
    caller should then leave the answer unverified rather than guess).

    Implemented via regex-scanning the model's existing freeform output
    (option 1 from the original TODO) rather than requiring a new
    structured prompt format (option 2): this model has already shown
    it doesn't reliably follow new output-format instructions (it
    adopted the growth formula correctly but still slipped on a number
    mid-calculation), so a brand-new "FINAL_CALC:" convention isn't
    obviously more reliable, and this way works against the prompt
    already in use.
    """
    text = answer_text

    # Normalize LaTeX \frac{A}{B} into "(A)/(B)" before stripping currency
    # formatting, since A/B themselves may still contain "$" or ",".
    text = _LATEX_FRAC_RE.sub(lambda m: f"({m.group(1)})/({m.group(2)})", text)
    text = _TEXT_COMMAND_RE.sub("", text)
    # \left( / \right) must be dropped as whole tokens (not just their
    # backslash) - otherwise the leftover "left"/"right" letters break
    # the candidate regex mid-expression, leaving an unbalanced paren
    # that fails to parse even though the underlying arithmetic is fine.
    text = _LATEX_LEFT_RIGHT_RE.sub("", text)
    text = _LATEX_TIMES_RE.sub("*", text)
    text = _UNIT_WORD_RE.sub("", text)
    text = text.replace("$", "").replace(",", "").replace("%", "").replace("\\", "")
    text = text.replace("[", "(").replace("]", ")")
    # "x" or "×" between digits/parens is a multiplication sign here
    # (e.g. "... x 100"), not the letter x - narrowly scoped so ordinary
    # words elsewhere in the prose are left alone.
    text = _STANDALONE_X_RE.sub("*", text)

    candidates = [c.strip() for c in _CANDIDATE_RE.findall(text)]
    valid = []
    for candidate in candidates:
        # A bare number (no operator) isn't an "expression" worth
        # re-verifying - it's just a value the model already stated.
        if not any(op in candidate for op in "+-*/"):
            continue
        try:
            safe_eval_arithmetic(candidate)
        except ValueError:
            continue
        valid.append(candidate)

    # The model's final calculation is the last one it wrote, not the
    # first - earlier candidates are typically intermediate steps (e.g.
    # the dollar-increase subtraction before the percentage division).
    return valid[-1] if valid else None


def verify_and_correct_calculation(answer_text: str) -> str:
    """Append a Python-verified recomputation of the model's final
    calculation, if one can be confidently extracted.

    Appends rather than rewrites the model's prose: splicing a
    corrected number into freeform text the model generated is its own
    source of bugs (wrong sentence, wrong units, mid-word edits), and a
    verified-correct number next to the model's own claim is enough for
    a reader (or a later automated check) to catch a mismatch.
    """
    expr = extract_final_expression(answer_text)
    if expr is None:
        return answer_text
    try:
        verified_value = safe_eval_arithmetic(expr)
    except ValueError:
        return answer_text
    return answer_text + f"\n\n[Verified calculation: {expr} = {verified_value:.4g}]"
