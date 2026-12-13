"""Harness for scoring generated answers against reviewer-approved
finance instruction examples.

Not every question has a single number to grade automatically -
purely qualitative questions (e.g. "what does this difference tell us
and not tell us") have no clean numeric target, and forcing one would
just fabricate a pass/fail signal where none exists. This harness
distinguishes the two: a question whose reference answer contains an
extractable number gets an automatic numeric comparison against the
generated answer's verified calculation; everything else is reported
as needing manual review rather than silently skipped or guessed at.

Reuses `afllm.calculator` rather than re-implementing arithmetic
extraction - the reference-answer-vs-model comparison here is a
different axis (correctness against ground truth) from what
`calculator.verify_and_correct_calculation` checks (the model's
self-consistency with its own stated expression), but both rely on the
same underlying `extract_final_expression` / `safe_eval_arithmetic`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from afllm.calculator import extract_final_expression, safe_eval_arithmetic
from afllm.prompting import NUMERIC_TASK_TYPES

_PERCENT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
_DOLLAR_RE = re.compile(r"\$(-?\d[\d,]*(?:\.\d+)?)")

# Phrasing that marks a question as asking whether one data point alone
# is *sufficient* to support a broader conclusion - this project's eval
# history shows the model has a reflexive "yes" bias on exactly this
# question shape (see caveat_revenue_growth_profitability_v1), so an
# unqualified "yes" opening is the single highest-risk pattern to flag.
# Public so afllm.api's classify_task_type can key off the same pattern.
SUFFICIENCY_QUESTION_RE = re.compile(
    r"can we conclude|does (?:that|this) prove|establish that|by itself|alone (?:prove|establish|confirm)",
    re.IGNORECASE,
)
_UNQUALIFIED_YES_RE = re.compile(r"^\s*yes\b", re.IGNORECASE)


def load_eval_records(*paths: Path) -> list[dict]:
    """Load and concatenate one or more JSONL files of approved examples."""
    records = []
    for path in paths:
        records.extend(
            json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
        )
    return records


def extract_reference_value(reference_answer: str) -> float | None:
    """Best-effort numeric target from a reference answer's prose.

    Prefers the last percentage mentioned (this project's quantitative
    reference answers consistently conclude with one, e.g. "... ~
    46.78%."); falls back to the *last* dollar figure for the same
    reason, not the largest one - a reference answer conventionally
    states its inputs first and its computed result last, and for a
    subtraction question the result can be smaller than an input (e.g.
    "$95,443 million − $14,212 million = $81,231 million", where the
    largest figure is an input, not the answer).
    Returns None - rather than guessing - when neither pattern matches,
    which is expected for qualitative questions.
    """
    percent_matches = _PERCENT_RE.findall(reference_answer)
    if percent_matches:
        return float(percent_matches[-1])
    dollar_matches = _DOLLAR_RE.findall(reference_answer)
    if dollar_matches:
        return float(dollar_matches[-1].replace(",", ""))
    return None


def flag_risky_patterns(question: str, answer: str) -> list[str]:
    """Flag answer patterns known to correlate with real errors, not fabricate a verdict.

    This is a last-line tripwire for the qualitative/manual-review
    category, which has no numeric safety net at all. It deliberately
    biases toward over-flagging (false positives just mean "show a
    caution banner") since the known failure modes - a reflexive "yes"
    on a sufficiency-caveat question, and a hallucinated calculation on
    a purely conceptual question - were both observed to slip past
    prompt-level fixes during this project's eval runs.
    """
    warnings: list[str] = []

    if SUFFICIENCY_QUESTION_RE.search(question) and _UNQUALIFIED_YES_RE.match(answer):
        warnings.append(
            "Question asks whether one data point alone is sufficient to support a broader "
            "conclusion, and the answer opens with an unqualified 'Yes' - this question shape "
            "has a known false-positive pattern."
        )

    if "$" not in question and "$" in answer:
        warnings.append(
            "Answer introduces a dollar figure not present in the question - check it isn't "
            "hallucinated or an irrelevant calculation for what may be a conceptual question."
        )

    return warnings


def requires_caution_banner(task_type: str | None, risk_flags: list[str]) -> bool:
    """Decide whether an answer should show a "verify independently" banner.

    Launch-scope decision: the qualitative category has no numeric safety
    net at all and this project's eval set is only 18 examples - too thin
    to trust a single flagging heuristic to generalize to unseen
    questions. So every non-numeric answer gets the banner unconditionally,
    not just the ones `flag_risky_patterns` happens to catch; a numeric
    answer only gets it if a risk flag actually fired on it.
    """
    if task_type not in NUMERIC_TASK_TYPES:
        return True
    return bool(risk_flags)


@dataclass
class EvalResult:
    record_id: str
    question: str
    task_type: str | None
    generated_answer: str
    reference_answer: str
    reference_value: float | None
    verified_value: float | None
    within_tolerance: bool | None  # None when not automatically gradable
    retrieved_companies: list[str]
    expected_company: str | None
    risk_flags: list[str]


def score_record(
    record: dict,
    generated_answer: str,
    retrieved_companies: list[str],
    *,
    relative_tolerance: float = 0.01,
) -> EvalResult:
    """Score one generated answer against its reference record.

    The generated answer's own `extract_final_expression` /
    `safe_eval_arithmetic` result is compared to the reference's
    extracted numeric target - not to anything the model merely
    *stated* - since the whole premise of the verification pipeline is
    that the model's stated conclusion can diverge from its own
    arithmetic.
    """
    reference_value = extract_reference_value(record["answer"])

    verified_value = None
    expr = extract_final_expression(generated_answer)
    if expr is not None:
        try:
            verified_value = safe_eval_arithmetic(expr)
        except ValueError:
            verified_value = None

    within_tolerance = None
    if reference_value is not None and verified_value is not None:
        # verified_value may be a raw ratio (0.4678) or already a
        # percentage (17.43) depending on whether the model's own
        # expression included the "x 100" step - compare against both
        # scales and take whichever is closer, since the reference
        # value is always on the percentage/dollar scale.
        candidates = [verified_value, verified_value * 100]
        closest = min(candidates, key=lambda v: abs(v - reference_value))
        if reference_value != 0:
            within_tolerance = abs(closest - reference_value) / abs(reference_value) <= relative_tolerance
        else:
            within_tolerance = abs(closest - reference_value) <= relative_tolerance

    return EvalResult(
        record_id=record.get("id", "?"),
        question=record["question"],
        task_type=record.get("task_type"),
        generated_answer=generated_answer,
        reference_answer=record["answer"],
        reference_value=reference_value,
        verified_value=verified_value,
        within_tolerance=within_tolerance,
        retrieved_companies=retrieved_companies,
        expected_company=record.get("company"),
        risk_flags=flag_risky_patterns(record["question"], generated_answer),
    )


def summarize(results: list[EvalResult]) -> dict:
    """Aggregate scored results into pass/fail counts for a quick readout."""
    gradable = [r for r in results if r.within_tolerance is not None]
    passed = [r for r in gradable if r.within_tolerance]
    # "General" isn't an indexed company (only Apple/Microsoft/JPMorgan
    # are) - a conceptual question labeled "General" can never match a
    # retrieved company by construction, so counting it as a checked
    # case would make retrieval look worse than it is for a reason that
    # has nothing to do with retrieval quality.
    company_checked = [
        r for r in results if r.expected_company is not None and r.expected_company != "General"
    ]
    company_correct = [r for r in company_checked if r.expected_company in r.retrieved_companies]
    flagged = [r for r in results if r.risk_flags]
    return {
        "total": len(results),
        "automatically_gradable": len(gradable),
        "passed": len(passed),
        "needs_manual_review": len(results) - len(gradable),
        "retrieval_company_correct": len(company_correct),
        "retrieval_company_checked": len(company_checked),
        "risk_flagged": len(flagged),
    }
