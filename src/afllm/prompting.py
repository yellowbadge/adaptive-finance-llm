"""Task-type-conditional prompt construction for RAG generation.

A single universal instruction block does not work well against the
0.5B base model this project targets: stacking growth-formula,
margin-formula, and caveat-reasoning instructions into one prompt
measurably broke previously-reliable numeric answers (verified via
repeated eval runs - see eval history), because the model has limited
capacity to track multiple simultaneous instructions at once. Branching
by `task_type` keeps each prompt's instructions limited to what that
question type actually needs.
"""

from __future__ import annotations

# Public so other modules (e.g. eval_harness's caution-banner policy) can
# key off the same numeric/qualitative split without duplicating the list.
NUMERIC_TASK_TYPES = {"ratio_calculation_and_interpretation", "multi_step_financial_reasoning"}

_BASE_INSTRUCTION = (
    "Use the following filing excerpts to answer the question. "
    "If the excerpts don't contain enough information, say so explicitly rather than guessing."
)

_NUMERIC_INSTRUCTION = (
    " When computing percentage growth or change, use the formula "
    "(new value - old value) / old value x 100 - do not report (new value / old value) x 100 "
    "as the growth rate, since that is the new value's ratio to the old value, not its growth. "
    "When computing a margin (e.g. gross margin, operating margin, profit margin) as a percentage "
    "of revenue or net sales, divide by revenue or net sales, not by cost or expenses - e.g. "
    "gross margin % = (net sales - cost of sales) / net sales x 100, not net sales / cost of sales."
)

_CAVEAT_INSTRUCTION = (
    " When asked whether a single financial metric or data point, by itself, proves, establishes, "
    "or confirms a broader conclusion (such as overall financial health, profitability, or "
    "solvency improving), the correct answer is almost always no - a single metric alone is "
    "rarely sufficient to support such a conclusion. State clearly that it cannot be concluded "
    "from that metric alone, and name what additional information would be needed."
)

_CONCEPT_INSTRUCTION = (
    " This question asks about a general financial concept, not a calculation for a specific "
    "company. Answer the concept directly and do not perform any calculation using the specific "
    "numbers in the excerpts below unless the question explicitly asks you to compute something."
)


def build_prompt(question: str, context: str, task_type: str | None = None) -> str:
    """Build a RAG prompt whose instructions are limited to `task_type`'s needs."""
    if task_type in NUMERIC_TASK_TYPES:
        extra_instruction = _NUMERIC_INSTRUCTION
    elif task_type == "risk_and_uncertainty_caveat":
        extra_instruction = _CAVEAT_INSTRUCTION
    elif task_type == "finance_concept_explanation":
        extra_instruction = _CONCEPT_INSTRUCTION
    else:
        extra_instruction = ""

    return f"{_BASE_INSTRUCTION}{extra_instruction}\n\n{context}\n\nQuestion: {question}"
