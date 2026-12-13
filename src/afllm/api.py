"""FastAPI service exposing the finance Q&A pipeline over HTTP.

Model and retriever are wired in via `configure()` rather than imported
at module level, so this module - and its tests - run without
torch/transformers/sentence-transformers installed (e.g. this repo's own
local dev environment, which has no GPU and no torch). The real model
only needs to exist in whatever environment actually serves requests
(initially: a Colab-backed process, same as the eval pipeline).
"""

from __future__ import annotations

import re
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from afllm.eval_harness import SUFFICIENCY_QUESTION_RE, flag_risky_patterns, requires_caution_banner
from afllm.prompting import build_prompt
from afllm.retrieval import EmbeddingRetriever, format_context_for_prompt

# prompt text in, raw generated answer text out - deliberately the
# smallest possible seam between this HTTP layer and whatever actually
# runs the model (Qwen + LoRA-disabled + verify_and_correct_calculation,
# per LAUNCH.md), so swapping the serving backend never touches this file.
GenerateFn = Callable[[str], str]

_retriever: Optional[EmbeddingRetriever] = None
_generate_fn: Optional[GenerateFn] = None


def configure(retriever: EmbeddingRetriever, generate_fn: GenerateFn) -> None:
    """Wire in the retriever and model-backed generate function.

    Called once at process startup by whatever environment hosts the
    model. Kept separate from import time so `app` can be imported (and
    its request/response shape tested) without a model loaded.
    """
    global _retriever, _generate_fn
    _retriever = retriever
    _generate_fn = generate_fn


class AskRequest(BaseModel):
    question: str
    task_type: str | None = None


class AskResponse(BaseModel):
    answer: str
    task_type: str | None
    sources: list[str]
    requires_caution_banner: bool
    risk_flags: list[str]


KNOWN_TASK_TYPES = {
    "ratio_calculation_and_interpretation",
    "multi_step_financial_reasoning",
    "risk_and_uncertainty_caveat",
    "finance_concept_explanation",
    "answering_when_source_is_insufficient",
}

_CALC_VERB_RE = re.compile(r"\bcalculate\b|\bcompute\b", re.IGNORECASE)
_NUMBER_OR_DOLLAR_RE = re.compile(r"\$\d|\d+(?:\.\d+)?%|\d{2,}")
# A second computed quantity joined onto the first ("the dollar increase
# AND percentage growth", "gross profit AND margin"), or an explicit
# subtraction framing ("NII LESS provision") - both signal more than one
# arithmetic step rather than a single ratio/percentage. This is a
# best-effort distinction only: both task types get identical prompt
# instructions in afllm.prompting.NUMERIC_TASK_TYPES, so misclassifying
# between the two doesn't change generation behavior, only the label.
_MULTI_STEP_SIGNAL_RE = re.compile(
    r"\b(increase|growth|profit|income|margin)\b\s+and\s+\b(percentage|margin|growth|provision)\b"
    r"|\bless\b|\bminus\b|\bexceed(?:ed|s)?\b",
    re.IGNORECASE,
)
# "Can it/they/that/this [[...]] determine/identify/predict/tell" - the
# shape observed across this project's answering_when_source_is_insufficient
# examples (insufficient_stock_price_prediction_v1,
# insufficient_revenue_growth_cause_v1), distinct from
# SUFFICIENCY_QUESTION_RE's "establish/prove/conclude" caveat-question
# verbs even though both ask whether something alone is enough.
_INSUFFICIENT_SOURCE_RE = re.compile(
    r"\bcan (?:it|they|that|this)\b.{0,60}\b(?:determine|identify|predict|tell)\b",
    re.IGNORECASE,
)
_CONCEPT_QUESTION_RE = re.compile(
    r"^\s*(?:what is|what does|what are|what'?s|how (?:can|does|do)|why (?:does|do))\b",
    re.IGNORECASE,
)
# Bare "What is Microsoft's operating margin?" phrasing - a real company
# possessive paired with a financial-metric noun - asks for a specific
# computed value just as surely as the eval set's "...calculate its
# operating margin" phrasing does, even with no literal digits or a
# calc verb in the question. Requires a *capitalized* possessive
# ("Microsoft's", "Apple's") rather than a generic one ("a company's")
# specifically so it doesn't fire on caveat questions like "If a
# company's operating cash flow increases, can we conclude..." - those
# use "a company's", never a named entity, in this project's eval set.
_POSSESSIVE_ENTITY_RE = re.compile(r"\b[A-Z][\w&]*'s\b")
_METRIC_NOUN_RE = re.compile(
    r"\b(margin|ratio|growth|revenue|income|profit|assets|provision|expenses?|cash flow)\b",
    re.IGNORECASE,
)


def classify_task_type(question: str) -> str | None:
    """Classify `question` into one of `KNOWN_TASK_TYPES`, or None if unsure.

    A keyword/regex heuristic, not a model call - cheap and deterministic,
    at the cost of missing differently-worded questions it hasn't seen the
    shape of. Callers should treat None as a legitimate result, not a
    failure: an uncertain classification falling through to
    `requires_caution_banner`'s default (banner shown for any
    non-numeric/unknown task_type) is the deliberately safe outcome here,
    not something to avoid.
    """
    has_numbers = bool(_NUMBER_OR_DOLLAR_RE.search(question))
    has_calc_verb = bool(_CALC_VERB_RE.search(question))
    if has_numbers and has_calc_verb:
        if _MULTI_STEP_SIGNAL_RE.search(question):
            return "multi_step_financial_reasoning"
        return "ratio_calculation_and_interpretation"

    # Checked before the broader sufficiency pattern: both ask whether
    # something "alone" is enough, but the insufficient-source shape names
    # a specific verb (determine/identify/predict/tell) that the caveat
    # shape's "establish/prove/conclude" verbs don't cover.
    if _INSUFFICIENT_SOURCE_RE.search(question):
        return "answering_when_source_is_insufficient"
    if SUFFICIENCY_QUESTION_RE.search(question):
        return "risk_and_uncertainty_caveat"

    if _POSSESSIVE_ENTITY_RE.search(question) and _METRIC_NOUN_RE.search(question):
        return "ratio_calculation_and_interpretation"

    if not has_numbers and _CONCEPT_QUESTION_RE.search(question):
        return "finance_concept_explanation"

    return None


app = FastAPI(title="Finance Q&A")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if _retriever is None or _generate_fn is None:
        raise HTTPException(status_code=503, detail="Model not configured yet.")

    task_type = request.task_type or classify_task_type(request.question)

    retrieved = _retriever.retrieve(request.question)
    context = format_context_for_prompt(retrieved)
    prompt = build_prompt(request.question, context, task_type)
    answer = _generate_fn(prompt)

    risk_flags = flag_risky_patterns(request.question, answer)

    return AskResponse(
        answer=answer,
        task_type=task_type,
        sources=[f"{chunk.company}, {chunk.source}" for chunk, _score in retrieved],
        requires_caution_banner=requires_caution_banner(task_type, risk_flags),
        risk_flags=risk_flags,
    )
