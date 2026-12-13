"""FastAPI service exposing the finance Q&A pipeline over HTTP.

Model and retriever are wired in via `configure()` rather than imported
at module level, so this module - and its tests - run without
torch/transformers/sentence-transformers installed (e.g. this repo's own
local dev environment, which has no GPU and no torch). The real model
only needs to exist in whatever environment actually serves requests
(initially: a Colab-backed process, same as the eval pipeline).
"""

from __future__ import annotations

from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from afllm.eval_harness import flag_risky_patterns, requires_caution_banner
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


def classify_task_type(question: str) -> str | None:
    """Classify `question` into one of `KNOWN_TASK_TYPES`, or None if unsure.

    Callers should treat None as a legitimate result, not a failure - an
    uncertain classification falling through to `requires_caution_banner`'s
    default (banner shown for any non-numeric/unknown task_type) is the
    deliberately safe outcome here, not something to avoid.
    """
    # TODO(human): implement the classifier.
    raise NotImplementedError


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
