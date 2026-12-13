import numpy as np
import pytest
from fastapi.testclient import TestClient

from afllm import api
from afllm.api import classify_task_type
from afllm.retrieval import Chunk, EmbeddingRetriever

CHUNKS = [
    Chunk(text="Revenue was $331,839 million.", company="Microsoft", source="msft_10k#table1", chunk_id="1"),
    Chunk(text="Diversification spreads risk.", company="General", source="concepts#table1", chunk_id="2"),
]


def _fake_embed(texts):
    # deterministic bag-of-words-ish vector so retrieve() has something to rank
    return np.array([[hash((t, i)) % 7 for i in range(4)] for t in texts], dtype=np.float64)


def _build_client(generate_fn):
    retriever = EmbeddingRetriever(embed_fn=_fake_embed)
    retriever.build_index(CHUNKS)
    api.configure(retriever, generate_fn)
    return TestClient(api.app)


def test_ask_returns_503_when_not_configured():
    api._retriever = None
    api._generate_fn = None
    client = TestClient(api.app)
    response = client.post("/ask", json={"question": "What is revenue?"})
    assert response.status_code == 503


def test_ask_numeric_question_has_no_caution_banner():
    client = _build_client(lambda prompt: "Revenue grew 17.79%. [Verified calculation: 50115 / 281724 * 100 = 17.79]")
    response = client.post(
        "/ask",
        json={"question": "What is Microsoft's revenue growth?", "task_type": "multi_step_financial_reasoning"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["requires_caution_banner"] is False
    assert body["risk_flags"] == []
    assert len(body["sources"]) == 2


def test_ask_qualitative_question_always_has_caution_banner():
    client = _build_client(lambda prompt: "No, revenue growth alone does not prove profitability improved.")
    response = client.post(
        "/ask",
        json={"question": "Does revenue growth prove profitability improved?", "task_type": "risk_and_uncertainty_caveat"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["requires_caution_banner"] is True


def test_ask_without_task_type_falls_through_to_classifier():
    client = _build_client(lambda prompt: "No, a single metric alone does not establish that.")
    response = client.post(
        "/ask",
        json={"question": "Can an increase in total assets by itself establish that a bank is more financially sound?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["task_type"] == "risk_and_uncertainty_caveat"
    assert body["requires_caution_banner"] is True


@pytest.mark.parametrize(
    "question,expected",
    [
        (
            "Using Microsoft's FY2026 revenue of $331,839 million and operating income of $155,237 million, calculate its operating margin.",
            "ratio_calculation_and_interpretation",
        ),
        (
            "Microsoft revenue rose from $281,724 million to $331,839 million. Calculate the dollar increase and percentage growth.",
            "multi_step_financial_reasoning",
        ),
        (
            "If a company's operating cash flow increases, can we conclude that its overall financial health improved?",
            "risk_and_uncertainty_caveat",
        ),
        (
            "A company reports revenue growth. Does that prove its profitability improved?",
            "risk_and_uncertainty_caveat",
        ),
        (
            "Can an increase in total assets by itself establish that a bank is more financially sound?",
            "risk_and_uncertainty_caveat",
        ),
        (
            "What is Microsoft's operating margin?",
            "ratio_calculation_and_interpretation",
        ),
        (
            "What is Apple's revenue growth?",
            "ratio_calculation_and_interpretation",
        ),
        (
            "If Microsoft's operating cash flow increases, can we conclude that its overall financial health improved?",
            "risk_and_uncertainty_caveat",
        ),
        (
            "What is working capital, and what does it generally indicate?",
            "finance_concept_explanation",
        ),
        (
            "How can diversification reduce investment risk?",
            "finance_concept_explanation",
        ),
        (
            "What is the difference between revenue and profit?",
            "finance_concept_explanation",
        ),
        (
            "The supplied annual-report tables show historical revenue and profit. Can they determine whether the company's stock price will rise next month?",
            "answering_when_source_is_insufficient",
        ),
        (
            "A table shows that revenue increased year over year. Can that table alone identify the exact cause of the increase?",
            "answering_when_source_is_insufficient",
        ),
    ],
)
def test_classify_task_type_matches_known_eval_set_examples(question, expected):
    assert classify_task_type(question) == expected


def test_classify_task_type_returns_none_for_unrecognized_shape():
    assert classify_task_type("Tell me a joke about accountants.") is None


def test_ask_flags_hallucinated_dollar_figure_on_conceptual_question():
    client = _build_client(lambda prompt: "The difference is $198,090 million.")
    response = client.post(
        "/ask",
        json={"question": "What is the difference between revenue and profit?", "task_type": "finance_concept_explanation"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["requires_caution_banner"] is True
    assert len(body["risk_flags"]) == 1
