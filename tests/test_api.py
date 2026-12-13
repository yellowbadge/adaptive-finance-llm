import numpy as np
from fastapi.testclient import TestClient

from afllm import api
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
