"""Dev-only entrypoint: runs the API with a fake retriever and generate_fn.

Not for production use - this exists purely so the frontend can be
developed and smoke-tested without a GPU or the real Qwen model loaded.
The real server wires afllm.api.configure() to the actual retriever and
a model-backed generate_fn (see src/afllm/api.py's docstring).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import uvicorn

from afllm import api
from afllm.retrieval import Chunk, EmbeddingRetriever

CHUNKS = [
    Chunk(
        text="Revenue was $331,839 million and operating income was $155,237 million for FY2026.",
        company="Microsoft",
        source="msft_10k#table1",
        chunk_id="1",
    ),
    Chunk(
        text="Total assets grew from prior year, driven by investment securities.",
        company="JPMorgan",
        source="jpm_10k#table3",
        chunk_id="2",
    ),
]


def fake_embed(texts):
    return np.array([[hash((t, i)) % 11 for i in range(6)] for t in texts], dtype=np.float64)


def fake_generate(prompt: str) -> str:
    if "margin" in prompt.lower():
        return (
            "Operating margin = 155,237 / 331,839 * 100 ≈ 46.78%. "
            "[Verified calculation: (155237 / 331839) * 100 = 46.78]"
        )
    if "establish" in prompt.lower() or "conclude" in prompt.lower() or "prove" in prompt.lower():
        return "No, a single metric alone does not establish that - additional information would be needed."
    return "This is a placeholder answer from the dev fake model."


if __name__ == "__main__":
    retriever = EmbeddingRetriever(embed_fn=fake_embed)
    retriever.build_index(CHUNKS)
    api.configure(retriever, fake_generate)
    uvicorn.run(api.app, host="127.0.0.1", port=8000)
