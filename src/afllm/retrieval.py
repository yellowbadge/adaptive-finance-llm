"""Retrieval-augmented generation over SEC filing text.

This module is intentionally independent of any specific model (Qwen, the
from-scratch TransformerLM, etc.) - it only knows how to chunk plain text,
embed chunks, and retrieve the top-k most relevant ones for a query.

Callers (e.g. a Colab notebook driving Qwen generation) are expected to
import this module directly rather than go through `afllm.data`, since
retrieval has no relationship to the training-corpus loaders there.

Table chunking matches the actual `*_tables.json` schema under
`processed/sec_table_aware_v1/` (confirmed against a real file, not
assumed): a JSON list of entries, each `{"table_index": int,
"row_count": int, "text": str}`, where `text` is already a single
flattened string for that whole table. There is no caption/header field
and no nested rows, so the retrievable granularity is fixed at one chunk
per table entry - not a choice made here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of filing text."""

    text: str
    company: str
    source: str
    chunk_id: str


EmbedFn = Callable[[Sequence[str]], np.ndarray]


def chunk_narrative_text(
    text: str,
    *,
    company: str,
    source: str,
    chunk_size: int = 220,
    overlap: int = 40,
) -> list[Chunk]:
    """Split narrative filing text into overlapping, word-based chunks.

    `chunk_size` and `overlap` are measured in whitespace-split words
    (not tokens) - this keeps chunking independent of any particular
    tokenizer, since the embedding model and the generation model may
    tokenize differently. Overlap preserves context that would otherwise
    be severed at a chunk boundary (e.g. a sentence split mid-figure).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got {overlap}")

    words = text.split()
    if not words:
        return []

    stride = chunk_size - overlap
    chunks: list[Chunk] = []
    for start in range(0, len(words), stride):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(
            Chunk(
                text=" ".join(window),
                company=company,
                source=source,
                chunk_id=f"{source}:{start}",
            )
        )
        if start + chunk_size >= len(words):
            break
    return chunks


def load_table_chunks(tables_json_path: Path, *, company: str) -> list[Chunk]:
    """Load a `*_tables.json` file into one `Chunk` per table entry.

    Skips entries with an empty/whitespace-only `text` (a handful of
    extracted tables are artifacts of the PDF/HTML parse, not real
    content) so they don't dilute the retrieval index with noise.
    """
    tables = json.loads(Path(tables_json_path).read_text())
    chunks = []
    for entry in tables:
        text = entry["text"].strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                text=text,
                company=company,
                source=f"{Path(tables_json_path).name}#table{entry['table_index']}",
                chunk_id=f"{tables_json_path}:{entry['table_index']}",
            )
        )
    return chunks


def load_filing_chunks(
    *,
    company: str,
    narrative_path: Path | None = None,
    tables_path: Path | None = None,
    chunk_size: int = 220,
    overlap: int = 40,
) -> list[Chunk]:
    """Load both narrative and table chunks for one company's filing.

    Either path may be omitted (e.g. to index only tables), but at least
    one must be given.
    """
    if narrative_path is None and tables_path is None:
        raise ValueError("at least one of narrative_path or tables_path is required")

    chunks: list[Chunk] = []
    if narrative_path is not None:
        narrative_text = Path(narrative_path).read_text()
        chunks.extend(
            chunk_narrative_text(
                narrative_text,
                company=company,
                source=Path(narrative_path).name,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    if tables_path is not None:
        chunks.extend(load_table_chunks(tables_path, company=company))
    return chunks


class EmbeddingRetriever:
    """Embeds chunks and retrieves the top-k most similar to a query.

    `embed_fn` is injectable so tests can run without downloading a real
    embedding model: pass any `list[str] -> np.ndarray` function. When
    omitted, it lazily loads a `sentence-transformers` model on first use
    (lazy so importing this module never requires the model download).
    """

    def __init__(
        self,
        embed_fn: EmbedFn | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self._embed_fn = embed_fn
        self._model_name = model_name
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None

    def _get_embed_fn(self) -> EmbedFn:
        if self._embed_fn is not None:
            return self._embed_fn
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self._model_name)
        self._embed_fn = lambda texts: np.asarray(model.encode(list(texts)))
        return self._embed_fn

    def build_index(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build an index from zero chunks")
        embed_fn = self._get_embed_fn()
        self._chunks = list(chunks)
        # A flattened table chunk's text (e.g. "Revenue | 331,839") often
        # doesn't name the company at all, so three filings' same-shaped
        # tables are otherwise indistinguishable to the embedding model.
        # Prefixing the company name here (embedding-only - Chunk.text
        # itself stays unprefixed for display) fixes that without
        # changing what gets shown in the formatted prompt context.
        embeddings = np.asarray(
            embed_fn([f"{c.company}: {c.text}" for c in self._chunks]), dtype=np.float64
        )
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._embeddings = embeddings / norms

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if self._embeddings is None:
            raise RuntimeError("build_index() must be called before retrieve()")
        embed_fn = self._get_embed_fn()
        query_vec = np.asarray(embed_fn([query]), dtype=np.float64)[0]
        query_norm = np.linalg.norm(query_vec)
        if query_norm > 0:
            query_vec = query_vec / query_norm

        scores = self._embeddings @ query_vec
        top_k = min(k, len(self._chunks))
        top_indices = np.argsort(-scores)[:top_k]
        return [(self._chunks[i], float(scores[i])) for i in top_indices]


def format_context_for_prompt(retrieved: Sequence[tuple[Chunk, float]]) -> str:
    """Render retrieved chunks into a citeable context block for a prompt.

    Each chunk is labeled with its company and source so a generated
    answer's claims can be traced back to a specific filing - dropping
    this labeling would make it impossible to tell whether an answer is
    grounded in the retrieved text or fabricated.
    """
    if not retrieved:
        return ""
    sections = []
    for chunk, _score in retrieved:
        sections.append(f"[Source: {chunk.company}, {chunk.source}]\n{chunk.text}")
    return "\n\n".join(sections)
