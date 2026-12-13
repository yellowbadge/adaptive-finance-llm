import json

import numpy as np
import pytest

from afllm.retrieval import (
    Chunk,
    EmbeddingRetriever,
    chunk_narrative_text,
    format_context_for_prompt,
    load_filing_chunks,
    load_table_chunks,
)


def test_chunk_narrative_text_covers_all_words_with_overlap():
    text = " ".join(f"word{i}" for i in range(10))
    chunks = chunk_narrative_text(text, company="Acme", source="acme_10k.txt", chunk_size=4, overlap=1)

    # stride = chunk_size - overlap = 3, so windows start at 0, 3, 6; the
    # start=6 window already reaches the last word, so chunking stops there.
    assert [c.text for c in chunks] == [
        "word0 word1 word2 word3",
        "word3 word4 word5 word6",
        "word6 word7 word8 word9",
    ]
    assert all(c.company == "Acme" and c.source == "acme_10k.txt" for c in chunks)
    # chunk_ids must be unique so retrieved chunks can be traced back
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_narrative_text_empty_input_returns_no_chunks():
    assert chunk_narrative_text("   ", company="Acme", source="acme_10k.txt") == []


def test_chunk_narrative_text_rejects_overlap_not_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_narrative_text("a b c", company="Acme", source="x.txt", chunk_size=4, overlap=4)


def _keyword_embed_fn(vocab):
    """Deterministic fake embedder: one-hot-ish keyword presence counts.

    Lets tests assert retrieval ranks chunks by keyword overlap with the
    query, without downloading a real sentence-transformers model.
    """

    def embed(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([lowered.count(word) for word in vocab])
        return np.asarray(vectors, dtype=np.float64)

    return embed


def test_embedding_retriever_ranks_chunks_by_similarity_to_query():
    vocab = ["revenue", "cash flow", "unrelated"]
    chunks = [
        Chunk(text="Revenue grew due to strong product sales.", company="Acme", source="a.txt", chunk_id="a:0"),
        Chunk(text="Operating cash flow increased this year.", company="Acme", source="b.txt", chunk_id="b:0"),
        Chunk(text="This paragraph is about something unrelated entirely.", company="Acme", source="c.txt", chunk_id="c:0"),
    ]
    retriever = EmbeddingRetriever(embed_fn=_keyword_embed_fn(vocab))
    retriever.build_index(chunks)

    results = retriever.retrieve("What was revenue?", k=2)

    assert len(results) == 2
    top_chunk, top_score = results[0]
    assert top_chunk.chunk_id == "a:0"
    assert top_score > results[1][1]


def test_embedding_retriever_disambiguates_same_text_by_company():
    # Two filings can produce near-identical table text (e.g. the same
    # line item in the same shape); the company name is the only signal
    # that distinguishes them, so build_index must fold it into what
    # gets embedded, not just carry it as inert metadata.
    vocab = ["acme", "globex", "revenue"]
    chunks = [
        Chunk(text="Revenue was $100 million.", company="Acme", source="a.txt", chunk_id="a:0"),
        Chunk(text="Revenue was $100 million.", company="Globex", source="g.txt", chunk_id="g:0"),
    ]
    retriever = EmbeddingRetriever(embed_fn=_keyword_embed_fn(vocab))
    retriever.build_index(chunks)

    top_chunk, _score = retriever.retrieve("What was Acme's revenue?", k=1)[0]

    assert top_chunk.company == "Acme"


def test_embedding_retriever_retrieve_before_build_index_raises():
    retriever = EmbeddingRetriever(embed_fn=_keyword_embed_fn(["x"]))
    with pytest.raises(RuntimeError):
        retriever.retrieve("query")


def test_embedding_retriever_build_index_rejects_empty_chunks():
    retriever = EmbeddingRetriever(embed_fn=_keyword_embed_fn(["x"]))
    with pytest.raises(ValueError):
        retriever.build_index([])


def test_format_context_for_prompt_labels_each_chunk_with_source():
    chunks = [
        (Chunk(text="Revenue was $100.", company="Acme", source="acme_10k.txt", chunk_id="a:0"), 0.9),
        (Chunk(text="Net income was $20.", company="Acme", source="acme_10k.txt", chunk_id="a:1"), 0.5),
    ]
    rendered = format_context_for_prompt(chunks)

    assert "[Source: Acme, acme_10k.txt]" in rendered
    assert "Revenue was $100." in rendered
    assert "Net income was $20." in rendered


def test_format_context_for_prompt_empty_list_returns_empty_string():
    assert format_context_for_prompt([]) == ""


def _write_tables_json(tmp_path, entries, name="sec_0000789019_tables.json"):
    path = tmp_path / name
    path.write_text(json.dumps(entries))
    return path


def test_load_table_chunks_matches_real_schema_one_chunk_per_table(tmp_path):
    path = _write_tables_json(
        tmp_path,
        [
            {"table_index": 0, "row_count": 1, "text": "☒ | ANNUAL REPORT PURSUANT TO SECTION 13"},
            {"table_index": 7, "row_count": 3, "text": "Revenue | 331,839 | Operating income | 155,237"},
        ],
    )
    chunks = load_table_chunks(path, company="Microsoft")

    assert len(chunks) == 2
    assert chunks[1].text == "Revenue | 331,839 | Operating income | 155,237"
    assert chunks[1].company == "Microsoft"
    assert "table7" in chunks[1].source


def test_load_table_chunks_skips_empty_text_entries(tmp_path):
    path = _write_tables_json(
        tmp_path,
        [
            {"table_index": 0, "row_count": 0, "text": "   "},
            {"table_index": 1, "row_count": 2, "text": "Net income | 72,361"},
        ],
    )
    chunks = load_table_chunks(path, company="Microsoft")

    assert len(chunks) == 1
    assert chunks[0].text == "Net income | 72,361"


def test_load_filing_chunks_combines_narrative_and_table_sources(tmp_path):
    narrative_path = tmp_path / "msft_narrative.txt"
    narrative_path.write_text("Microsoft reported strong growth across all segments this fiscal year.")
    tables_path = _write_tables_json(
        tmp_path,
        [{"table_index": 0, "row_count": 2, "text": "Revenue | 331,839"}],
    )

    chunks = load_filing_chunks(
        company="Microsoft",
        narrative_path=narrative_path,
        tables_path=tables_path,
        chunk_size=50,
        overlap=5,
    )

    sources = {c.source for c in chunks}
    assert any("msft_narrative.txt" in s for s in sources)
    assert any("table0" in s for s in sources)


def test_load_filing_chunks_requires_at_least_one_path():
    with pytest.raises(ValueError):
        load_filing_chunks(company="Microsoft")
