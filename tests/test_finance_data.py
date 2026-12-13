"""Tests for the finance dataset adapter (afllm.finance_data).

`load_finance_dataset` lazily imports `datasets` and `transformers`
(neither is a hard dependency of this package's core - see
afllm/finance_data.py's module docstring). These tests fake both out via
`sys.modules` injection, the same technique `tests/test_data_loader.py`
uses for the WikiText-2 loader, so they exercise the real streaming code
path with zero network access.
"""

import sys
import types

import torch

from afllm.config import DataConfig
from afllm.data import TokenBlockDataset
from afllm.finance_data import (
    DEFAULT_SPLIT_WEIGHTS,
    assign_split,
    extract_text_from_messages,
    load_finance_dataset,
)


# ---------------------------------------------------------------------------
# extract_text_from_messages
# ---------------------------------------------------------------------------


def test_extract_text_from_messages_basic_turn_order():
    messages = [
        {"role": "user", "content": "What is a discounted cash flow?"},
        {"role": "assistant", "content": "It is a valuation method."},
    ]
    text = extract_text_from_messages(messages)
    assert text == (
        "User: What is a discounted cash flow?\n"
        "Assistant: It is a valuation method."
    )


def test_extract_text_from_messages_drops_system_role():
    messages = [
        {"role": "system", "content": "You are a finance assistant."},
        {"role": "user", "content": "Define EBITDA."},
        {"role": "assistant", "content": "Earnings before interest, taxes, depreciation, and amortization."},
    ]
    text = extract_text_from_messages(messages)
    assert "finance assistant" not in text
    assert text.startswith("User: Define EBITDA.")


def test_extract_text_from_messages_skips_empty_or_missing_content():
    messages = [
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": "Real answer."},
        {"role": "user"},  # no "content" key at all
    ]
    text = extract_text_from_messages(messages)
    assert text == "Assistant: Real answer."


def test_extract_text_from_messages_empty_list_yields_empty_string():
    assert extract_text_from_messages([]) == ""


# ---------------------------------------------------------------------------
# assign_split
# ---------------------------------------------------------------------------


def test_assign_split_is_deterministic_for_same_id_and_seed():
    results = {assign_split("example-42", seed=1337) for _ in range(20)}
    assert len(results) == 1


def test_assign_split_only_returns_known_bucket_names():
    for i in range(200):
        split = assign_split(f"example-{i}", seed=1337)
        assert split in DEFAULT_SPLIT_WEIGHTS


def test_assign_split_different_seed_can_change_assignment():
    # Not guaranteed for every single id, but across many ids at least one
    # must differ between two different seeds - otherwise the seed isn't
    # actually influencing the assignment at all.
    changed = any(
        assign_split(f"example-{i}", seed=1) != assign_split(f"example-{i}", seed=2)
        for i in range(500)
    )
    assert changed


def test_assign_split_roughly_matches_configured_weights():
    counts = {"train": 0, "validation": 0, "test": 0}
    n = 5000
    for i in range(n):
        counts[assign_split(f"item-{i}", seed=7)] += 1

    for name, weight in DEFAULT_SPLIT_WEIGHTS.items():
        observed = counts[name] / n
        assert abs(observed - weight) < 0.02, (name, observed, weight)


# ---------------------------------------------------------------------------
# load_finance_dataset - split isolation and streaming behavior
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    eos_token_id = 0
    vocab_size = 777

    def __init__(self):
        self.calls = []

    def __call__(self, text, return_tensors=None):
        self.calls.append(text)
        # One token id per word - enough to make per-example token counts
        # distinguishable in tests, and deterministic across calls.
        return {"input_ids": [1] * len(text.split())}


def _conversation(idx: int, label: str) -> dict:
    """An example matching the dataset's actual published schema (checked
    against its Hub dataset viewer, not assumed): top-level `messages`,
    `uuid`, `license`, and `used_in` columns."""
    return {
        "uuid": f"{label}-{idx}",
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": f"question number {idx} {label}"},
            {"role": "assistant", "content": f"answer number {idx} {label}"},
        ],
        "license": "CC BY 4.0",
        "used_in": ["sft"],
    }


def _install_fakes(monkeypatch, examples, captured=None):
    captured = captured if captured is not None else {}

    def fake_load_dataset(name, split=None, streaming=None, cache_dir=None):
        captured["dataset_name"] = name
        captured["split"] = split
        captured["streaming"] = streaming
        return list(examples)  # a plain list is iterable, standing in for an IterableDataset

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    tokenizer = _FakeTokenizer()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            captured["tokenizer_name"] = name
            return tokenizer

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    return captured, tokenizer


def test_load_finance_dataset_streams_only_the_train_split(monkeypatch):
    examples = [_conversation(i, "x") for i in range(10)]
    captured, _ = _install_fakes(monkeypatch, examples)

    cfg = DataConfig(dataset_name="nvidia/Nemotron-SpecializedDomains-Finance-v1")
    load_finance_dataset(cfg)

    assert captured["dataset_name"] == "nvidia/Nemotron-SpecializedDomains-Finance-v1"
    assert captured["split"] == "train"
    assert captured["streaming"] is True


def test_load_finance_dataset_respects_max_examples_cap(monkeypatch):
    examples = [_conversation(i, "x") for i in range(100)]
    _, tokenizer = _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=5)
    load_finance_dataset(cfg)

    # One tokenizer call per example actually used.
    assert len(tokenizer.calls) == 5


def test_load_finance_dataset_tokenizes_per_example_not_whole_corpus(monkeypatch):
    """Regression guard: if the whole corpus were ever joined into one
    string before tokenizing (like load_wikitext2's encode_split), there
    would be exactly one call to the tokenizer instead of one per
    example."""
    examples = [_conversation(i, "x") for i in range(8)]
    _, tokenizer = _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=None)
    load_finance_dataset(cfg)

    assert len(tokenizer.calls) == 8
    for call_text, example in zip(tokenizer.calls, examples):
        # Each call corresponds to exactly one example's extracted text,
        # never multiple examples concatenated together.
        assert f"question number" in call_text
        assert call_text.count("User:") == 1
        assert call_text.count("Assistant:") == 1


def test_load_finance_dataset_never_leaks_validation_or_test_into_train(monkeypatch):
    """Split isolation: force every example's split assignment explicitly
    (bypassing the hash) and confirm train/validation/test never mix -
    specifically, content assigned to validation/test never appears in
    the train tensor."""
    examples = [_conversation(i, "x") for i in range(30)]
    _install_fakes(monkeypatch, examples)

    # Force a known, varied split assignment by id so we can assert
    # on it directly rather than relying on hash output.
    forced = {}
    expected_tokens = {"train": 0, "validation": 0, "test": 0}
    for i, ex in enumerate(examples):
        split = ("train", "validation", "test")[i % 3]
        forced[ex["uuid"]] = split
        text = extract_text_from_messages(ex["messages"])
        expected_tokens[split] += len(text.split()) + 1  # +1 for the appended eos id

    import afllm.finance_data as finance_data

    def fake_assign_split(example_id, seed, weights=None):
        return forced[example_id]

    monkeypatch.setattr(finance_data, "assign_split", fake_assign_split)

    cfg = DataConfig(max_examples=None)
    corpus = finance_data.load_finance_dataset(cfg)

    assert corpus.train.numel() == expected_tokens["train"]
    assert corpus.validation.numel() == expected_tokens["validation"]
    assert corpus.test.numel() == expected_tokens["test"]


def test_load_finance_dataset_split_assignment_is_reproducible_across_runs(monkeypatch):
    """Same max_examples + same split_seed -> identical per-example split
    assignment and identical resulting tensors, run to run."""
    examples = [_conversation(i, "x") for i in range(40)]

    _install_fakes(monkeypatch, examples)
    cfg = DataConfig(max_examples=40, split_seed=4242)
    corpus_a = load_finance_dataset(cfg)

    _install_fakes(monkeypatch, examples)
    corpus_b = load_finance_dataset(cfg)

    assert torch.equal(corpus_a.train, corpus_b.train)
    assert torch.equal(corpus_a.validation, corpus_b.validation)
    assert torch.equal(corpus_a.test, corpus_b.test)


def test_load_finance_dataset_populates_all_three_splits_on_a_small_stream(monkeypatch):
    """Regression test for the exact reported failure: streaming 200
    examples through the *real* (unmocked) `assign_split` previously
    produced 198 train / 0 validation / 2 test, because the old 98/1/1
    default split weights gave validation/test only a ~2-example
    expectation at n=200 - easily zero by sampling variance alone (see
    DEFAULT_SPLIT_WEIGHTS' docstring). With unique uuids and the current
    ~90/5/5 weights, a 200-example stream must populate train,
    validation, AND test - none may be empty."""
    examples = [_conversation(i, "smoke") for i in range(200)]
    _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=200)  # default split_seed, real assign_split
    corpus = load_finance_dataset(cfg)

    assert corpus.train.numel() > 0
    assert corpus.validation.numel() > 0
    assert corpus.test.numel() > 0

    total_tokens = corpus.train.numel() + corpus.validation.numel() + corpus.test.numel()
    expected_total = sum(
        len(extract_text_from_messages(ex["messages"]).split()) + 1 for ex in examples
    )
    assert total_tokens == expected_total  # every example landed in exactly one split


def test_load_finance_dataset_falls_back_to_content_hash_when_uuid_missing(monkeypatch):
    """Examples without a "uuid" field (a defensive fallback only - the
    actual published schema always has one) must still get a stable,
    content-derived split assignment rather than crashing or falling back
    to stream position (which would make the split depend on iteration
    order)."""
    examples = [
        {
            "messages": [
                {"role": "user", "content": f"no id here {i}"},
                {"role": "assistant", "content": f"reply {i}"},
            ]
        }
        for i in range(5)
    ]
    _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=None)
    corpus = load_finance_dataset(cfg)  # must not raise

    expected_total = sum(
        len(extract_text_from_messages(ex["messages"]).split()) + 1 for ex in examples
    )
    total_tokens = corpus.train.numel() + corpus.validation.numel() + corpus.test.numel()
    assert total_tokens == expected_total


def test_load_finance_dataset_skips_examples_with_no_extractable_text(monkeypatch):
    examples = [
        {"uuid": "empty-1", "messages": [{"role": "system", "content": "no user/assistant turns"}]},
        _conversation(0, "x"),
    ]
    _, tokenizer = _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=None)
    load_finance_dataset(cfg)

    assert len(tokenizer.calls) == 1  # the empty-turn example was skipped


def test_load_finance_dataset_handles_real_schema_shape_with_extra_columns(monkeypatch):
    """Regression guard for the actual published schema (confirmed against
    the dataset's Hub viewer): examples carry `uuid`, `license`, and
    `used_in` columns alongside `messages`, and a `system` turn with empty
    content (as seen in real samples) must be dropped rather than crash
    extraction or appear in the extracted text."""
    examples = [_conversation(0, "schema-check")]
    _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=None)
    corpus = load_finance_dataset(cfg)  # must not raise on license/used_in columns

    total_tokens = corpus.train.numel() + corpus.validation.numel() + corpus.test.numel()
    assert total_tokens > 0

    text = extract_text_from_messages(examples[0]["messages"])
    assert "system" not in text.lower()
    assert text.startswith("User:")


# ---------------------------------------------------------------------------
# Integration with the existing fixed-length block dataset
# ---------------------------------------------------------------------------


def test_finance_train_tokens_chunk_into_fixed_length_blocks(monkeypatch):
    examples = [_conversation(i, "x") for i in range(50)]
    _install_fakes(monkeypatch, examples)

    cfg = DataConfig(max_examples=None, seq_len=4)
    corpus = load_finance_dataset(cfg)

    ds = TokenBlockDataset(corpus.train, cfg.seq_len)
    assert len(ds) >= 1
    for idx in range(len(ds)):
        x, y = ds[idx]
        assert len(x) == cfg.seq_len
        assert len(y) == cfg.seq_len
        # TokenBlockDataset's own input/target alignment is covered by
        # tests/test_token_block_dataset.py; this test only confirms the
        # finance adapter's output tensor integrates with it at all (right
        # dtype, enough tokens for at least one full block).
        assert x.dtype == torch.long
