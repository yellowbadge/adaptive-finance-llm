"""Regression tests for afllm.data.load_corpus's loader routing.

This is the fix for a real failure: scripts/train.py used to call
afllm.data.load_wikitext2 unconditionally, including for
configs/finance_v1.yaml, whose dataset has no "text" column
(`ValueError: Column 'text' doesn't exist.`). load_corpus reads
cfg.loader and dispatches to the correct adapter instead.
"""

import sys
import types

import pytest

from afllm.config import DataConfig
from afllm.data import TokenizedCorpus, UnknownLoaderError, load_corpus


def _install_fake_datasets_and_transformers(monkeypatch, captured):
    """Same fake-module technique used by test_data_loader.py /
    test_finance_data.py - enough to exercise either real loader with
    zero network access."""

    def fake_load_dataset(name, config=None, split=None, streaming=None, cache_dir=None):
        captured.setdefault("load_dataset_calls", []).append(
            {"name": name, "config": config, "split": split, "streaming": streaming}
        )
        if streaming:
            return []  # finance loader: an empty stream is fine for a dispatch-only test
        return {
            "train": {"text": ["hello world"]},
            "validation": {"text": ["val text"]},
            "test": {"text": ["test text"]},
        }

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    class _FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"
        eos_token_id = 0
        vocab_size = 123

        def __call__(self, text, return_tensors=None):
            return {"input_ids": [1] * len(text.split())}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            captured["tokenizer_name"] = name
            return _FakeTokenizer()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


def test_load_corpus_default_loader_uses_wikitext2(monkeypatch):
    captured = {}
    _install_fake_datasets_and_transformers(monkeypatch, captured)

    cfg = DataConfig(cache_dir="/tmp/x")  # loader left at its default ("wikitext2")
    corpus = load_corpus(cfg)

    assert isinstance(corpus, TokenizedCorpus)
    assert captured["load_dataset_calls"][0]["streaming"] is None
    assert captured["load_dataset_calls"][0]["name"] == "Salesforce/wikitext"


def test_load_corpus_finance_loader_uses_load_finance_dataset(monkeypatch):
    captured = {}
    _install_fake_datasets_and_transformers(monkeypatch, captured)

    cfg = DataConfig(
        loader="finance",
        dataset_name="nvidia/Nemotron-SpecializedDomains-Finance-v1",
        max_examples=0,
    )
    corpus = load_corpus(cfg)

    assert isinstance(corpus, TokenizedCorpus)
    assert captured["load_dataset_calls"][0]["streaming"] is True
    assert captured["load_dataset_calls"][0]["name"] == "nvidia/Nemotron-SpecializedDomains-Finance-v1"


def test_load_corpus_finance_loader_never_requests_a_non_streaming_load(monkeypatch):
    """The exact bug class this fixes: calling the wrong loader for the
    finance config would call load_dataset without streaming=True (as
    load_wikitext2 does) and then fail on the dataset's schema. Assert no
    such call happens when loader="finance"."""
    captured = {}
    _install_fake_datasets_and_transformers(monkeypatch, captured)

    cfg = DataConfig(loader="finance", max_examples=0)
    load_corpus(cfg)

    assert all(call["streaming"] is True for call in captured["load_dataset_calls"])


def test_load_corpus_wikitext2_loader_never_streams(monkeypatch):
    captured = {}
    _install_fake_datasets_and_transformers(monkeypatch, captured)

    cfg = DataConfig(loader="wikitext2", cache_dir="/tmp/x")
    load_corpus(cfg)

    assert all(call["streaming"] is None for call in captured["load_dataset_calls"])


def test_load_corpus_rejects_unknown_loader_name():
    cfg = DataConfig(loader="not_a_real_loader")
    with pytest.raises(UnknownLoaderError, match="not_a_real_loader"):
        load_corpus(cfg)
