"""Regression test for the real Colab failure:

    ValueError: Column 'text' doesn't exist.

scripts/train.py used to call afllm.data.load_wikitext2 unconditionally,
so running it against configs/finance_v1.yaml (whose dataset has no
"text" column) failed. scripts/train.py now calls afllm.data.load_corpus,
which reads cfg.data.loader. This test drives scripts/train.py's real
main() end to end against a finance-shaped config and asserts
load_wikitext2 is never invoked - training itself (afllm.train.train) is
stubbed out so this stays a fast, network-free unit test of the routing,
not a real training run.
"""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import afllm.data as afllm_data  # noqa: E402
import train as train_script  # noqa: E402


_FINANCE_CONFIG = """
name: finance_dispatch_test
model:
  vocab_size: 123
  dim: 8
  n_layers: 1
  n_heads: 1
  n_kv_heads: 1
  max_seq_len: 8
  dropout: 0.0
  tie_embeddings: true
data:
  loader: finance
  dataset_name: nvidia/Nemotron-SpecializedDomains-Finance-v1
  tokenizer_name: gpt2
  cache_dir: {cache_dir}
  seq_len: 1
  num_workers: 0
  max_examples: 20
train:
  batch_size: 2
  grad_accum_steps: 1
  max_steps: 1
  lr: 0.001
  min_lr: 0.0001
  warmup_steps: 1
  eval_interval: 1
  eval_steps: 1
  checkpoint_interval: 1
  checkpoint_dir: {checkpoint_dir}
  log_dir: {log_dir}
  seed: 1337
  amp: false
  device: cpu
  resume: false
"""


def _install_fakes(monkeypatch, captured):
    def fake_load_dataset(name, config=None, split=None, streaming=None, cache_dir=None):
        captured.setdefault("load_dataset_calls", []).append(
            {"name": name, "split": split, "streaming": streaming}
        )
        if streaming:
            # Enough examples (at the default ~90/5/5 split weights) that
            # train_ds ends up non-empty - needed because DataLoader's
            # RandomSampler (shuffle=True, used for the train loader)
            # raises at construction time for a zero-length dataset, even
            # though train() itself is stubbed out below.
            return [
                {
                    "uuid": f"routing-test-{i}",
                    "messages": [
                        {"role": "user", "content": f"question {i}"},
                        {"role": "assistant", "content": f"answer {i}"},
                    ],
                }
                for i in range(20)
            ]
        # load_wikitext2's non-streaming shape: a dict of splits, each
        # with a "text" column.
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
            return _FakeTokenizer()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


def test_train_script_never_calls_load_wikitext2_for_a_finance_config(monkeypatch, tmp_path, capsys):
    captured = {}
    _install_fakes(monkeypatch, captured)

    def load_wikitext2_must_not_be_called(cfg):
        raise AssertionError(
            "load_wikitext2 was called for a loader='finance' config - "
            "this is exactly the bug this test guards against."
        )

    monkeypatch.setattr(afllm_data, "load_wikitext2", load_wikitext2_must_not_be_called)

    train_calls = []

    def fake_train(cfg, train_loader, val_loader, log_fn=print, *, tokenizer_vocab_size):
        train_calls.append(tokenizer_vocab_size)
        return {"step": 0}

    monkeypatch.setattr(train_script, "train", fake_train)

    config_path = tmp_path / "finance_dispatch_test.yaml"
    config_path.write_text(
        _FINANCE_CONFIG.format(
            cache_dir=tmp_path / "data",
            checkpoint_dir=tmp_path / "checkpoints",
            log_dir=tmp_path / "logs",
        )
    )

    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config_path)])
    train_script.main()

    assert len(captured["load_dataset_calls"]) == 1
    assert captured["load_dataset_calls"][0]["streaming"] is True
    assert captured["load_dataset_calls"][0]["name"] == "nvidia/Nemotron-SpecializedDomains-Finance-v1"
    assert train_calls == [123]  # train() was reached, with the finance corpus's vocab_size


def test_train_script_uses_load_wikitext2_for_the_default_baseline_loader(monkeypatch, tmp_path):
    """Non-regression: an unmodified (loader="wikitext2") config must
    still route through load_wikitext2, exactly as before this fix."""
    captured = {}
    _install_fakes(monkeypatch, captured)

    train_calls = []

    def fake_train(cfg, train_loader, val_loader, log_fn=print, *, tokenizer_vocab_size):
        train_calls.append(tokenizer_vocab_size)
        return {"step": 0}

    monkeypatch.setattr(train_script, "train", fake_train)

    baseline_config = _FINANCE_CONFIG.replace("loader: finance\n  ", "").replace(
        "dataset_name: nvidia/Nemotron-SpecializedDomains-Finance-v1",
        "dataset_name: Salesforce/wikitext\n  dataset_config: wikitext-2-raw-v1",
    )
    config_path = tmp_path / "baseline_dispatch_test.yaml"
    config_path.write_text(
        baseline_config.format(
            cache_dir=tmp_path / "data",
            checkpoint_dir=tmp_path / "checkpoints",
            log_dir=tmp_path / "logs",
        )
    )

    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config_path)])
    train_script.main()

    assert len(captured["load_dataset_calls"]) == 1
    assert captured["load_dataset_calls"][0]["streaming"] is None
    assert captured["load_dataset_calls"][0]["name"] == "Salesforce/wikitext"
    assert train_calls == [123]
