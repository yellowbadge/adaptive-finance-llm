"""Finance-domain dataset adapter.

Adapter for `nvidia/Nemotron-SpecializedDomains-Finance-v1` (CC BY 4.0).
Per the dataset's actual Hub schema (confirmed via its dataset viewer, not
assumed), each example has four top-level columns: `messages` (a list of
`{"role", "content"}` records - roles observed: "system", "user",
"assistant"), `uuid` (a per-example string identifier), `license`, and
`used_in`. Only a single `train` split is published on the Hub - there is
no official validation or test split (the dataset card's own usage
example references a "validation" split that does not actually exist in
the published data).

This module streams that published train split (never materializing the
whole dataset in memory) and deterministically assigns each example to a
*locally created* train/validation/test subset via a seeded hash of a
per-example identifier (see `assign_split`). These are project-local
splits only, not an official dataset split - re-running with the same
`split_seed` reproduces the same assignment, but a different seed (or a
different project) would not.

Like `afllm.data`, this module is import-safe without network access;
network/streaming calls only happen inside `load_finance_dataset`.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import torch

from afllm.config import DataConfig
from afllm.data import TokenizedCorpus

# Locally created split proportions (sum to 1.0; ~90/5/5). The dataset
# itself publishes only a "train" split; these are *not* an official
# split of the source dataset.
#
# Previously 98/1/1: at validation/test weight 0.01 each, a small
# `max_examples` subset (e.g. 200) has a `(1 - 0.01)**200 ≈ 13%` chance of
# landing *zero* examples in validation (same for test) purely from
# sampling variance - confirmed in practice (a 200-example smoke test
# produced 198/0/2). At 0.05 each, that same event's probability drops to
# `(1 - 0.05)**200 ≈ 0.003%`, so a 200+-example subset reliably populates
# all three splits while still keeping train dominant.
DEFAULT_SPLIT_WEIGHTS: dict[str, float] = {
    "train": 0.90,
    "validation": 0.05,
    "test": 0.05,
}

_ROLE_LABELS = {"user": "User", "assistant": "Assistant"}


def extract_text_from_messages(messages: Iterable[dict]) -> str:
    """Render a `messages` record (a list of `{"role", "content"}` dicts)
    into one consistent text blob suitable for causal LM training.

    Only `user` and `assistant` turns are included (e.g. a `system` turn,
    if present, is dropped) - each becomes its own line formatted as
    "<Role>: <content>", in original order, joined with newlines. Turns
    with missing/empty content are skipped entirely rather than emitting
    an empty "Role: " line.
    """
    lines = []
    for message in messages:
        role = message.get("role")
        label = _ROLE_LABELS.get(role)
        if label is None:
            continue
        content = (message.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def assign_split(
    example_id: str,
    seed: int,
    weights: dict[str, float] = DEFAULT_SPLIT_WEIGHTS,
) -> str:
    """Deterministically assign one example to a local train/validation/test
    bucket, purely as a function of `(seed, example_id)` - no shared state
    and no dependence on iteration order, so it works correctly against a
    streamed (not fully materialized) dataset and is stable across runs,
    processes, and machines given the same seed.

    Uses a stable SHA-256 hash of "<seed>:<example_id>" mapped into
    [0, 1) and bucketed by cumulative `weights` (iterated in the dict's
    insertion order), rather than e.g. `hash()`, whose per-process
    salting makes it unsuitable for anything that must reproduce across
    runs.
    """
    digest = hashlib.sha256(f"{seed}:{example_id}".encode("utf-8")).hexdigest()
    point = int(digest[:16], 16) / float(0x10000000000000000)

    cumulative = 0.0
    names = list(weights)
    for name in names[:-1]:
        cumulative += weights[name]
        if point < cumulative:
            return name
    return names[-1]  # last bucket also catches float rounding at the top end


def load_finance_dataset(
    cfg: DataConfig,
    split_weights: dict[str, float] = DEFAULT_SPLIT_WEIGHTS,
) -> TokenizedCorpus:
    """Stream the dataset's published `train` split, assign each example to
    a local train/validation/test subset (see `assign_split`), and
    tokenize incrementally.

    Deliberately tokenizes one example's extracted text at a time (never
    joining the whole streamed subset into a single string first, unlike
    `afllm.data.load_wikitext2`'s small, fully-in-memory WikiText-2):
    memory use stays bounded by one example at a time rather than growing
    with `cfg.max_examples`. An `tokenizer.eos_token_id` is appended after
    each example's tokens so examples remain distinguishable token
    sequences when later chunked into fixed-length blocks.

    `cfg.max_examples` (if set) caps how many examples are pulled from the
    stream, for a deterministic, reproducible subset rather than the
    entire (much larger) published split - re-running with the same
    `cfg.max_examples` and `cfg.split_seed` reproduces the same subset and
    the same train/validation/test assignment. The cap is applied to
    examples consumed overall, not per-split: each example's split is
    decided independently by `assign_split` *before* the cap is checked
    against it, so the cap never preferentially admits train examples
    over validation/test ones - with `split_weights` reasonably balanced
    (see `DEFAULT_SPLIT_WEIGHTS`) and `max_examples` large enough (a few
    hundred, for the default ~90/5/5 weights), all three splits end up
    populated.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    stream = load_dataset(cfg.dataset_name, split="train", streaming=True)

    token_ids: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    examples_used = 0
    for example in stream:
        if cfg.max_examples is not None and examples_used >= cfg.max_examples:
            break

        text = extract_text_from_messages(example.get("messages") or [])
        if not text:
            continue

        # "uuid" is the dataset's own published per-example identifier
        # (confirmed against the actual Hub schema - there is no "id"
        # column).
        example_id = example.get("uuid")
        if example_id is None:
            # Defensive fallback only (e.g. a differently-shaped example
            # slipping through, or a future schema change): hash the
            # extracted content itself, so the split assignment still
            # depends only on the example's own content, never on its
            # position in the stream.
            example_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
        split = assign_split(str(example_id), cfg.split_seed, split_weights)

        ids = tokenizer(text, return_tensors=None)["input_ids"]
        token_ids[split].extend(ids)
        if tokenizer.eos_token_id is not None:
            token_ids[split].append(tokenizer.eos_token_id)

        examples_used += 1

    return TokenizedCorpus(
        train=torch.tensor(token_ids["train"], dtype=torch.long),
        validation=torch.tensor(token_ids["validation"], dtype=torch.long),
        test=torch.tensor(token_ids["test"], dtype=torch.long),
        vocab_size=tokenizer.vocab_size,
    )
