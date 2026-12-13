# Launch Bar - Finance Q&A v1

Scope: something people might actually trust for finance decisions. This
document is the concrete bar that implies - not a vague "be careful,"
but what every answer must show and why, derived from this project's own
eval history (`src/afllm/eval_harness.py`, validated via repeated Colab
runs against an 18-example reviewer-approved eval set).

## Every answer must show

1. The retrieved source excerpts it was grounded in (company + filing
   section), not just the generated text, so a wrong answer is checkable
   against its own citations rather than trusted on the model's word.
2. Whether it falls in the numeric or qualitative category, and the
   confidence treatment that implies (below) - never presented with
   uniform, undifferentiated confidence.

## Numeric questions

`ratio_calculation_and_interpretation`, `multi_step_financial_reasoning`
(see `afllm.prompting.NUMERIC_TASK_TYPES`):

- Shown with the inline `[Verified calculation: ...]` line from
  `afllm.calculator`, confirmed reproducibly 7/7 against the eval set's
  reference answers after the growth-formula and margin-formula prompt
  fixes.
- Still gets the caution banner if `afllm.eval_harness.flag_risky_patterns`
  fires on it - a numeric answer is not exempt from the tripwire just
  because it is numeric.

## Everything else

Concept, caveat, and insufficient-source questions. Always shows a
"lower confidence - verify independently" banner, unconditionally -
`afllm.eval_harness.requires_caution_banner` returns `True` for every
non-numeric `task_type` regardless of whether a specific risk flag
fired. This category has no numeric safety net at all, and the
project's 18-example eval set is too small to trust any flagging
heuristic generalizing to a question shape it has not seen.

## Excluded from v1

The LoRA adapter (`qwen_lora_v1`). Evaluated throughout this project via
`disable_adapter()`; added no measured value and was shown to regress at
least one answer when enabled. Not wired into any launch pipeline.

## Known, accepted residual risk

Stated plainly rather than buried, since none of these are blockers but
all of them bound what "trust-grade" can honestly mean for v1:

- The eval set is 18 examples total. Enough to catch and fix the
  specific failure modes observed so far (growth/margin formula errors,
  a reflexive "yes" bias on single-metric-sufficiency caveat questions,
  a hallucinated calculation on purely conceptual questions) but not
  enough to claim broad coverage of finance Q&A in general. The
  caution-banner policy exists specifically because this gap cannot be
  closed by more prompt tuning alone.
- `concept_revenue_vs_profit_v1`'s specific failure (hallucinating an
  irrelevant calculation on a conceptual question) is caught by the
  banner, not fixed at the model level - users will see a correctly
  flagged but still-wrong answer, not a corrected one.
- The base model is 0.5B parameters. Some of what has been fixed
  (caveat reasoning, margin formula) is prompt-level pattern-matching
  validated against specific known cases, not demonstrated robust
  reasoning - it can plausibly fail the same way on a differently
  worded version of a question it currently passes.

## Open-source scope

Full repo - training recipe, eval harness, frontend, and this document -
under the MIT `LICENSE`. The LoRA adapter artifact itself stays excluded
per "Excluded from v1" above; publishing the recipe that produced it is
not the same as publishing a weights file this project already decided
not to ship.
