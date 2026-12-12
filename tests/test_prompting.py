from afllm.prompting import build_prompt


def test_build_prompt_includes_numeric_instructions_for_ratio_task_type():
    prompt = build_prompt("What is the margin?", "context here", "ratio_calculation_and_interpretation")
    assert "gross margin % = (net sales - cost of sales) / net sales" in prompt
    assert "a single metric alone" not in prompt


def test_build_prompt_includes_numeric_instructions_for_multi_step_task_type():
    prompt = build_prompt("Compute X", "context here", "multi_step_financial_reasoning")
    assert "(new value - old value) / old value x 100" in prompt


def test_build_prompt_includes_caveat_instruction_for_risk_task_type():
    prompt = build_prompt("Can we conclude X?", "context here", "risk_and_uncertainty_caveat")
    assert "a single metric alone" in prompt
    assert "gross margin %" not in prompt


def test_build_prompt_includes_concept_instruction_for_concept_task_type():
    prompt = build_prompt("What is working capital?", "context here", "finance_concept_explanation")
    assert "do not perform any calculation" in prompt
    assert "gross margin %" not in prompt


def test_build_prompt_has_no_extra_instruction_for_insufficient_source_task_type():
    prompt = build_prompt("Can this predict the stock price?", "context here", "answering_when_source_is_insufficient")
    assert "gross margin %" not in prompt
    assert "a single metric alone" not in prompt
    assert "do not perform any calculation" not in prompt


def test_build_prompt_handles_unknown_or_missing_task_type():
    prompt = build_prompt("A question", "some context", None)
    assert "Use the following filing excerpts" in prompt
    assert "some context" in prompt
    assert "A question" in prompt
