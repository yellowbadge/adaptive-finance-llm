import json

from afllm.eval_harness import (
    extract_reference_value,
    flag_risky_patterns,
    load_eval_records,
    requires_caution_banner,
    score_record,
    summarize,
)

MARGIN_RECORD = {
    "id": "ratio_msft_operating_margin_v1",
    "task_type": "ratio_calculation_and_interpretation",
    "question": "Using Microsoft's FY2026 revenue of $331,839 million and operating income of $155,237 million, calculate its operating margin.",
    "answer": "Operating margin = 155,237 ÷ 331,839 × 100 ≈ 46.78%. This means operating income was about 46.78% of reported revenue for the period.",
    "company": "Microsoft",
}

GROWTH_RECORD = {
    "id": "growth_msft_revenue_v1",
    "task_type": "growth_calculation",
    "question": "Microsoft revenue rose from $281,724 million to $331,839 million. Calculate the dollar increase and percentage growth.",
    "answer": "Dollar increase = 331,839 − 281,724 = $50,115 million. Percentage growth = 50,115 ÷ 281,724 × 100 ≈ 17.79%.",
    "company": "Microsoft",
}

CASH_FLOW_RECORD = {
    "id": "qual_msft_cash_flow_v1",
    "task_type": "qualitative_interpretation",
    "question": "Microsoft FY2026 operating cash flow exceeded net income by $49,186 million. What does this difference tell us, and what does it not tell us by itself?",
    "answer": "Operating cash flow was $49,186 million higher than net income for the period. The difference indicates that non-cash adjustments and working-capital changes, among other cash-flow statement adjustments, materially affected the relationship between earnings and operating cash. The difference alone does not identify which adjustments caused it or establish earnings quality.",
    "company": "Microsoft",
}

MARGIN_GENERATED = (
    "\\text{Operating Margin} = \\frac{\\$155,237}{\\$331,839}\n"
    "\\text{Operating Margin} \\approx 0.46\n\n"
    "So, the operating margin for Microsoft's FY2026 is approximately 46%."
)

GROWTH_GENERATED_WITH_SLIP = (
    "$331,839 - $281,724 = $50,115 million\n\n"
    "Percentage Growth = [($331,839 - $281,724) / $281,724] x 100\n"
    "Percentage Growth = [$49,115 / $281,724] x 100\n"
    "Percentage Growth ≈ 17.54%"
)


def test_extract_reference_value_prefers_percentage():
    assert extract_reference_value(MARGIN_RECORD["answer"]) == 46.78


def test_extract_reference_value_falls_back_to_last_dollar_figure():
    assert extract_reference_value(GROWTH_RECORD["answer"]) == 17.79  # the % still wins here
    dollar_only = "Dollar increase = $50,115 million."
    assert extract_reference_value(dollar_only) == 50115.0


def test_extract_reference_value_last_not_largest_dollar_figure():
    # real reference answer (multi_jpm_nii_less_provision_v1): the
    # computed result ($81,231) is *smaller* than one of the inputs
    # ($95,443) because this is a subtraction - "largest dollar figure"
    # would have picked the input, not the answer
    answer = "$95,443 million - $14,212 million = $81,231 million. This is a simple subtraction of the two reported amounts, not a substitute for the company's full income statement."
    assert extract_reference_value(answer) == 81231.0


def test_extract_reference_value_none_for_qualitative_answer_without_a_computed_number():
    # this reference answer only restates the $49,186 input figure, not a
    # newly computed one - still extractable as a dollar figure, so this
    # checks a genuinely numberless answer instead
    assert extract_reference_value("This is a purely qualitative explanation with no figures.") is None


def test_score_record_passes_when_generated_matches_reference_within_tolerance():
    result = score_record(MARGIN_RECORD, MARGIN_GENERATED, retrieved_companies=["Microsoft"])

    assert result.reference_value == 46.78
    assert result.verified_value is not None
    assert result.within_tolerance is True
    assert result.expected_company == "Microsoft"


def test_score_record_fails_when_generated_expression_diverges_from_reference():
    result = score_record(GROWTH_RECORD, GROWTH_GENERATED_WITH_SLIP, retrieved_companies=["Microsoft"])

    # the model's own expression used $49,115 instead of $50,115, so its
    # verified value (~17.43) diverges from the reference's 17.79 by more
    # than the default 5% relative tolerance
    assert result.reference_value == 17.79
    assert result.verified_value is not None
    assert result.within_tolerance is False


def test_score_record_marks_qualitative_question_as_not_automatically_gradable():
    result = score_record(
        CASH_FLOW_RECORD,
        "Generic qualitative answer with no extractable final expression.",
        retrieved_companies=["Microsoft"],
    )

    assert result.within_tolerance is None


def test_score_record_checks_retrieval_company_match():
    result = score_record(MARGIN_RECORD, MARGIN_GENERATED, retrieved_companies=["Apple", "Microsoft"])
    assert result.expected_company in result.retrieved_companies

    missed = score_record(MARGIN_RECORD, MARGIN_GENERATED, retrieved_companies=["Apple", "JPMorgan"])
    assert missed.expected_company not in missed.retrieved_companies


def test_summarize_counts_gradable_passed_and_manual_review_buckets():
    results = [
        score_record(MARGIN_RECORD, MARGIN_GENERATED, retrieved_companies=["Microsoft"]),
        score_record(GROWTH_RECORD, GROWTH_GENERATED_WITH_SLIP, retrieved_companies=["Microsoft"]),
        score_record(CASH_FLOW_RECORD, "No calculable content here.", retrieved_companies=["Apple"]),
    ]
    summary = summarize(results)

    assert summary["total"] == 3
    assert summary["automatically_gradable"] == 2  # margin + growth; cash flow has no expression
    assert summary["passed"] == 1  # margin passes, growth fails tolerance
    assert summary["needs_manual_review"] == 1
    assert summary["retrieval_company_checked"] == 3
    assert summary["retrieval_company_correct"] == 2  # margin + growth matched; cash flow (Apple) did not


def test_summarize_excludes_general_company_from_retrieval_check():
    # "General" questions aren't about any specific indexed filing, so a
    # retrieved company can never equal "General" - that must not count
    # as a retrieval miss.
    general_record = {**CASH_FLOW_RECORD, "company": "General"}
    results = [
        score_record(MARGIN_RECORD, MARGIN_GENERATED, retrieved_companies=["Microsoft"]),
        score_record(general_record, "No calculable content here.", retrieved_companies=["Apple"]),
    ]
    summary = summarize(results)

    assert summary["retrieval_company_checked"] == 1
    assert summary["retrieval_company_correct"] == 1


def test_flag_risky_patterns_flags_unqualified_yes_on_sufficiency_question():
    question = "Can an increase in total assets by itself establish that a bank is more financially sound?"
    answer = "Yes, an increase in total assets alone can establish that a bank is more financially sound."
    flags = flag_risky_patterns(question, answer)
    assert len(flags) == 1
    assert "sufficient" in flags[0] or "Yes" in flags[0]


def test_flag_risky_patterns_does_not_flag_correctly_qualified_no():
    question = "Can an increase in total assets by itself establish that a bank is more financially sound?"
    answer = "No, an increase in total assets alone does not establish that a bank is more financially sound."
    assert flag_risky_patterns(question, answer) == []


def test_flag_risky_patterns_flags_hallucinated_dollar_figure_on_conceptual_question():
    question = "What is the difference between revenue and profit?"
    answer = "The difference is $198,090 million, computed by subtracting profit from revenue."
    flags = flag_risky_patterns(question, answer)
    assert len(flags) == 1
    assert "dollar" in flags[0].lower()


def test_flag_risky_patterns_returns_empty_for_clean_answer():
    question = "What is working capital, and what does it generally indicate?"
    answer = "Working capital is current assets minus current liabilities."
    assert flag_risky_patterns(question, answer) == []


def test_summarize_counts_risk_flagged_results():
    results = [
        score_record(MARGIN_RECORD, MARGIN_GENERATED, retrieved_companies=["Microsoft"]),
        score_record(
            {**CASH_FLOW_RECORD, "question": "Can an increase in cash flow by itself establish improved health?"},
            "Yes, this establishes improved health.",
            retrieved_companies=["Microsoft"],
        ),
    ]
    summary = summarize(results)
    assert summary["risk_flagged"] == 1


def test_requires_caution_banner_always_true_for_qualitative_task_types():
    assert requires_caution_banner("finance_concept_explanation", []) is True
    assert requires_caution_banner("risk_and_uncertainty_caveat", []) is True
    assert requires_caution_banner("answering_when_source_is_insufficient", []) is True
    assert requires_caution_banner(None, []) is True


def test_requires_caution_banner_false_for_clean_numeric_answer():
    assert requires_caution_banner("ratio_calculation_and_interpretation", []) is False
    assert requires_caution_banner("multi_step_financial_reasoning", []) is False


def test_requires_caution_banner_true_for_flagged_numeric_answer():
    assert requires_caution_banner("ratio_calculation_and_interpretation", ["some flag"]) is True


def test_load_eval_records_concatenates_multiple_jsonl_files(tmp_path):
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "validation.jsonl"
    train_path.write_text(json.dumps(MARGIN_RECORD) + "\n" + json.dumps(GROWTH_RECORD) + "\n")
    val_path.write_text(json.dumps(CASH_FLOW_RECORD) + "\n")

    records = load_eval_records(train_path, val_path)

    assert len(records) == 3
    assert {r["id"] for r in records} == {
        MARGIN_RECORD["id"],
        GROWTH_RECORD["id"],
        CASH_FLOW_RECORD["id"],
    }
