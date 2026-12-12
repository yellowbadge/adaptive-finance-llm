import pytest

from afllm.calculator import (
    extract_final_expression,
    safe_eval_arithmetic,
    verify_and_correct_calculation,
)


def test_safe_eval_arithmetic_basic_operations():
    assert safe_eval_arithmetic("1 + 2") == 3
    assert safe_eval_arithmetic("10 - 4") == 6
    assert safe_eval_arithmetic("3 * 4") == 12
    assert safe_eval_arithmetic("9 / 2") == 4.5


def test_safe_eval_arithmetic_matches_the_real_growth_calculation():
    # the exact case that exposed the model's mid-calculation slip
    result = safe_eval_arithmetic("(331839 - 281724) / 281724 * 100")
    assert round(result, 2) == 17.79


def test_safe_eval_arithmetic_respects_operator_precedence_and_parens():
    assert safe_eval_arithmetic("(2 + 3) * 4") == 20
    assert safe_eval_arithmetic("2 + 3 * 4") == 14


def test_safe_eval_arithmetic_rejects_names_and_calls():
    with pytest.raises(ValueError):
        safe_eval_arithmetic("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_eval_arithmetic("open('/etc/passwd')")


def test_safe_eval_arithmetic_rejects_non_arithmetic_syntax():
    with pytest.raises(ValueError):
        safe_eval_arithmetic("1; 2")
    with pytest.raises(ValueError):
        safe_eval_arithmetic("not a number at all")


def test_extract_final_expression_from_real_growth_question_slip():
    # the exact slip observed in this conversation: model wrote $49,115
    # instead of $50,115 three lines after computing it correctly
    answer = (
        "The dollar increase in Microsoft revenue from $281,724 million to $331,839 million is:\n\n"
        "$331,839 - $281,724 = $50,115 million\n\n"
        "To calculate the percentage growth, we use the formula:\n\n"
        "Percentage Growth = [(New Value - Old Value) / Old Value] x 100\n\n"
        "Plugging in the values:\n\n"
        "Percentage Growth = [($331,839 - $281,724) / $281,724] x 100\n"
        "Percentage Growth = [$49,115 / $281,724] x 100\n"
        "Percentage Growth \u2248 17.54%\n\n"
        "So, Microsoft revenue grew approximately 17.54% from $281,724 million to $331,839 million."
    )
    expr = extract_final_expression(answer)

    assert expr is not None
    # the model's own slip ($49,115) is what actually got plugged in last,
    # so the verified value should reflect that discrepancy, not silently
    # "fix" it to the correct $50,115 the model stated two lines earlier
    assert round(safe_eval_arithmetic(expr), 2) == round((49115 / 281724) * 100, 2)


def test_extract_final_expression_from_latex_frac_margin_answer():
    answer = (
        "4. **Substitute the values into the formula**:\n"
        "\\[\n"
        "\\text{Operating Margin} = \\frac{\\$155,237}{\\$331,839}\n"
        "\\]\n\n"
        "5. **Perform the division**:\n"
        "\\[\n"
        "\\text{Operating Margin} = 0.465\n"
        "\\]\n\n"
        "Therefore, the operating margin for Microsoft's FY2026 is approximately 46.5%."
    )
    expr = extract_final_expression(answer)

    assert expr is not None
    assert round(safe_eval_arithmetic(expr), 4) == round(155237 / 331839, 4)


def test_extract_final_expression_returns_none_for_prose_without_arithmetic():
    answer = "The difference indicates non-cash adjustments affected the relationship between earnings and cash."
    assert extract_final_expression(answer) is None


def test_verify_and_correct_calculation_appends_verified_line():
    answer = "Operating Margin = \\frac{\\$155,237}{\\$331,839} = 0.465"
    corrected = verify_and_correct_calculation(answer)

    assert answer in corrected
    assert "[Verified calculation:" in corrected


def test_verify_and_correct_calculation_leaves_unparseable_answers_unchanged():
    answer = "This answer contains no calculable expression at all."
    assert verify_and_correct_calculation(answer) == answer


def test_extract_final_expression_handles_latex_left_right_delimiters():
    # real generated answer (ratio_apple_gross_margin_pct_v1): the final,
    # correct calculation is wrapped in \left( ... \right), which used to
    # leave "left"/"right" letters that broke the candidate regex and
    # made extraction silently fall back to an earlier, wrong expression
    answer = (
        "4. **Determine the Gross Margin Percentage:**\n"
        "   - Gross Margin Percentage = \\(\\frac{\\text{Gross Margin}}{\\text{Net Sales}} \\times 100\\)\n"
        "   Substituting the calculated Gross Margin and Net Sales:\n"
        "   \\[\n"
        "   \\text{Gross Margin Percentage} = \\left( \\frac{\\$195,201}{\\$416,161} \\right) \\times 100\n"
        "   \\]\n\n"
        "5. **Perform the division and multiplication:**\n"
        "   \\[\n"
        "   \\text{Gross Margin Percentage} = \\left( \\frac{195,201}{416,161} \\right) \\times 100 \\approx 46.9\\%\n"
        "   \\]\n\n"
        "Therefore, Apple's gross margin percentage for FY2025 was approximately **46.9%**."
    )
    expr = extract_final_expression(answer)

    assert expr is not None
    assert round(safe_eval_arithmetic(expr), 2) == round((195201 / 416161) * 100, 2)


def test_extract_final_expression_strips_unit_words_between_operator_and_operand():
    # real generated answer (multi_jpm_nii_less_provision_v1): "million"
    # between each number and the next operator used to isolate the "-"
    # with only one adjacent operand, which parses as a *valid* unary
    # minus (-14212) instead of failing - silently wrong, not loudly none
    answer = (
        "3. Subtract the provision from the net interest income:\n"
        "   Net interest income = $95,443 million - $14,212 million = $81,231 million.\n\n"
        "Therefore, the net interest income after subtracting the provision for credit losses is **$81,231 million**."
    )
    expr = extract_final_expression(answer)

    assert expr is not None
    assert safe_eval_arithmetic(expr) == 95443 - 14212
