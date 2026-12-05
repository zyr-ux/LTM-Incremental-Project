import pytest

from src.prompt_eval import (
    check_prompt_gate,
    count_sentences,
    evaluate_prompt_version,
    load_prompt_eval_set,
    run_ab_test,
    score_response,
)
from src.prompt_templates import (
    ACTIVE_PROMPT_VERSION,
    get_prompt_template,
    list_prompt_versions,
)


def test_prompt_versions_and_template_lookup():
    versions = list_prompt_versions()
    assert "v1" in versions
    assert "v2" in versions
    assert ACTIVE_PROMPT_VERSION in versions

    template = get_prompt_template("v2")
    messages = template.format_messages(context="30 days return policy.", question="Can I return?")
    assert len(messages) == 2
    assert "30 days return policy." in str(messages[1].content)

    with pytest.raises(ValueError):
        get_prompt_template("v999")


def test_load_prompt_eval_set():
    eval_set = load_prompt_eval_set()
    assert len(eval_set) >= 5
    first = eval_set[0]
    assert "question" in first
    assert "ground_truth" in first
    assert "expected_keywords" in first


def test_score_response_and_sentence_count():
    assert count_sentences("One sentence. Two sentences!") == 2

    metrics = score_response(
        answer="You can return items within 30 days.",
        grounded=True,
        expected_keywords=["30", "days", "return"],
        max_sentences=3,
        must_be_grounded=True,
    )
    assert metrics["keyword_recall"] == 1.0
    assert metrics["conciseness"] == 1.0
    assert metrics["grounding"] == 1.0
    assert metrics["overall_score"] == 1.0


def test_evaluate_prompt_version_and_ab_test(tmp_path):
    eval_set = load_prompt_eval_set()[:2]
    report = evaluate_prompt_version("v2", eval_set=eval_set)
    assert report["prompt_version"] == "v2"
    assert report["num_cases"] == 2
    assert 0.0 <= report["average_metrics"]["overall_score"] <= 1.0

    ab_path = tmp_path / "ab_results.json"
    ab_report = run_ab_test("v1", "v2", eval_set=eval_set, output_path=ab_path)
    assert ab_report["winner"] in ("v1", "v2")
    assert ab_path.exists()

    assert isinstance(check_prompt_gate("v2", "v1", min_score=0.5, eval_set=eval_set), bool)
