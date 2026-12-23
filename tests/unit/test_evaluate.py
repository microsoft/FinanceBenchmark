import json
from types import SimpleNamespace

import pytest

from scripts.evaluation import evaluate


@pytest.mark.parametrize("score", [None, 0.0, 0.25])
def test_filtered_rerun_matches_fresh_evaluation(monkeypatch, score):
    accuracy = {"tag": "accuracy", "assertions": [{"text": "Correct"}]}
    grounded = {"tag": "groundedness", "assertions": [{"text": "Supported"}]}
    scores = {"accuracy": 0.5, "groundedness": 1.0}

    def judge(_, **kwargs):
        value = scores[kwargs.get("tag", "groundedness")]
        return SimpleNamespace(assertion_scores=json.dumps([value])), {}

    monkeypatch.setattr(evaluate, "_lm_call", judge)

    def run(tags):
        return evaluate.evaluate_entry(
            "Q",
            "A",
            "finance_qa",
            tags,
            {"sources": {"doc": "source text"}},
            None,
            None,
        )

    previous = run([accuracy, grounded])
    assert previous["overall_score"] == 0.75
    scores["groundedness"] = score
    merged = evaluate._merge_tag_results(previous, run([grounded]))
    fresh = run([accuracy, grounded])
    for key in ("tag_scores", "assertion_scores", "overall_score"):
        assert merged[key] == fresh[key]


def test_only_score_becomes_null():
    previous = {"tag_scores": {"accuracy": 1.0}}
    result = {
        "tag_scores": {},
        "assertion_scores": {"accuracy": {"Correct": None}},
        "tag_reasoning": {},
    }
    merged = evaluate._merge_tag_results(previous, result)
    assert merged["tag_scores"] == {}
    assert merged["overall_score"] is None


def test_skipped_tag_keeps_its_score_and_usage_accumulates():
    previous = {"tag_scores": {"accuracy": 0.5}, "token_usage": {"total_tokens": 4}}
    result = {
        "tag_scores": {},
        "assertion_scores": {},
        "tag_reasoning": {},
        "token_usage": {"total_tokens": 3},
    }
    merged = evaluate._merge_tag_results(previous, result)
    assert merged["tag_scores"] == {"accuracy": 0.5}
    assert merged["token_usage"]["total_tokens"] == 7
