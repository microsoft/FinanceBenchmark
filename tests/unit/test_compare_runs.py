import json
from contextlib import closing

import pytest

from scripts.analysis.compare_runs import _resolve_run
from scripts.tracking import runs
from scripts.tracking.db import init_db


@pytest.fixture
def repeated_evaluations(tmp_path, monkeypatch):
    """Register two evaluations of the same inference file in timestamp order."""
    db_path = tmp_path / "runs.db"
    monkeypatch.setattr(runs, "_DEFAULT_DB", db_path)
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps([{"question": "Revenue?", "plugin": "erp_qa"}]))
    with closing(init_db(db_path)) as conn:
        for day, slug, score in [(1, "first", 0.0), (2, "latest", 1.0)]:
            evaluation = tmp_path / f"{slug}.json"
            evaluation.write_text(json.dumps([{"question": "Revenue?", "overall_score": score}]))
            conn.execute(
                "INSERT INTO runs (provider, inf_run_id, eval_run_id, timestamp, inference_file, eval_file) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("openai", "shared", slug, f"2026-01-0{day}", str(answers), str(evaluation)),
            )
        conn.commit()


@pytest.mark.parametrize(
    "eval_slug, expected_id, expected_score",
    [(None, "latest", 1.0), ("first", "first", 0.0)],
)
def test_resolve_provider_selects_one_evaluation(repeated_evaluations, eval_slug, expected_id, expected_score):
    df, info = _resolve_run("openai", None, eval_slug)

    assert df["overall_score"].tolist() == [expected_score]
    assert df["eval_run_id"].tolist() == [expected_id]
    assert info["eval_run_id"] == expected_id


def test_missing_eval_slug_does_not_fall_back_to_latest(repeated_evaluations):
    assert _resolve_run("openai", None, "unknown") is None


def test_pinned_pair_still_accepts_a_custom_provider_label(repeated_evaluations):
    df, info = _resolve_run("custom-label", "shared", "first")

    assert df["overall_score"].tolist() == [0.0]
    assert info["eval_run_id"] == "first"
