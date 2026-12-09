"""Tests for the evaluation harness: threshold sweep, usage counting, the runner and
the real-model guard. Everything runs in demo mode or with a fake key: no network."""

import os
import subprocess
import sys
from pathlib import Path

from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from debit_recovery.config import Settings
from debit_recovery.evals.runner import plan, run_evals, to_markdown, write_report
from debit_recovery.evals.suites import ratio, sweep_threshold
from debit_recovery.evals.usage import Usage, summarize, track_usage

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- sweep
def test_ratio_handles_an_empty_suite() -> None:
    assert ratio(0, 0) == {"correct": 0, "total": 0, "rate": None}
    assert ratio(2, 3)["rate"] == 0.667


def test_sweep_finds_a_threshold_that_separates_the_cases() -> None:
    result = sweep_threshold(answerable_scores=[0.6, 0.7, 0.8], unanswerable_top=[0.2, 0.3])

    assert result["threshold"] == 0.45  # the middle of the gap, not the edge of a case
    assert result["gate_accuracy"] == ratio(5, 5)


def test_sweep_counts_a_missed_section_as_wrong_at_any_threshold() -> None:
    # None: the expected section was not retrieved at all.
    result = sweep_threshold(answerable_scores=[None, 0.7], unanswerable_top=[0.2])

    assert result["gate_accuracy"] == ratio(2, 3)


def test_sweep_without_any_scores_suggests_nothing() -> None:
    assert sweep_threshold(answerable_scores=[None], unanswerable_top=[]) == {
        "threshold": None,
        "gate_accuracy": ratio(0, 1),
    }


# ----------------------------------------------------------------------------- usage
def _fake_model() -> GenericFakeChatModel:
    reply = AIMessage(
        "hola",
        usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
        response_metadata={"model_name": "fake-model"},
    )
    return GenericFakeChatModel(messages=iter([reply, reply]))


def test_usage_is_counted_for_calls_nested_inside_other_runnables() -> None:
    model = _fake_model()
    chain = RunnableLambda(lambda text: model.invoke(text))  # like a graph node

    with track_usage() as counter:
        chain.invoke("hola")
        chain.invoke("otra vez")

    assert summarize(counter) == Usage(requests=2, input_tokens=20, output_tokens=6)


def test_usage_outside_the_block_is_not_counted() -> None:
    model = _fake_model()
    with track_usage() as counter:
        pass
    model.invoke("hola")

    assert summarize(counter) == Usage(0, 0, 0)


# ----------------------------------------------------------------------------- runner
def test_plan_limits_cases_and_estimates_requests() -> None:
    run_plan = plan(("router", "assistant"), limit=2)

    assert {name: len(cases) for name, cases in run_plan.cases.items()} == {
        "router": 2,
        "assistant": 2,
    }
    assert run_plan.max_requests == 2 * 1 + 2 * 3


def test_demo_run_covers_every_suite_and_writes_both_reports(
    settings: Settings, tmp_path: Path
) -> None:
    run = run_evals(settings, plan(("router", "policy", "assistant", "postcall"), limit=2))

    assert [s.name for s in run.suites] == ["router", "policy", "assistant", "postcall"]
    assert run.model == "demo"
    for suite in run.suites:
        assert len(suite.cases) == 2
        assert all(case["error"] is None for case in suite.cases)
    markdown = to_markdown(run)
    assert "NOT a quality measure" in markdown
    assert "| cases lost to errors (counted as wrong) | 0 |" in markdown

    json_path, md_path = write_report(run, tmp_path)
    assert json_path.exists()
    assert md_path.read_text(encoding="utf-8") == markdown


def test_postcall_suite_does_not_touch_the_app_database(settings: Settings) -> None:
    before = settings.database_path.stat().st_mtime_ns

    run_evals(settings, plan(("postcall",), limit=1))

    assert settings.database_path.stat().st_mtime_ns == before


def test_real_model_run_needs_confirmation(tmp_path: Path) -> None:
    env = {
        **os.environ, "DEMO_MODE": "false", "LLM_PROVIDER": "google_genai",
        "LLM_MODEL": "some-gemini-model", "EMBEDDINGS_MODEL": "some-embeddings",
        "GOOGLE_API_KEY": "test-not-a-real-key",  # pragma: allowlist secret
        "PYTHONIOENCODING": "utf-8",
    }  # fmt: skip
    result = subprocess.run(  # noqa: S603 (fixed arguments)
        [sys.executable, "scripts/run_evals.py", "--suite", "router", "--out", str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip

    assert result.returncode == 1
    assert "At most 24 model requests" in result.stdout
    assert "--yes" in result.stderr
    assert not any(tmp_path.iterdir())
