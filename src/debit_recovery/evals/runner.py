"""Run the suites with the configured models and write a JSON + Markdown report.

Each run uses a fresh synthetic database (seed 42) in a temporary folder, so the
post-call suite never writes to ``data/debit_recovery.db`` and every run starts from
the same data. Dates are pinned to the seed's reference date.
"""

import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver

from debit_recovery.bootstrap import open_policy_retriever
from debit_recovery.config import Settings
from debit_recovery.context import AppContext
from debit_recovery.db.seed import REFERENCE_DATE, seed_database
from debit_recovery.evals import suites
from debit_recovery.evals.datasets import (
    EVALS_DIR,
    AssistantCase,
    PolicyCase,
    RouterCase,
    load_cases,
)
from debit_recovery.evals.usage import Usage, summarize, track_usage
from debit_recovery.graphs.assistant import build_assistant_graph
from debit_recovery.graphs.assistant.nodes import AssistantNodes
from debit_recovery.graphs.assistant.prompts import PROMPT_VERSION
from debit_recovery.llm import embeddings_signature, get_chat_model, get_embeddings
from debit_recovery.postcall.graph import build_postcall_graph
from debit_recovery.postcall.samples import load_calls, load_expected
from debit_recovery.rag import PolicyRetriever

SuiteName = Literal["router", "policy", "assistant", "postcall"]
SUITES: tuple[SuiteName, ...] = ("router", "policy", "assistant", "postcall")
TRANSCRIPTS_DIR = Path("data/transcripts")
# Upper bound of model requests per case, to show the cost before a real run.
MAX_REQUESTS_PER_CASE: dict[SuiteName, int] = {
    "router": 1, "policy": 1, "assistant": 3, "postcall": 2,
}  # fmt: skip


@dataclass
class SuiteResult:
    name: str
    metrics: dict[str, Any]
    cases: list[dict[str, Any]]
    usage: Usage
    seconds: float


@dataclass
class EvalRun:
    started_at: str
    model: str
    provider: str | None
    embeddings: str
    prompt_version: str
    commit: str | None
    as_of: str
    requests_per_minute: float | None
    suites: list[SuiteResult] = field(default_factory=list)

    @property
    def usage(self) -> Usage:
        total = Usage(0, 0, 0)
        for suite in self.suites:
            total = total + suite.usage
        return total


def _commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607 (git from PATH)
            capture_output=True, text=True, check=True, timeout=10,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


@dataclass(frozen=True)
class Plan:
    """What a run will do: the cases per suite and the most requests it can make."""

    cases: dict[SuiteName, list[Any]]

    @property
    def max_requests(self) -> int:
        return sum(MAX_REQUESTS_PER_CASE[name] * len(c) for name, c in self.cases.items())


def plan(selected: tuple[SuiteName, ...], limit: int | None = None) -> Plan:
    loaders: dict[SuiteName, Callable[[], list[Any]]] = {
        "router": lambda: load_cases(EVALS_DIR / "router.jsonl", RouterCase),
        "policy": lambda: load_cases(EVALS_DIR / "policy.jsonl", PolicyCase),
        "assistant": lambda: load_cases(EVALS_DIR / "assistant.jsonl", AssistantCase),
        "postcall": lambda: load_calls(TRANSCRIPTS_DIR / "calls.jsonl"),
    }
    return Plan({name: loaders[name]()[:limit] for name in selected})


def run_evals(settings: Settings, run_plan: Plan) -> EvalRun:
    llm = get_chat_model(settings)
    retriever = open_policy_retriever(settings)  # with the configured threshold
    raw_retriever = PolicyRetriever.open(  # same index, no threshold: for diagnostics
        settings.chroma_dir,
        get_embeddings(settings),
        embeddings_signature(settings),
        top_k=settings.rag_top_k,
        min_relevance=0.0,
    )
    nodes = AssistantNodes(llm, retriever)
    run = EvalRun(
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model="demo" if settings.demo_mode else str(settings.llm_model),
        provider=None if settings.demo_mode else settings.llm_provider,
        embeddings=embeddings_signature(settings),
        prompt_version=PROMPT_VERSION,
        commit=_commit(),
        as_of=REFERENCE_DATE.isoformat(),
        requests_per_minute=None if settings.demo_mode else settings.llm_requests_per_minute,
    )
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval.db"
        seed_database(db_path)
        context = AppContext(db_path=db_path, as_of=REFERENCE_DATE)
        jobs: dict[SuiteName, Callable[[list[Any]], suites.SuiteOutput]] = {
            "router": lambda cases: suites.run_router(nodes, cases),
            "policy": lambda cases: suites.run_policy(
                nodes, raw_retriever, retriever.min_relevance, cases
            ),
            "assistant": lambda cases: suites.run_assistant(
                build_assistant_graph(llm, retriever, checkpointer=InMemorySaver()),
                context,
                cases,
            ),
            "postcall": lambda cases: suites.run_postcall(
                build_postcall_graph(llm),
                context,
                cases,
                {e.external_call_id: e for e in load_expected(TRANSCRIPTS_DIR / "expected.jsonl")},
            ),
        }
        for name, cases in run_plan.cases.items():
            started = time.perf_counter()
            with track_usage() as counter:
                metrics, rows = jobs[name](cases)
            run.suites.append(
                SuiteResult(name, metrics, rows, summarize(counter), time.perf_counter() - started)
            )
    return run


# ----------------------------------------------------------------------------- report
def _fmt(value: Any) -> str:
    if isinstance(value, dict) and {"correct", "total"} <= value.keys():
        rate = f" ({value['rate']:.0%})" if value["rate"] is not None else ""
        return f"{value['correct']}/{value['total']}{rate}"
    return str(value)


def to_markdown(run: EvalRun) -> str:
    demo = run.model == "demo"
    lines = [
        f"# Evaluation run {run.started_at}",
        "",
        f"- Model: `{run.model}`" + (f" ({run.provider})" if run.provider else ""),
        f"- Embeddings: `{run.embeddings}`",
        f"- Prompts: `{run.prompt_version}` · commit `{run.commit}` · data as of {run.as_of}",
        f"- Requests: {run.usage.requests} · tokens in/out: "
        f"{run.usage.input_tokens:,} / {run.usage.output_tokens:,}",
    ]
    if demo:
        lines += ["", "> Demo model (keyword rules written for these cases): this run only "
                  "shows that the harness works. It is NOT a quality measure."]  # fmt: skip
    for suite in run.suites:
        lines += ["", f"## {suite.name}", "", "| Metric | Result |", "|---|---|"]
        for key, value in suite.metrics.items():
            if key == "threshold":
                suggested = value["suggested"]
                lines.append(f"| threshold (current) | {value['current']} → gate "
                             f"{_fmt(value['current_gate_accuracy'])} |")  # fmt: skip
                lines.append(f"| threshold (suggested, indicative) | {suggested['threshold']} "
                             f"→ gate {_fmt(suggested['gate_accuracy'])} |")  # fmt: skip
            else:
                lines.append(f"| {key} | {_fmt(value)} |")
        errors = sum(1 for case in suite.cases if case.get("error"))
        lines.append(f"| cases lost to errors (counted as wrong) | {errors} |")
        lines.append(
            f"| requests · tokens in/out · time | {suite.usage.requests} · "
            f"{suite.usage.input_tokens:,} / {suite.usage.output_tokens:,} · "
            f"{suite.seconds:.0f} s |"
        )
        failures = [c for c in suite.cases if not c.get("ok")]
        if failures:
            lines += ["", "<details><summary>Failed cases</summary>", ""]
            for case in failures:
                what = case.get("question") or case.get("call")
                lines.append(
                    f"- {what}: expected `{case['expected']}`, got `{case['got']}`"
                    + (f" (error: {case['error']})" if case.get("error") else "")
                )
            lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def write_report(run: EvalRun, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = run.started_at.replace(":", "").replace("-", "")[:15]
    stem = f"{stamp}-{run.model}"
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    payload = {**asdict(run), "usage": asdict(run.usage)}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(text, encoding="utf-8")
    md_path.write_text(to_markdown(run), encoding="utf-8")
    return json_path, md_path
