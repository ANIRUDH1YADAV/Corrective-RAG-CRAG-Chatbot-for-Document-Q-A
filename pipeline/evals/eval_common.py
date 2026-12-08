"""Shared helpers for the pipeline- and application-level evals.

Runs the real LangGraph pipeline end to end while recording per-node latency
and Groq usage, and turns DeepEval results into JSON-friendly reports.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.deepeval_retrieval_benchmark import _metric_data_to_dict
from generation.evals.deepeval_generation_benchmark import strip_thinking

# Must match the generator's refusal sentence in utils/prompts.py.
REFUSAL_MARKERS = ("don't have enough information", "don’t have enough information")


def is_refusal(answer: str) -> bool:
    return any(marker in answer.lower() for marker in REFUSAL_MARKERS)


def load_jsonl(path: str | Path, required: tuple[str, ...] = ("query",)) -> list[dict]:
    """Load JSONL rows, skipping blanks and '#' comments."""
    rows = []
    path = Path(path)
    with path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error
            for field in required:
                value = row.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Line {line_number} must contain a non-empty '{field}'."
                    )
            if isinstance(row.get("context"), str):
                row["context"] = [row["context"]]
            rows.append(row)

    if not rows:
        raise ValueError(f"No cases found in {path}.")
    return rows


class LLMUsageTracker:
    """Count Groq calls and tokens made through core.groq_client while active.

    Also records when the first streamed token arrives (only the answer
    generator streams), as perf_counter timestamps.
    """

    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.by_model: dict[str, dict[str, int]] = {}
        self.first_token_at: float | None = None
        self.first_answer_token_at: float | None = None

    def _add_usage(self, model: str, usage) -> None:
        if usage is None:
            return
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += getattr(usage, "total_tokens", 0) or 0
        tally = self.by_model.setdefault(
            model, {"prompt_tokens": 0, "completion_tokens": 0}
        )
        tally["prompt_tokens"] += prompt
        tally["completion_tokens"] += completion

    def _wrap_stream(self, model: str, stream):
        text = ""
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            content = (choices[0].delta.content or "") if choices else ""
            if content:
                now = time.perf_counter()
                text += content
                if self.first_token_at is None:
                    self.first_token_at = now
                # First token the user would see, i.e. after <think>...</think>.
                if self.first_answer_token_at is None and strip_thinking(text):
                    self.first_answer_token_at = now
            # Groq reports streamed usage on the final chunk under x_groq.
            usage = getattr(chunk, "usage", None) or getattr(
                getattr(chunk, "x_groq", None), "usage", None
            )
            self._add_usage(model, usage)
            yield chunk

    def __enter__(self):
        from core.groq_client import get_groq_client

        self._completions = get_groq_client().chat.completions
        original = self._completions.create

        def create(*args, **kwargs):
            self.calls += 1
            model = kwargs.get("model", "unknown")
            response = original(*args, **kwargs)
            if kwargs.get("stream"):
                return self._wrap_stream(model, response)
            self._add_usage(model, getattr(response, "usage", None))
            return response

        # Instance attribute shadows the class method until __exit__.
        self._completions.create = create
        return self

    def __exit__(self, *exc_info):
        del self._completions.create
        return False

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "by_model": self.by_model,
        }


def run_pipeline_traced(query: str) -> dict:
    """Run the full CRAG graph for one query and capture what happened."""
    from pipeline.graph import graph
    from pipeline.orchestrator import build_initial_state

    state = build_initial_state(query)
    node_latencies: dict[str, float] = {}
    error = None

    start = last = time.perf_counter()
    with LLMUsageTracker() as usage:
        try:
            # Nodes run sequentially, so the gap between updates is the
            # duration of the node that produced the update.
            for event in graph.stream(state, stream_mode="updates"):
                now = time.perf_counter()
                for node, update in event.items():
                    node_latencies[node] = node_latencies.get(node, 0.0) + now - last
                    if update:
                        state.update(update)
                last = now
        except Exception as exc:  # noqa: BLE001 - recorded as an ops error
            error = f"{type(exc).__name__}: {exc}"

    raw_answer = state.get("answer", "") or ""

    def since_start(timestamp: float | None) -> float | None:
        return round(timestamp - start, 4) if timestamp is not None else None

    return {
        "query": query,
        "answer": strip_thinking(raw_answer),
        "raw_answer": raw_answer,
        "context": list(state.get("context_pieces") or []),
        "sources": state.get("sources", []),
        "classification": state.get("classification"),
        "web_search_used": bool(state.get("web_search_used")),
        "rewritten_query": state.get("rewritten_query"),
        "latency_seconds": round(time.perf_counter() - start, 4),
        # Time to first token of the generator stream, from the request start.
        "ttft_seconds": since_start(usage.first_token_at),
        "ttft_answer_seconds": since_start(usage.first_answer_token_at),
        "node_latencies": {
            node: round(seconds, 4) for node, seconds in node_latencies.items()
        },
        "llm_usage": usage.as_dict(),
        "error": error,
    }


def collect_cases(result, test_cases) -> list[dict]:
    """Map DeepEval results back to test cases (order isn't guaranteed)."""
    cases = []
    for position, test_result in enumerate(getattr(result, "test_results", [])):
        index = getattr(test_result, "index", None)
        test_case = test_cases[index if index is not None else position]
        metric_data = getattr(test_result, "metrics_data", None) or []
        cases.append(
            {
                "query": test_case.input,
                "actual_output": test_case.actual_output,
                **(test_case.metadata or {}),
                "metrics": [_metric_data_to_dict(item) for item in metric_data],
            }
        )
    cases.sort(key=lambda case: case["query"])
    return cases


def summarize_metrics(cases: list[dict]) -> dict:
    """Average score and pass rate per metric name."""
    buckets: dict[str, dict[str, list]] = {}
    for case in cases:
        for metric in case["metrics"]:
            bucket = buckets.setdefault(metric["metric"], {"scores": [], "passes": []})
            if metric["score"] is not None:
                bucket["scores"].append(metric["score"])
            if metric["success"] is not None and not metric["error"]:
                bucket["passes"].append(bool(metric["success"]))

    return {
        name: {
            "average_score": (
                round(sum(b["scores"]) / len(b["scores"]), 6) if b["scores"] else None
            ),
            "pass_rate": (
                round(sum(b["passes"]) / len(b["passes"]), 6) if b["passes"] else None
            ),
        }
        for name, b in buckets.items()
    }


def count_metric_errors(cases: list[dict]) -> int:
    return sum(1 for case in cases for metric in case["metrics"] if metric["error"])


def run_deepeval(test_cases, metrics, hyperparameters: dict):
    """evaluate() with the sequential, error-tolerant settings Groq needs."""
    from deepeval import evaluate
    from deepeval.evaluate import AsyncConfig, DisplayConfig, ErrorConfig

    return evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters=hyperparameters,
        # Concurrent judge calls trip Groq rate limits.
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=True),
        display_config=DisplayConfig(print_results=True, inspect_after_run=False),
    )


def judge_summary(judge) -> dict:
    return {
        "model": judge.get_model_name(),
        "calls": judge.calls,
        "total_tokens": judge.total_tokens,
        "quota_error": judge.quota_error,
    }


def print_summary(report: dict) -> None:
    for name, values in report.get("metrics", {}).items():
        print(
            f"{name}: average={values['average_score']}, "
            f"pass_rate={values['pass_rate']}"
        )
    judge = report.get("judge")
    if judge:
        print(f"Judge calls: {judge['calls']}, tokens used: {judge['total_tokens']}")
        if judge["quota_error"]:
            print(f"WARNING: {judge['quota_error']}")
    if report.get("metric_errors"):
        print(
            f"WARNING: {report['metric_errors']} metric evaluation(s) failed "
            "and are excluded from the averages; see 'error' in the report."
        )
    if report.get("pipeline_errors"):
        print(
            f"WARNING: {len(report['pipeline_errors'])} pipeline run(s) failed "
            "and were not scored; see 'pipeline_errors' in the report."
        )


def write_report(report: dict, output: str | Path | None) -> None:
    if output:
        output_path = Path(output)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Report written to: {output_path}")
