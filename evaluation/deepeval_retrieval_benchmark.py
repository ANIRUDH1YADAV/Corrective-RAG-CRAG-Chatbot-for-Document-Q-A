"""Offline retriever evaluation using DeepEval contextual metrics.

This evaluates retrieved context only. It does not execute the runtime CRAG
grader, web fallback, or final answer generation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import groq
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from pydantic import ValidationError

EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parent
DEFAULT_DATASET = EVALUATION_DIR / "llm_retrieval_dataset.jsonl"
DEFAULT_OUTPUT = EVALUATION_DIR / "deepeval_retrieval_report.json"

# Allow `python deepeval_retrieval_benchmark.py` from any directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Rate-limit waits longer than this mean a daily quota is exhausted, so
# retrying inside this run is pointless.
MAX_RATE_LIMIT_WAIT_SECONDS = 120


class JudgeQuotaExhausted(RuntimeError):
    """Raised when Groq's daily request/token quota for the judge is used up."""


def _retry_after_seconds(error: groq.APIStatusError) -> float | None:
    header = error.response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    # Fall back to Groq's message, e.g. "Please try again in 2m52.368s".
    match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)?s?", str(error))
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0)


class GroqDeepEvalJudge(DeepEvalBaseLLM):
    """Adapt the project's existing Groq client to DeepEval's model API."""

    def __init__(self, model_name: str, max_attempts: int = 5):
        self.model_name = model_name
        self.max_attempts = max_attempts
        self.total_tokens = 0
        self.calls = 0
        self.quota_error: str | None = None

    def load_model(self):
        from core.groq_client import get_groq_client

        return get_groq_client()

    def _create(self, prompt: str):
        extra = {}
        if "gpt-oss" in self.model_name:
            # Reasoning tokens count against max_tokens and the daily token
            # quota; low effort is plenty for yes/no verdicts.
            extra["reasoning_effort"] = "low"
        return self.load_model().chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=4096,
            response_format={"type": "json_object"},
            **extra,
        )

    def generate(self, prompt: str, schema=None):
        if self.quota_error:
            raise JudgeQuotaExhausted(self.quota_error)

        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self._create(prompt)
                self.calls += 1
                if response.usage:
                    self.total_tokens += response.usage.total_tokens
                content = response.choices[0].message.content or ""
                if response.choices[0].finish_reason == "length":
                    raise ValueError("Judge response was truncated (max_tokens).")
                # Return a validated schema instance so DeepEval doesn't have
                # to re-parse loosely formatted JSON (e.g. "Yes" vs "yes").
                return schema.model_validate_json(content) if schema else content
            except groq.RateLimitError as error:
                wait = _retry_after_seconds(error) or 2**attempt
                if wait > MAX_RATE_LIMIT_WAIT_SECONDS:
                    self.quota_error = (
                        f"Groq quota exhausted for judge '{self.model_name}' "
                        f"(retry in ~{wait / 60:.0f} min). Wait, or pass "
                        f"--model with a different Groq model. Details: {error}"
                    )
                    raise JudgeQuotaExhausted(self.quota_error) from error
                last_error = error
                time.sleep(wait + 1)
            except groq.BadRequestError as error:
                # Groq rejects json_object outputs that aren't valid JSON.
                if "json_validate_failed" not in str(error):
                    raise
                last_error = error
            except (ValidationError, ValueError) as error:
                last_error = error
            except (
                groq.APIConnectionError,
                groq.APITimeoutError,
                groq.InternalServerError,
            ) as error:
                last_error = error
                time.sleep(2**attempt)

        raise RuntimeError(
            f"Judge failed after {self.max_attempts} attempts: {last_error}"
        ) from last_error

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return self.model_name


def load_cases(dataset_path: str | Path) -> list[dict]:
    """Load JSONL cases containing query and ideal_answer fields."""
    cases = []
    path = Path(dataset_path)

    with path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            query = case.get("query")
            ideal_answer = case.get("ideal_answer")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(
                    f"Line {line_number} must contain a non-empty 'query'."
                )
            if not isinstance(ideal_answer, str) or not ideal_answer.strip():
                raise ValueError(
                    f"Line {line_number} must contain a non-empty "
                    "'ideal_answer'."
                )
            cases.append({"query": query, "ideal_answer": ideal_answer})

    if not cases:
        raise ValueError(f"No benchmark cases found in {path}.")
    return cases


def _test_case(case: dict, chunks: list[dict], k: int) -> LLMTestCase:
    retrieval_context = [chunk.get("text", "") for chunk in chunks[:k]]
    return LLMTestCase(
        input=case["query"],
        expected_output=case["ideal_answer"],
        retrieval_context=retrieval_context,
        actual_output="Retrieval-only evaluation; answer generation was skipped.",
        metadata={"k": k, "retrieved_chunk_ids": [chunk.get("id") for chunk in chunks[:k]]},
    )


def _metric_data_to_dict(metric_data) -> dict:
    return {
        "metric": getattr(metric_data, "name", "unknown"),
        "score": getattr(metric_data, "score", None),
        "reason": getattr(metric_data, "reason", None),
        "success": getattr(metric_data, "success", None),
        "error": getattr(metric_data, "error", None),
    }


def _result_report(result, test_cases: list[LLMTestCase], ks: tuple[int, ...]) -> dict:
    """Convert DeepEval's result object into a stable JSON report."""
    report_cases = []
    errors = 0
    for position, test_result in enumerate(getattr(result, "test_results", [])):
        # DeepEval doesn't guarantee result order, so map back via its index.
        index = getattr(test_result, "index", None)
        test_case = test_cases[index if index is not None else position]
        metric_data = getattr(test_result, "metrics_data", None) or []
        metrics = [_metric_data_to_dict(item) for item in metric_data]
        errors += sum(1 for metric in metrics if metric["error"])
        report_cases.append(
            {
                "query": test_case.input,
                "k": test_case.metadata["k"],
                "retrieved_chunk_ids": test_case.metadata["retrieved_chunk_ids"],
                "metrics": metrics,
            }
        )
    report_cases.sort(key=lambda case: (case["k"], case["query"]))

    summary = {str(k): {"contextual_recall": [], "contextual_precision": []} for k in ks}
    for case in report_cases:
        for metric in case["metrics"]:
            metric_name = metric["metric"].lower()
            if "recall" in metric_name:
                key = "contextual_recall"
            elif "precision" in metric_name:
                key = "contextual_precision"
            else:
                continue
            summary[str(case["k"])][key].append(metric["score"])

    for values in summary.values():
        for metric_name, scores in values.items():
            valid_scores = [score for score in scores if score is not None]
            values[metric_name] = (
                round(sum(valid_scores) / len(valid_scores), 6)
                if valid_scores
                else None
            )

    return {
        "queries_evaluated": len(test_cases) // len(ks),
        "metric_errors": errors,
        "metrics_by_k": summary,
        "cases": report_cases,
    }


def run(
    dataset_path: str | Path,
    ks: tuple[int, ...] = (1, 3, 5),
    model_name: str | None = None,
    include_reason: bool = True,
) -> dict:
    """Run DeepEval contextual precision and recall on Pinecone retrieval."""
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All k values must be positive integers.")

    from core.config import OFFLINE_EVALUATOR_MODEL
    from indexing.vector_store import retrieve_chunks

    ks = tuple(sorted(set(ks)))
    cases = load_cases(dataset_path)
    judge = GroqDeepEvalJudge(model_name or OFFLINE_EVALUATOR_MODEL)
    test_cases = []

    for case in cases:
        chunks = retrieve_chunks(case["query"], top_k=max(ks))
        test_cases.extend(_test_case(case, chunks, k) for k in ks)

    metrics = [
        ContextualRecallMetric(
            threshold=0.7,
            model=judge,
            include_reason=include_reason,
            async_mode=False,
        ),
        ContextualPrecisionMetric(
            threshold=0.7,
            model=judge,
            include_reason=include_reason,
            async_mode=False,
        ),
    ]
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "pinecone",
            "top_k_values": str(list(ks)),
            "judge_model": judge.get_model_name(),
            "golden_set": str(dataset_path),
        },
        # Metric-level async_mode is ignored by evaluate(); without this it
        # fires every test case at Groq concurrently and trips rate limits.
        async_config=AsyncConfig(run_async=False),
        # Keep partial results if a single case fails; errors are reported.
        error_config=ErrorConfig(ignore_errors=True),
        display_config=DisplayConfig(
            print_results=True,
            inspect_after_run=False,
        ),
    )
    report = _result_report(result, test_cases, ks)
    report["judge"] = {
        "model": judge.get_model_name(),
        "calls": judge.calls,
        "total_tokens": judge.total_tokens,
        "quota_error": judge.quota_error,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Pinecone retrieval with DeepEval contextual metrics."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--model")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--skip-reasons",
        action="store_true",
        help="Skip the judge's explanation calls (halves Groq token usage).",
    )
    args = parser.parse_args()

    report = run(
        args.dataset,
        tuple(args.ks),
        args.model,
        include_reason=not args.skip_reasons,
    )
    print(f"Queries evaluated: {report['queries_evaluated']}")
    for k, metrics in report["metrics_by_k"].items():
        print(
            f"@{k}: ContextualRecall={metrics['contextual_recall']}, "
            f"ContextualPrecision={metrics['contextual_precision']}"
        )
    judge = report["judge"]
    print(f"Judge calls: {judge['calls']}, tokens used: {judge['total_tokens']}")
    if report["metric_errors"]:
        print(
            f"WARNING: {report['metric_errors']} metric evaluation(s) failed "
            "and are excluded from the averages; see 'error' in the report."
        )
    if judge["quota_error"]:
        print(f"WARNING: {judge['quota_error']}")

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report written to: {output_path}")


if __name__ == "__main__":
    main()