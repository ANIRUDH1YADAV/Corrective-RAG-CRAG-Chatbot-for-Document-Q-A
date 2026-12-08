"""Offline generator evaluation using DeepEval answer metrics.

This evaluates generation/generator.py in isolation: each query is answered
from a fixed context (from the dataset, or the top-k Pinecone chunks), then
judged for faithfulness, answer relevancy, and correctness. It does not run the
runtime CRAG grader, query rewriting, or web fallback.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent.parent
DEFAULT_DATASET = EVALS_DIR / "generation_dataset.jsonl"
DEFAULT_OUTPUT = EVALS_DIR / "deepeval_generation_report.json"

# Allow `python deepeval_generation_benchmark.py` from any directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import groq
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evaluation.deepeval_retrieval_benchmark import (
    MAX_RATE_LIMIT_WAIT_SECONDS,
    GroqDeepEvalJudge,
    _metric_data_to_dict,
    _retry_after_seconds,
)

# Must match the pipeline's separator in pipeline/graph.py build_final_context.
CONTEXT_SEPARATOR = "\n\n---\n\n"
METRIC_CHOICES = ("faithfulness", "answer_relevancy", "correctness")
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def load_cases(dataset_path: str | Path) -> list[dict]:
    """Load JSONL cases with query, ideal_answer, and optional context."""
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
            context = case.get("context")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(
                    f"Line {line_number} must contain a non-empty 'query'."
                )
            if not isinstance(ideal_answer, str) or not ideal_answer.strip():
                raise ValueError(
                    f"Line {line_number} must contain a non-empty "
                    "'ideal_answer'."
                )
            if isinstance(context, str):
                context = [context]
            if context is not None and (
                not isinstance(context, list)
                or not all(isinstance(piece, str) for piece in context)
            ):
                raise ValueError(
                    f"Line {line_number}: 'context' must be a string or a "
                    "list of strings."
                )
            cases.append(
                {"query": query, "ideal_answer": ideal_answer, "context": context}
            )

    if not cases:
        raise ValueError(f"No benchmark cases found in {path}.")
    return cases


def strip_thinking(answer: str) -> str:
    """Drop the generator's <think> reasoning, as the UI does before display."""
    answer = THINK_PATTERN.sub("", answer)
    # An unclosed <think> (truncated output) leaves only reasoning behind.
    return answer.split("<think>")[0].strip()


def generate_with_retry(query: str, context: str, max_attempts: int = 5) -> str:
    """Call the real generator, retrying transient Groq errors."""
    from generation.generator import generate_answer

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return "".join(generate_answer(query, context))
        except groq.RateLimitError as error:
            wait = _retry_after_seconds(error) or 2**attempt
            if wait > MAX_RATE_LIMIT_WAIT_SECONDS:
                raise RuntimeError(
                    f"Groq quota exhausted for the generator "
                    f"(retry in ~{wait / 60:.0f} min). Details: {error}"
                ) from error
            last_error = error
            time.sleep(wait + 1)
        except (
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.InternalServerError,
        ) as error:
            last_error = error
            time.sleep(2**attempt)

    raise RuntimeError(
        f"Generator failed after {max_attempts} attempts: {last_error}"
    ) from last_error


def build_metrics(
    names: tuple[str, ...], judge: GroqDeepEvalJudge, include_reason: bool
) -> list:
    metrics = []
    if "faithfulness" in names:
        metrics.append(
            FaithfulnessMetric(
                threshold=0.7,
                model=judge,
                include_reason=include_reason,
                async_mode=False,
            )
        )
    if "answer_relevancy" in names:
        metrics.append(
            AnswerRelevancyMetric(
                threshold=0.7,
                model=judge,
                include_reason=include_reason,
                async_mode=False,
            )
        )
    if "correctness" in names:
        metrics.append(
            GEval(
                name="Correctness",
                evaluation_steps=[
                    "Check whether the facts in 'actual output' contradict "
                    "any facts in 'expected output'.",
                    "Penalize omission of key facts from 'expected output'.",
                    "Ignore quoted citations, wording, and extra detail that "
                    "does not contradict 'expected output'.",
                    "If 'expected output' says there is not enough "
                    "information, 'actual output' must also decline to answer.",
                ],
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                ],
                model=judge,
                threshold=0.7,
                async_mode=False,
            )
        )
    return metrics


def _summary_key(metric_name: str) -> str | None:
    name = metric_name.lower()
    if "faithfulness" in name:
        return "faithfulness"
    if "relevancy" in name:
        return "answer_relevancy"
    if "correctness" in name:
        return "correctness"
    return None


def _result_report(result, test_cases: list[LLMTestCase]) -> dict:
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
                "expected_output": test_case.expected_output,
                "actual_output": test_case.actual_output,
                "context_source": test_case.metadata["context_source"],
                "retrieved_chunk_ids": test_case.metadata["retrieved_chunk_ids"],
                "metrics": metrics,
            }
        )
    report_cases.sort(key=lambda case: case["query"])

    scores: dict[str, list[float]] = {}
    for case in report_cases:
        for metric in case["metrics"]:
            key = _summary_key(metric["metric"])
            if key and metric["score"] is not None:
                scores.setdefault(key, []).append(metric["score"])

    return {
        "queries_evaluated": len(test_cases),
        "metric_errors": errors,
        "metrics": {
            key: round(sum(values) / len(values), 6)
            for key, values in scores.items()
        },
        "cases": report_cases,
    }


def run(
    dataset_path: str | Path,
    top_k: int | None = None,
    model_name: str | None = None,
    metric_names: tuple[str, ...] = METRIC_CHOICES,
    include_reason: bool = True,
) -> dict:
    """Generate answers for each case and score them with DeepEval."""
    from core.config import GENERATOR_MODEL, OFFLINE_EVALUATOR_MODEL, TOP_K_DOCUMENTS

    top_k = top_k or TOP_K_DOCUMENTS
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    cases = load_cases(dataset_path)
    judge = GroqDeepEvalJudge(model_name or OFFLINE_EVALUATOR_MODEL)
    test_cases = []

    for number, case in enumerate(cases, start=1):
        print(f"Generating answer {number}/{len(cases)}: {case['query']}")
        if case["context"] is not None:
            context_pieces = case["context"]
            chunk_ids = []
            context_source = "dataset"
        else:
            from indexing.vector_store import retrieve_chunks

            chunks = retrieve_chunks(case["query"], top_k=top_k)
            context_pieces = [chunk.get("text", "") for chunk in chunks]
            chunk_ids = [chunk.get("id") for chunk in chunks]
            context_source = "pinecone"

        final_context = (
            CONTEXT_SEPARATOR.join(context_pieces)
            if context_pieces
            else "No relevant information found."
        )
        answer = strip_thinking(generate_with_retry(case["query"], final_context))
        test_cases.append(
            LLMTestCase(
                input=case["query"],
                actual_output=answer,
                expected_output=case["ideal_answer"],
                retrieval_context=context_pieces or [final_context],
                metadata={
                    "context_source": context_source,
                    "retrieved_chunk_ids": chunk_ids,
                },
            )
        )

    result = evaluate(
        test_cases=test_cases,
        metrics=build_metrics(metric_names, judge, include_reason),
        hyperparameters={
            "generator_model": GENERATOR_MODEL,
            "judge_model": judge.get_model_name(),
            "top_k": str(top_k),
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
    report = _result_report(result, test_cases)
    report["generator_model"] = GENERATOR_MODEL
    report["judge"] = {
        "model": judge.get_model_name(),
        "calls": judge.calls,
        "total_tokens": judge.total_tokens,
        "quota_error": judge.quota_error,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the answer generator with DeepEval metrics."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--top-k",
        type=int,
        help="Pinecone chunks used as context when a case has no 'context' "
        "(default: TOP_K_DOCUMENTS).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_CHOICES,
        default=list(METRIC_CHOICES),
    )
    parser.add_argument("--model", help="Groq judge model override.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--skip-reasons",
        action="store_true",
        help="Skip the judge's explanation calls (saves Groq tokens).",
    )
    args = parser.parse_args()

    report = run(
        args.dataset,
        top_k=args.top_k,
        model_name=args.model,
        metric_names=tuple(args.metrics),
        include_reason=not args.skip_reasons,
    )
    print(f"Queries evaluated: {report['queries_evaluated']}")
    for name, score in report["metrics"].items():
        print(f"{name}: {score}")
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
