"""Pipeline-level evaluation: the RAG triad on the full CRAG graph.

Each query runs through the real pipeline (retrieve -> grade -> refine/web
search -> generate), then three reference-free metrics score the edges of the
triad:

    query --(Contextual Relevancy)--> final context
    final context --(Faithfulness)--> answer
    answer --(Answer Relevancy)--> query

Scores are also broken down by CRAG route (correct / ambiguous / incorrect),
so you can see whether the web-search fallback helps or hurts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent.parent
DEFAULT_DATASET = EVALS_DIR / "pipeline_dataset.jsonl"
DEFAULT_OUTPUT = EVALS_DIR / "deepeval_rag_triad_report.json"

# Allow `python deepeval_rag_triad_benchmark.py` from any directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from evaluation.deepeval_retrieval_benchmark import GroqDeepEvalJudge
from pipeline.evals.eval_common import (
    collect_cases,
    count_metric_errors,
    judge_summary,
    load_jsonl,
    print_summary,
    run_deepeval,
    run_pipeline_traced,
    summarize_metrics,
    write_report,
)

METRIC_CHOICES = ("contextual_relevancy", "faithfulness", "answer_relevancy")


def build_metrics(names, judge, include_reason: bool) -> list:
    metric_classes = {
        "contextual_relevancy": ContextualRelevancyMetric,
        "faithfulness": FaithfulnessMetric,
        "answer_relevancy": AnswerRelevancyMetric,
    }
    return [
        metric_classes[name](
            threshold=0.7,
            model=judge,
            include_reason=include_reason,
            async_mode=False,
        )
        for name in names
    ]


def run(
    dataset_path: str | Path,
    model_name: str | None = None,
    metric_names: tuple[str, ...] = METRIC_CHOICES,
    include_reason: bool = True,
) -> dict:
    from core.config import GENERATOR_MODEL, OFFLINE_EVALUATOR_MODEL

    cases = load_jsonl(dataset_path)
    judge = GroqDeepEvalJudge(model_name or OFFLINE_EVALUATOR_MODEL)
    test_cases = []
    pipeline_errors = []

    for number, case in enumerate(cases, start=1):
        print(f"Running pipeline {number}/{len(cases)}: {case['query']}")
        run_info = run_pipeline_traced(case["query"])
        if run_info["error"]:
            pipeline_errors.append({"query": case["query"], "error": run_info["error"]})
            continue
        test_cases.append(
            LLMTestCase(
                input=case["query"],
                actual_output=run_info["answer"],
                retrieval_context=run_info["context"] or ["No relevant information found."],
                metadata={
                    "route": run_info["classification"],
                    "web_search_used": run_info["web_search_used"],
                    "rewritten_query": run_info["rewritten_query"],
                    "sources": run_info["sources"],
                    "context": run_info["context"],
                    "latency_seconds": run_info["latency_seconds"],
                },
            )
        )

    report_cases = []
    if test_cases:
        result = run_deepeval(
            test_cases,
            build_metrics(metric_names, judge, include_reason),
            {
                "pipeline": "crag-langgraph",
                "generator_model": GENERATOR_MODEL,
                "judge_model": judge.get_model_name(),
                "golden_set": str(dataset_path),
            },
        )
        report_cases = collect_cases(result, test_cases)

    routes: dict[str, list[dict]] = {}
    for case in report_cases:
        routes.setdefault(str(case["route"]), []).append(case)

    return {
        "queries_evaluated": len(test_cases),
        "generator_model": GENERATOR_MODEL,
        "metric_errors": count_metric_errors(report_cases),
        "metrics": summarize_metrics(report_cases),
        "metrics_by_route": {
            route: {"queries": len(route_cases), **summarize_metrics(route_cases)}
            for route, route_cases in routes.items()
        },
        "pipeline_errors": pipeline_errors,
        "judge": judge_summary(judge),
        "cases": report_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the full CRAG pipeline with the RAG triad."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--metrics", nargs="+", choices=METRIC_CHOICES, default=list(METRIC_CHOICES)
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
        model_name=args.model,
        metric_names=tuple(args.metrics),
        include_reason=not args.skip_reasons,
    )
    print(f"Queries evaluated: {report['queries_evaluated']}")
    print_summary(report)
    for route, values in report["metrics_by_route"].items():
        print(f"route={route}: {values}")
    write_report(report, args.output)


if __name__ == "__main__":
    main()
