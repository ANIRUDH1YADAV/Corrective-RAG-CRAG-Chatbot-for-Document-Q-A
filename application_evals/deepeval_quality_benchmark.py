"""Application-level quality evaluation: is the final answer right and usable?

Judges what the user actually sees from the full pipeline against the golden
ideal answers:

- Correctness (G-Eval): matches the ideal answer, including refusals.
- Completeness (G-Eval): covers every key point of the ideal answer.
- Style (G-Eval): clear, direct, well-structured, no leaked reasoning.
- Citation Quality (G-Eval): quotes supporting sentences from the context, as
  GENERATE_PROMPT requires.
- Refusal accuracy (no LLM): refuses unanswerable questions and answers the
  answerable ones.

Pass --pipeline-report with a RAG triad report to reuse its answers instead of
running the pipeline again (saves Groq quota).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent
DEFAULT_DATASET = EVALS_DIR / "quality_dataset.jsonl"
DEFAULT_OUTPUT = EVALS_DIR / "deepeval_quality_report.json"

# Allow `python deepeval_quality_benchmark.py` from any directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evaluation.deepeval_retrieval_benchmark import GroqDeepEvalJudge
from generation.evals.deepeval_generation_benchmark import (
    build_metrics as build_generation_metrics,
)
from pipeline.evals.eval_common import (
    collect_cases,
    count_metric_errors,
    is_refusal,
    judge_summary,
    load_jsonl,
    print_summary,
    run_deepeval,
    run_pipeline_traced,
    summarize_metrics,
    write_report,
)

METRIC_CHOICES = ("correctness", "completeness", "style", "citation_quality")


def build_metrics(names, judge, include_reason: bool) -> list:
    metrics = []
    if "correctness" in names:
        metrics.extend(build_generation_metrics(("correctness",), judge, include_reason))
    if "completeness" in names:
        metrics.append(
            GEval(
                name="Completeness",
                evaluation_steps=[
                    "List the distinct key points in 'expected output'.",
                    "For each key point, check whether 'actual output' covers "
                    "it; paraphrases count, wrong facts do not.",
                    "Score is the fraction of key points covered. Do not "
                    "penalize extra correct detail or citations.",
                    "If 'expected output' is a refusal, a refusal in 'actual "
                    "output' is fully complete.",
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
    if "style" in names:
        metrics.append(
            GEval(
                name="Style",
                evaluation_steps=[
                    "Check that 'actual output' answers 'input' directly, "
                    "with the answer before the supporting citations.",
                    "Check that it is clear, concise and well organized, "
                    "without repetition or filler.",
                    "Check that the tone is neutral and professional.",
                    "Penalize leaked reasoning (e.g. <think> text or 'Let me "
                    "think'), broken formatting, or meta-talk about prompts.",
                    "Judge only presentation, not factual correctness.",
                ],
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                ],
                model=judge,
                threshold=0.7,
                async_mode=False,
            )
        )
    if "citation_quality" in names:
        metrics.append(
            GEval(
                name="Citation Quality",
                evaluation_steps=[
                    "If 'actual output' declines to answer for lack of "
                    "information, give full marks: no citations are needed.",
                    "Otherwise, check that 'actual output' quotes sentences "
                    "that support its answer.",
                    "Check that each quoted sentence appears (nearly) verbatim "
                    "in 'retrieval context'; penalize invented quotes.",
                    "Check that the quotes actually support the answer given.",
                ],
                evaluation_params=[
                    SingleTurnParams.ACTUAL_OUTPUT,
                    SingleTurnParams.RETRIEVAL_CONTEXT,
                ],
                model=judge,
                threshold=0.7,
                async_mode=False,
            )
        )
    return metrics


def refusal_accuracy(cases: list[dict]) -> dict:
    """Confusion counts for refusing vs answering, from the golden answers."""
    counts = {
        "correct_answers": 0,
        "correct_refusals": 0,
        "false_refusals": 0,
        "missed_refusals": 0,
    }
    for case in cases:
        should_refuse = is_refusal(case["ideal_answer"])
        did_refuse = is_refusal(case["answer"])
        if should_refuse and did_refuse:
            counts["correct_refusals"] += 1
        elif should_refuse:
            counts["missed_refusals"] += 1
        elif did_refuse:
            counts["false_refusals"] += 1
        else:
            counts["correct_answers"] += 1
    total = len(cases)
    correct = counts["correct_answers"] + counts["correct_refusals"]
    counts["accuracy"] = round(correct / total, 6) if total else None
    return counts


def _load_pipeline_report(path: str | Path | None) -> dict[str, dict]:
    if not path:
        return {}
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        case["query"]: {"answer": case["actual_output"], "context": case.get("context") or []}
        for case in report.get("cases", [])
    }


def run(
    dataset_path: str | Path,
    model_name: str | None = None,
    metric_names: tuple[str, ...] = METRIC_CHOICES,
    include_reason: bool = True,
    pipeline_report: str | Path | None = None,
) -> dict:
    from core.config import GENERATOR_MODEL, OFFLINE_EVALUATOR_MODEL

    cases = load_jsonl(dataset_path, required=("query", "ideal_answer"))
    reused = _load_pipeline_report(pipeline_report)
    judge = GroqDeepEvalJudge(model_name or OFFLINE_EVALUATOR_MODEL)
    answered = []
    pipeline_errors = []

    for number, case in enumerate(cases, start=1):
        if case["query"] in reused:
            run_info = reused[case["query"]]
            print(f"Reusing answer {number}/{len(cases)}: {case['query']}")
        else:
            print(f"Running pipeline {number}/{len(cases)}: {case['query']}")
            run_info = run_pipeline_traced(case["query"])
            if run_info["error"]:
                pipeline_errors.append({"query": case["query"], "error": run_info["error"]})
                continue
        answered.append(
            {
                "query": case["query"],
                "ideal_answer": case["ideal_answer"],
                "answer": run_info["answer"],
                "context": run_info["context"],
            }
        )

    test_cases = [
        LLMTestCase(
            input=item["query"],
            actual_output=item["answer"],
            expected_output=item["ideal_answer"],
            retrieval_context=item["context"] or ["No relevant information found."],
            metadata={"expected_output": item["ideal_answer"]},
        )
        for item in answered
    ]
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

    return {
        "queries_evaluated": len(test_cases),
        "generator_model": GENERATOR_MODEL,
        "metric_errors": count_metric_errors(report_cases),
        "metrics": summarize_metrics(report_cases),
        "refusal": refusal_accuracy(answered),
        "pipeline_errors": pipeline_errors,
        "judge": judge_summary(judge),
        "cases": report_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate end-to-end answer quality of the application."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--metrics", nargs="+", choices=METRIC_CHOICES, default=list(METRIC_CHOICES)
    )
    parser.add_argument(
        "--pipeline-report",
        help="RAG triad report whose answers are reused instead of re-running "
        "the pipeline, e.g. ../pipeline/evals/deepeval_rag_triad_report.json",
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
        pipeline_report=args.pipeline_report,
    )
    print(f"Queries evaluated: {report['queries_evaluated']}")
    print_summary(report)
    print(f"Refusal behaviour: {report['refusal']}")
    write_report(report, args.output)


if __name__ == "__main__":
    main()
