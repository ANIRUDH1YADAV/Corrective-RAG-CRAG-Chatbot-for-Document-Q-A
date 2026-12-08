"""Application-level operations evaluation: latency, cost, reliability.

No LLM judge: runs the full pipeline and measures how it behaves in
production terms, then checks the results against simple SLOs (guardrails:
reported, not a release gate).

- Latency: end-to-end p50 / p95 / max, average time per graph node, and
  TTFT (info): time until the generator streams its first token, plus the
  first token after the <think> block, which is what a user would see.
- Cost: Groq calls and tokens per query, and USD per query from
  model_prices.json (fill in your Groq prices).
- Reliability: success rate (no error and a non-empty answer), error rate,
  refusal rate, CRAG route mix, web fallback rate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent
DEFAULT_DATASET = EVALS_DIR / "quality_dataset.jsonl"
DEFAULT_PRICES = EVALS_DIR / "model_prices.json"
DEFAULT_OUTPUT = EVALS_DIR / "operations_report.json"

# Allow `python operations_benchmark.py` from any directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evals.eval_common import (
    is_refusal,
    load_jsonl,
    run_pipeline_traced,
    write_report,
)


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return round(ordered[rank - 1], 4)


def _average(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _rate(count: int, total: int) -> float | None:
    return round(count / total, 6) if total else None


def load_prices(path: str | Path | None) -> dict:
    """{model: {"input_per_million": usd, "output_per_million": usd}}."""
    if not path or not Path(path).exists():
        return {}
    prices = json.loads(Path(path).read_text(encoding="utf-8"))
    return {model: price for model, price in prices.items() if not model.startswith("_")}


def run_cost(by_model: dict, prices: dict) -> tuple[float | None, list[str]]:
    """USD for one run, or None if any model used has no price."""
    total = 0.0
    missing = []
    for model, tokens in by_model.items():
        price = prices.get(model) or {}
        input_price = price.get("input_per_million")
        output_price = price.get("output_per_million")
        if input_price is None or output_price is None:
            missing.append(model)
            continue
        total += (
            tokens["prompt_tokens"] * input_price
            + tokens["completion_tokens"] * output_price
        ) / 1_000_000
    return (None if missing else round(total, 8)), missing


def _latency_stats(values: list[float]) -> dict:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
        "mean": _average(values),
    }


def summarize_runs(runs: list[dict]) -> dict:
    ok = [run for run in runs if not run["error"]]
    succeeded = [run for run in ok if run["answer"].strip()]

    node_times: dict[str, list[float]] = {}
    for run in ok:
        for node, seconds in run["node_latencies"].items():
            node_times.setdefault(node, []).append(seconds)

    routes: dict[str, int] = {}
    for run in ok:
        routes[str(run["classification"])] = routes.get(str(run["classification"]), 0) + 1

    def per_query(key: str) -> float | None:
        return _average([run["llm_usage"][key] for run in ok])

    costs = [run["cost_usd"] for run in ok if run["cost_usd"] is not None]
    unpriced = sorted({model for run in ok for model in run["unpriced_models"]})

    return {
        "runs": len(runs),
        "succeeded": len(succeeded),
        "errors": len(runs) - len(ok),
        "success_rate": _rate(len(succeeded), len(runs)),
        "error_rate": _rate(len(runs) - len(ok), len(runs)),
        "latency_seconds": _latency_stats([run["latency_seconds"] for run in ok]),
        "ttft_seconds": _latency_stats(
            [run["ttft_seconds"] for run in ok if run["ttft_seconds"] is not None]
        ),
        "ttft_answer_seconds": _latency_stats(
            [
                run["ttft_answer_seconds"]
                for run in ok
                if run["ttft_answer_seconds"] is not None
            ]
        ),
        "avg_node_latency_seconds": {
            node: _average(times)
            for node, times in sorted(node_times.items(), key=lambda item: -sum(item[1]))
        },
        "llm_per_query": {
            "calls": per_query("calls"),
            "prompt_tokens": per_query("prompt_tokens"),
            "completion_tokens": per_query("completion_tokens"),
            "total_tokens": per_query("total_tokens"),
        },
        "cost_usd": {
            # Only complete when every model used has a price.
            "per_query": _average(costs) if costs and not unpriced else None,
            "total": round(sum(costs), 8) if costs and not unpriced else None,
            "unpriced_models": unpriced,
        },
        "route_distribution": routes,
        "web_fallback_rate": _rate(sum(run["web_search_used"] for run in ok), len(ok)),
        "refusal_rate": _rate(sum(is_refusal(run["answer"]) for run in ok), len(ok)),
        "avg_answer_chars": _average([len(run["answer"]) for run in ok]),
    }


def check_slos(
    summary: dict,
    p95_slo: float,
    success_rate_slo: float,
    error_rate_slo: float,
    tokens_slo: float,
    cost_slo: float | None,
) -> dict:
    # (value, limit, higher_is_better)
    checks = {
        "p95_latency_seconds": (summary["latency_seconds"]["p95"], p95_slo, False),
        "success_rate": (summary["success_rate"], success_rate_slo, True),
        "error_rate": (summary["error_rate"], error_rate_slo, False),
        "tokens_per_query": (summary["llm_per_query"]["total_tokens"], tokens_slo, False),
    }
    if cost_slo is not None:
        checks["cost_usd_per_query"] = (summary["cost_usd"]["per_query"], cost_slo, False)
    return {
        name: {
            "value": value,
            "limit": limit,
            "direction": ">=" if higher else "<=",
            "passed": value is not None and (value >= limit if higher else value <= limit),
        }
        for name, (value, limit, higher) in checks.items()
    }


def run(
    dataset_path: str | Path,
    repeat: int = 1,
    prices_path: str | Path | None = DEFAULT_PRICES,
    p95_slo: float = 30.0,
    success_rate_slo: float = 0.95,
    error_rate_slo: float = 0.05,
    tokens_slo: float = 20000,
    cost_slo: float | None = None,
) -> dict:
    from core.config import GENERATOR_MODEL

    if repeat <= 0:
        raise ValueError("repeat must be a positive integer.")
    cases = load_jsonl(dataset_path)
    prices = load_prices(prices_path)
    runs = []
    total = len(cases) * repeat
    for attempt in range(repeat):
        for case in cases:
            print(f"Run {len(runs) + 1}/{total}: {case['query']}")
            run_info = run_pipeline_traced(case["query"])
            cost, unpriced = run_cost(run_info["llm_usage"]["by_model"], prices)
            print(
                f"  {run_info['latency_seconds']}s, ttft={run_info['ttft_seconds']}s, "
                f"route={run_info['classification']}, "
                f"llm_calls={run_info['llm_usage']['calls']}, cost=${cost}"
                + (f", ERROR: {run_info['error']}" if run_info["error"] else "")
            )
            runs.append(
                {
                    key: run_info[key]
                    for key in (
                        "query",
                        "answer",
                        "classification",
                        "web_search_used",
                        "latency_seconds",
                        "ttft_seconds",
                        "ttft_answer_seconds",
                        "node_latencies",
                        "llm_usage",
                        "error",
                    )
                }
                | {"cost_usd": cost, "unpriced_models": unpriced, "repeat": attempt}
            )

    summary = summarize_runs(runs)
    return {
        "generator_model": GENERATOR_MODEL,
        "summary": summary,
        "slos": check_slos(
            summary, p95_slo, success_rate_slo, error_rate_slo, tokens_slo, cost_slo
        ),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure latency, TTFT, cost, and reliability of the pipeline."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--repeat", type=int, default=1, help="Run each query this many times."
    )
    parser.add_argument(
        "--prices",
        default=str(DEFAULT_PRICES),
        help="JSON of USD per million input/output tokens per Groq model.",
    )
    parser.add_argument("--p95-slo", type=float, default=30.0, help="Seconds.")
    parser.add_argument("--success-rate-slo", type=float, default=0.95)
    parser.add_argument("--error-rate-slo", type=float, default=0.05)
    parser.add_argument(
        "--tokens-slo", type=float, default=20000, help="Groq tokens per query."
    )
    parser.add_argument(
        "--cost-slo", type=float, help="Max USD per query (checked only if set)."
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    report = run(
        args.dataset,
        repeat=args.repeat,
        prices_path=args.prices,
        p95_slo=args.p95_slo,
        success_rate_slo=args.success_rate_slo,
        error_rate_slo=args.error_rate_slo,
        tokens_slo=args.tokens_slo,
        cost_slo=args.cost_slo,
    )
    summary = report["summary"]
    print(
        f"Runs: {summary['runs']}, success rate: {summary['success_rate']}, "
        f"error rate: {summary['error_rate']}"
    )
    print(f"Latency e2e (s): {summary['latency_seconds']}")
    print(f"TTFT, first token (s): {summary['ttft_seconds']}")
    print(f"TTFT, first answer token after <think> (s): {summary['ttft_answer_seconds']}")
    print(f"Slowest nodes (avg s): {summary['avg_node_latency_seconds']}")
    print(f"LLM per query: {summary['llm_per_query']}")
    print(f"Cost (USD): {summary['cost_usd']}")
    if summary["cost_usd"]["unpriced_models"]:
        print(
            "WARNING: no price in model_prices.json for "
            f"{summary['cost_usd']['unpriced_models']}; USD cost not computed."
        )
    print(
        f"Routes: {summary['route_distribution']}, "
        f"web fallback rate: {summary['web_fallback_rate']}, "
        f"refusal rate: {summary['refusal_rate']}"
    )
    for name, check in report["slos"].items():
        status = "PASS" if check["passed"] else "FAIL"
        print(f"SLO {name}: {status} ({check['value']} {check['direction']} {check['limit']})")
    write_report(report, args.output)


if __name__ == "__main__":
    main()
