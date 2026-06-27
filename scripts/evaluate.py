"""
Evaluation script for the RAG pipeline.

Measures latency (mean, median, p95) across a set of test queries.
If you have a ground-truth QA file you can also check citation accuracy.

Usage:
    # quick latency test with built-in sample queries
    python scripts/evaluate.py

    # run with your own query list
    python scripts/evaluate.py --queries queries.json

    # queries.json format:
    # ["What is X?", "Describe Y.", "How does Z work?"]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import json
import statistics
import time
import logging
from typing import Dict, List

logging.basicConfig(
    level=logging.WARNING,  # suppress pipeline logs during eval so output is clean
    format="%(levelname)s | %(message)s",
)

from src.pipeline.query_pipeline import QueryPipeline


SAMPLE_QUERIES = [
    "What is the main topic of the documents?",
    "Summarize the key findings or conclusions.",
    "What methods or approaches are described?",
    "Who are the main authors or contributors mentioned?",
    "What are the limitations discussed in the documents?",
]


def run_evaluation(pipeline: QueryPipeline, queries: List[str]) -> Dict:
    latencies: List[float] = []
    results = []

    print(f"\nRunning {len(queries)} queries...\n")
    print(f"{'#':<4}  {'Latency':>8}  {'Chunks':>6}  Query")
    print("-" * 70)

    for i, query in enumerate(queries, start=1):
        t0 = time.perf_counter()
        result = pipeline.run(query)
        elapsed = time.perf_counter() - t0

        latencies.append(elapsed)
        results.append(result)

        preview = query[:55] + "..." if len(query) > 55 else query
        chunks_used = len(result["retrieved_chunks"])
        print(f"{i:<4}  {elapsed:>7.2f}s  {chunks_used:>6}  {preview}")

    print()

    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    p95_idx = max(0, int(n * 0.95) - 1)

    summary = {
        "query_count": n,
        "mean_s": round(statistics.mean(latencies), 3),
        "median_s": round(statistics.median(latencies), 3),
        "p95_s": round(sorted_lat[p95_idx], 3),
        "min_s": round(min(latencies), 3),
        "max_s": round(max(latencies), 3),
    }

    return summary, results


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline performance")
    parser.add_argument(
        "--queries",
        type=str,
        help="Path to a JSON file containing a list of query strings",
    )
    parser.add_argument(
        "--no-reranker",
        action="store_true",
        help="Disable the reranker (useful for comparing latency with/without it)",
    )
    args = parser.parse_args()

    if args.queries:
        with open(args.queries) as f:
            queries = json.load(f)
        print(f"Loaded {len(queries)} queries from {args.queries}")
    else:
        queries = SAMPLE_QUERIES
        print("Using built-in sample queries (pass --queries file.json for custom ones)")

    pipeline = QueryPipeline(use_reranker=not args.no_reranker)

    summary, _ = run_evaluation(pipeline, queries)

    print("--- Latency summary ---")
    print(f"  Queries   : {summary['query_count']}")
    print(f"  Mean      : {summary['mean_s']}s")
    print(f"  Median    : {summary['median_s']}s")
    print(f"  P95       : {summary['p95_s']}s")
    print(f"  Min / Max : {summary['min_s']}s / {summary['max_s']}s")

    if summary["p95_s"] <= 5.0:
        print("\nP95 latency is within the 2-5s target.")
    else:
        print(
            f"\nP95 latency ({summary['p95_s']}s) exceeds target. "
            "Consider reducing TOP_K_RETRIEVAL or switching to a faster LLM model."
        )


if __name__ == "__main__":
    main()
