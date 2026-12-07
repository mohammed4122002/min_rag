"""Run labeled retrieval evaluations against a deployed/local Mini-RAG API."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from services.retrieval_evaluator import evaluate_ranked_results


def load_dataset(path: Path) -> list[dict]:
    examples = []
    with path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc

            if not isinstance(item.get("query"), str) or not item["query"].strip():
                raise ValueError(f"Line {line_number} requires a non-empty query")
            if not isinstance(item.get("relevant_chunk_ids"), list) or not item["relevant_chunk_ids"]:
                raise ValueError(f"Line {line_number} requires relevant_chunk_ids")
            examples.append(item)

    if not examples:
        raise ValueError("Evaluation dataset is empty")
    return examples


async def run_evaluation(args, dataset: list[dict]) -> dict:
    ranked_examples = []
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=args.timeout) as client:
        for index, example in enumerate(dataset, start=1):
            project_id = example.get("project_id") or args.project_id
            if not project_id:
                raise ValueError(
                    f"Line {index} has no project_id and --project-id was not supplied"
                )

            response = await client.post(
                f"/api/v1/data/search/{project_id}",
                json={"query": example["query"], "top_k": args.top_k},
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            ranked_examples.append(
                {
                    "query": example["query"],
                    "retrieved_chunk_ids": [item["chunk_id"] for item in results],
                    "relevant_chunk_ids": example["relevant_chunk_ids"],
                }
            )

    metrics = evaluate_ranked_results(
        ranked_examples,
        recall_k=args.top_k,
        ranking_k=args.top_k,
    )
    return {
        "project_id": args.project_id,
        "top_k": args.top_k,
        "metrics": metrics,
        "queries": ranked_examples,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Mini-RAG semantic retrieval.")
    parser.add_argument("--dataset", type=Path, required=True, help="Labeled JSONL evaluation dataset.")
    parser.add_argument("--project-id", default=None, help="Default project ID when not set per row.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Mini-RAG API base URL.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.top_k < 1 or args.top_k > 20:
        raise SystemExit("--top-k must be between 1 and 20")

    dataset = load_dataset(args.dataset)
    report = asyncio.run(run_evaluation(args, dataset))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
