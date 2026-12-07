"""Offline retrieval-quality metrics for labeled query/chunk evaluations."""

import math
from collections.abc import Sequence


def _validate_inputs(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> None:
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty")


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5) -> float:
    _validate_inputs(retrieved_ids, relevant_ids, k)
    hits = set(retrieved_ids[:k]).intersection(relevant_ids)
    return len(hits) / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5) -> float:
    _validate_inputs(retrieved_ids, relevant_ids, k)
    hits = set(retrieved_ids[:k]).intersection(relevant_ids)
    return len(hits) / k


def reciprocal_rank_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 10,
) -> float:
    _validate_inputs(retrieved_ids, relevant_ids, k)
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> float:
    _validate_inputs(retrieved_ids, relevant_ids, k)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:k], start=1)
        if chunk_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def evaluate_ranked_results(
    examples: Sequence[dict],
    *,
    recall_k: int = 5,
    ranking_k: int = 10,
) -> dict[str, float | int]:
    if not examples:
        raise ValueError("At least one evaluation example is required")

    recalls = []
    precisions = []
    reciprocal_ranks = []
    ndcgs = []
    for example in examples:
        retrieved = example["retrieved_chunk_ids"]
        relevant = set(example["relevant_chunk_ids"])
        recalls.append(recall_at_k(retrieved, relevant, recall_k))
        precisions.append(precision_at_k(retrieved, relevant, recall_k))
        reciprocal_ranks.append(reciprocal_rank_at_k(retrieved, relevant, ranking_k))
        ndcgs.append(ndcg_at_k(retrieved, relevant, ranking_k))

    count = len(examples)
    return {
        "query_count": count,
        f"recall@{recall_k}": sum(recalls) / count,
        f"precision@{recall_k}": sum(precisions) / count,
        f"mrr@{ranking_k}": sum(reciprocal_ranks) / count,
        f"ndcg@{ranking_k}": sum(ndcgs) / count,
    }
