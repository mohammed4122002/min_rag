import pytest

from services.retrieval_evaluator import (
    evaluate_ranked_results,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_recall_precision_and_reciprocal_rank():
    retrieved = ["a", "x", "b", "c"]
    relevant = {"b", "c"}

    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_when_no_relevant_result_is_retrieved():
    assert reciprocal_rank_at_k(["x", "y"], {"a"}, 2) == 0.0


def test_ndcg_rewards_relevant_results_near_the_top():
    best = ndcg_at_k(["a", "b", "x"], {"a", "b"}, 3)
    worse = ndcg_at_k(["x", "a", "b"], {"a", "b"}, 3)

    assert best == 1.0
    assert worse < best


def test_evaluate_ranked_results_returns_macro_averages():
    metrics = evaluate_ranked_results(
        [
            {
                "retrieved_chunk_ids": ["a", "x", "b"],
                "relevant_chunk_ids": ["a", "b"],
            },
            {
                "retrieved_chunk_ids": ["x", "y"],
                "relevant_chunk_ids": ["z"],
            },
        ],
        recall_k=2,
        ranking_k=3,
    )

    assert metrics["query_count"] == 2
    assert metrics["recall@2"] == 0.25
    assert metrics["precision@2"] == 0.25
    assert metrics["mrr@3"] == 0.5


@pytest.mark.parametrize(
    "retrieved,relevant,k",
    [
        ([], set(), 5),
        ([], {"a"}, 0),
    ],
)
def test_metrics_reject_invalid_inputs(retrieved, relevant, k):
    with pytest.raises(ValueError):
        recall_at_k(retrieved, relevant, k)


def test_evaluator_rejects_empty_dataset():
    with pytest.raises(ValueError, match="At least one"):
        evaluate_ranked_results([])
