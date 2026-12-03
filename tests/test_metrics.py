"""Ranking metrics with hand-computed values."""
import math

import pytest

from rrlir.eval.metrics import average_precision, evaluate, ndcg_at_k, recall_at_k, reciprocal_rank


def test_average_precision_relevant_at_ranks_1_and_3() -> None:
    # ranking: r1, x, r2 ; two relevant docs. AP = (1/1 + 2/3) / 2 = 0.8333
    run = {"q": {"r1": 3.0, "x": 2.0, "r2": 1.0}}
    qrels = {"q": {"r1": 1, "r2": 1}}
    assert average_precision(run, qrels)["q"] == pytest.approx(5 / 6)


def test_average_precision_denominator_counts_unretrieved_relevant() -> None:
    # three relevant docs in qrels, only the first two retrieved at ranks 1 and 2: AP = (1 + 1) / 3
    run = {"q": {"a": 2.0, "b": 1.0}}
    qrels = {"q": {"a": 1, "b": 1, "c": 1}}
    assert average_precision(run, qrels)["q"] == pytest.approx(2 / 3)


def test_reciprocal_rank_first_relevant_at_rank_2() -> None:
    run = {"q": {"x": 2.0, "r": 1.0}}
    assert reciprocal_rank(run, {"q": {"r": 1}})["q"] == pytest.approx(0.5)


def test_recall_at_k_counts_top_k_only() -> None:
    # ranking r1, x, r2 with two relevant docs: recall@2 = 1/2
    run = {"q": {"r1": 3.0, "x": 2.0, "r2": 1.0}}
    qrels = {"q": {"r1": 1, "r2": 1}}
    assert recall_at_k(run, qrels, 2)["q"] == pytest.approx(0.5)
    assert recall_at_k(run, qrels, 3)["q"] == pytest.approx(1.0)


def test_ndcg_with_graded_gains() -> None:
    # qrels: d1 grade 2 (gain 3), d2 grade 1 (gain 1). Ranking: d2, x, d1.
    # DCG  = 1/log2(2) + 0/log2(3) + 3/log2(4) = 1 + 1.5 = 2.5
    # IDCG = 3/log2(2) + 1/log2(3) = 3 + 0.63093 = 3.63093 ; nDCG = 2.5 / 3.63093 = 0.68856
    run = {"q": {"d2": 3.0, "x": 2.0, "d1": 1.0}}
    qrels = {"q": {"d1": 2, "d2": 1}}
    expected = 2.5 / (3 + 1 / math.log2(3))
    assert ndcg_at_k(run, qrels, 10)["q"] == pytest.approx(expected)
    assert expected == pytest.approx(0.68856, abs=1e-4)


def test_ties_are_broken_by_doc_id_ascending() -> None:
    run = {"q": {"b": 1.0, "a": 1.0}}
    qrels = {"q": {"a": 1}}
    assert average_precision(run, qrels)["q"] == pytest.approx(1.0)


def test_query_missing_from_run_scores_zero_and_no_relevant_is_skipped() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 0}}
    result = evaluate({"q1": {"a": 1.0}}, qrels, cutoffs=[10], ndcg_cutoff=10)
    assert result["n_queries"] == 2
    assert result["per_query"]["map"] == {"q1": pytest.approx(1.0), "q2": 0.0}
    assert result["means"]["map"] == pytest.approx(0.5)
    assert set(result["means"]) == {"map", "mrr", "recall@10", "ndcg@10"}
