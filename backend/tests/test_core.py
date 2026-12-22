import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.evaluation.metrics import ClassificationMetrics, RetrievalMetrics
from app.preprocessing.text import TextPreprocessor
from app.retrieval.rrf import reciprocal_rank_fusion


def test_text_preprocessor_clean_and_preprocess():
    prep = TextPreprocessor(use_spacy=False)
    cleaned = prep.clean_text("How can I learn Python 3.12? Visit https://python.org!")
    assert "https" not in cleaned
    assert "python" in cleaned
    assert "3.12" not in cleaned

    processed = prep.preprocess("How can I learn Python quickly?")
    assert "learn" in processed
    assert "python" in processed


def test_reciprocal_rank_fusion_merges_and_ranks():
    vec_results = [
        {"id": "q1", "question": "How to learn Python?", "score": 0.9},
        {"id": "q2", "question": "Best way to learn Python?", "score": 0.8},
    ]
    bm25_results = [
        {"id": "q2", "question": "Best way to learn Python?", "score": 12.0},
        {"id": "q3", "question": "How to install Python?", "score": 8.0},
    ]

    fused = reciprocal_rank_fusion([vec_results, bm25_results], k=60, top_k=3)
    assert len(fused) == 3
    # q2 appears in both rankings (rank 1 + rank 0) so should be #1
    assert fused[0]["id"] == "q2"


def test_classification_metrics():
    y_true = [1, 0, 1, 0]
    y_pred = [1, 0, 1, 1]
    y_scores = [0.9, 0.1, 0.8, 0.6]
    metrics = ClassificationMetrics.compute_metrics(y_true, y_pred, y_scores)
    assert metrics["accuracy"] == 0.75
    assert metrics["recall"] == 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_retrieval_metrics():
    queries = [
        {"relevant": {"d2"}, "retrieved": ["d1", "d2", "d3"]},
        {"relevant": {"d1"}, "retrieved": ["d1", "d2", "d3"]},
    ]
    metrics = RetrievalMetrics.compute_retrieval_metrics(queries, k_values=[1, 3])
    assert metrics["recall@1"] == 0.5
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr"] == 0.75
