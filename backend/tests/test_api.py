import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from app.main import app
import app.api.predict as predict_api
import app.api.search as search_api


class MockPipeline:
    def predict(self, question, top_k=5, mode="hybrid", rerank=True):
        return {
            "is_duplicate": True,
            "confidence": 0.91,
            "retrieval_mode": mode,
            "reranked": rerank,
            "latency_ms": 12.4,
            "similar_questions": [
                {
                    "id": "q_1",
                    "question": "What is the best way to learn Python?",
                    "score": 0.91,
                    "retrieval_score": 0.84,
                    "cross_encoder_score": 0.91,
                }
            ],
        }

    def compare_pair(self, question1, question2):
        return {
            "question1": question1,
            "question2": question2,
            "is_duplicate": True,
            "confidence": 0.89,
            "bi_encoder_similarity": 0.85,
            "cross_encoder_score": 0.89,
            "latency_ms": 8.2,
        }

    def search(self, query, top_k=5, mode="hybrid", rerank=True):
        return (
            [
                {
                    "id": "q_1",
                    "question": "What is the best way to learn Python?",
                    "score": 0.91,
                    "retrieval_score": 0.84,
                    "cross_encoder_score": 0.91,
                }
            ],
            mode,
            10.5,
        )

    def get_stats(self):
        return {
            "status": "healthy",
            "indexed_questions_vector": 10000,
            "indexed_questions_bm25": 10000,
            "hybrid_enabled": True,
            "bi_encoder_model": "sentence-transformers/all-MiniLM-L6-v2",
            "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "evaluation": None,
        }


client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_predict_endpoint(monkeypatch):
    monkeypatch.setattr(predict_api, "get_pipeline", lambda: MockPipeline())
    resp = client.post("/api/predict", json={"question": "How do I learn Python?", "mode": "hybrid", "rerank": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_duplicate"] is True
    assert data["confidence"] == 0.91
    assert len(data["similar_questions"]) == 1


def test_compare_endpoint(monkeypatch):
    monkeypatch.setattr(predict_api, "get_pipeline", lambda: MockPipeline())
    resp = client.post(
        "/api/compare",
        json={"question1": "How do I learn Python?", "question2": "What is the best way to learn Python?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_duplicate"] is True
    assert data["bi_encoder_similarity"] == 0.85


def test_search_and_stats_endpoints(monkeypatch):
    monkeypatch.setattr(search_api, "get_pipeline", lambda: MockPipeline())
    resp = client.post("/api/search", json={"question": "Learn Python", "top_k": 5, "mode": "hybrid"})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) == 1

    stats_resp = client.get("/api/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["hybrid_enabled"] is True
