from typing import List, Dict, Any
import math
from sentence_transformers import CrossEncoder
from app.config import settings


def _sigmoid(x: float) -> float:
    """Convert raw logit to probability in (0, 1)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Cross-encoder for reranking search results and scoring question pairs."""

    def __init__(self, model_name: str = None):
        """
        Initialize cross-encoder reranker.

        Args:
            model_name: Name of the cross-encoder model
        """
        self.model_name = model_name or settings.CROSS_ENCODER_MODEL
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load the cross-encoder model."""
        try:
            self.model = CrossEncoder(self.model_name)
            print(f"Loaded cross-encoder model: {self.model_name}")
        except Exception as e:
            print(f"Error loading cross-encoder model {self.model_name}: {e}")
            raise

    def score_pair(self, query: str, candidate: str) -> float:
        """Score a single (query, candidate) pair and return probability in [0, 1]."""
        if self.model is None:
            raise ValueError("Model not loaded")
        raw_score = float(self.model.predict([[query, candidate]])[0])
        if 0.0 <= raw_score <= 1.0:
            return raw_score
        return _sigmoid(raw_score)

    def rerank(self,
               query: str,
               candidates: List[Dict[str, Any]],
               top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Rerank candidate documents using cross-encoder.

        Args:
            query: Query text
            candidates: List of candidate documents with 'question' field
            top_k: Number of top results to return

        Returns:
            Reranked list of documents with normalized cross_encoder_score
        """
        if not candidates:
            return []

        if self.model is None:
            raise ValueError("Model not loaded")

        pairs = [[query, doc["question"]] for doc in candidates]
        scores = self.model.predict(pairs)

        enriched = []
        for doc, raw_score in zip(candidates, scores):
            raw_val = float(raw_score)
            prob = raw_val if 0.0 <= raw_val <= 1.0 else _sigmoid(raw_val)
            item = dict(doc)
            item["retrieval_score"] = float(doc.get("score", 0.0))
            item["cross_encoder_score"] = prob
            item["score"] = prob
            enriched.append(item)

        reranked = sorted(
            enriched,
            key=lambda x: x["cross_encoder_score"],
            reverse=True,
        )
        return reranked[:top_k]

    def rerank_batch(self,
                     queries: List[str],
                     candidates_list: List[List[Dict[str, Any]]],
                     top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """Rerank multiple queries in batch."""
        return [
            self.rerank(query, candidates, top_k)
            for query, candidates in zip(queries, candidates_list)
        ]
