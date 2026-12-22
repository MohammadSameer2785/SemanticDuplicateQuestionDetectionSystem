import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.embeddings.encoder import SentenceEncoder
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.chroma import ChromaRetriever
from app.retrieval.hybrid import HybridRetriever


class DuplicateDetectionPipeline:
    """Unified lazy-loaded pipeline for semantic search, hybrid retrieval, reranking, and pair comparison."""

    def __init__(self):
        self._encoder: Optional[SentenceEncoder] = None
        self._chroma: Optional[ChromaRetriever] = None
        self._bm25: Optional[BM25Retriever] = None
        self._bm25_checked: bool = False
        self._hybrid: Optional[HybridRetriever] = None
        self._reranker: Optional[CrossEncoderReranker] = None

    @property
    def encoder(self) -> SentenceEncoder:
        if self._encoder is None:
            self._encoder = SentenceEncoder()
        return self._encoder

    @property
    def chroma(self) -> ChromaRetriever:
        if self._chroma is None:
            self._chroma = ChromaRetriever(
                collection_name=settings.CHROMA_COLLECTION_NAME,
                persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
                encoder=self.encoder,
            )
        return self._chroma

    @property
    def bm25(self) -> Optional[BM25Retriever]:
        if not self._bm25_checked:
            self._bm25_checked = True
            bm25_path = Path(settings.BM25_INDEX_PATH)
            if bm25_path.exists():
                try:
                    with open(bm25_path, "rb") as f:
                        self._bm25 = pickle.load(f)
                except Exception as exc:
                    print(f"Warning: failed to load BM25 index from {bm25_path}: {exc}")
                    self._bm25 = None
        return self._bm25

    @property
    def hybrid(self) -> Optional[HybridRetriever]:
        if self._hybrid is None and self.bm25 is not None:
            self._hybrid = HybridRetriever(
                chroma_retriever=self.chroma,
                bm25_retriever=self.bm25,
            )
        return self._hybrid

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rerank: bool = True,
    ) -> Tuple[List[Dict[str, Any]], str, float]:
        """Run retrieval + optional cross-encoder reranking."""
        start = time.perf_counter()
        candidate_k = max(top_k * 4, settings.DEFAULT_TOP_K)
        active_mode = mode

        if mode == "bm25":
            if self.bm25 is None:
                active_mode = "vector"
                candidates = self.chroma.search(query=query, top_k=candidate_k)
            else:
                candidates = self.bm25.search(query=query, top_k=candidate_k)
        elif mode == "hybrid":
            if self.hybrid is not None:
                candidates = self.hybrid.search(
                    query=query,
                    top_k=candidate_k,
                    vector_top_k=candidate_k,
                    bm25_top_k=candidate_k,
                )
            else:
                active_mode = "vector"
                candidates = self.chroma.search(query=query, top_k=candidate_k)
        else:
            active_mode = "vector"
            candidates = self.chroma.search(query=query, top_k=candidate_k)

        if rerank and candidates:
            results = self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)
        else:
            results = []
            for item in candidates[:top_k]:
                copy = dict(item)
                copy["retrieval_score"] = float(item.get("score", 0.0))
                copy["cross_encoder_score"] = None
                results.append(copy)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return results, active_mode, latency_ms

    def predict(
        self,
        question: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rerank: bool = True,
    ) -> Dict[str, Any]:
        """Predict whether a question has an existing duplicate in the indexed corpus."""
        results, active_mode, latency_ms = self.search(
            query=question,
            top_k=top_k,
            mode=mode,
            rerank=rerank,
        )

        is_duplicate = False
        confidence = 0.0
        if results:
            confidence = float(results[0]["score"])
            threshold = (
                settings.RERANK_DUPLICATE_THRESHOLD
                if rerank and results[0].get("cross_encoder_score") is not None
                else settings.DUPLICATE_THRESHOLD
            )
            is_duplicate = confidence >= threshold

        return {
            "is_duplicate": is_duplicate,
            "confidence": round(confidence, 4),
            "retrieval_mode": active_mode,
            "reranked": rerank,
            "latency_ms": latency_ms,
            "similar_questions": results,
        }

    def compare_pair(self, question1: str, question2: str) -> Dict[str, Any]:
        """Compare two questions directly using Bi-Encoder cosine similarity and Cross-Encoder."""
        start = time.perf_counter()
        embeddings = self.encoder.encode([question1, question2])
        v1, v2 = embeddings[0], embeddings[1]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        cosine_sim = float(np.dot(v1, v2) / denom) if denom > 0 else 0.0
        cosine_sim = max(0.0, min(1.0, cosine_sim))

        ce_score = self.reranker.score_pair(question1, question2)
        # Blend or use cross-encoder as primary decision signal
        is_duplicate = ce_score >= settings.RERANK_DUPLICATE_THRESHOLD
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "question1": question1,
            "question2": question2,
            "is_duplicate": is_duplicate,
            "confidence": round(ce_score, 4),
            "bi_encoder_similarity": round(cosine_sim, 4),
            "cross_encoder_score": round(ce_score, 4),
            "latency_ms": latency_ms,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return system status, index counts, and evaluation benchmarks."""
        chroma_count = self.chroma.get_collection_count()
        bm25_count = self.bm25.get_document_count() if self.bm25 is not None else 0

        eval_results = None
        eval_path = Path(settings.EVAL_RESULTS_PATH)
        if eval_path.exists():
            try:
                with open(eval_path, "r", encoding="utf-8") as f:
                    eval_results = json.load(f)
            except Exception:
                eval_results = None

        return {
            "status": "healthy",
            "indexed_questions_vector": chroma_count,
            "indexed_questions_bm25": bm25_count,
            "hybrid_enabled": self.bm25 is not None,
            "bi_encoder_model": settings.SENTENCE_TRANSFORMER_MODEL,
            "cross_encoder_model": settings.CROSS_ENCODER_MODEL,
            "evaluation": eval_results,
        }


_pipeline: Optional[DuplicateDetectionPipeline] = None


def get_pipeline() -> DuplicateDetectionPipeline:
    """Return singleton pipeline instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = DuplicateDetectionPipeline()
    return _pipeline
