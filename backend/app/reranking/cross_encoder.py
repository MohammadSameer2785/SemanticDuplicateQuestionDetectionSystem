from typing import List, Dict, Any
import numpy as np
from cross_encoder import CrossEncoder
from app.config import settings


class CrossEncoderReranker:
    """Cross-encoder for reranking search results."""
    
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
            Reranked list of documents
        """
        if not candidates:
            return []
        
        if self.model is None:
            raise ValueError("Model not loaded")
        
        # Prepare query-document pairs
        pairs = [[query, doc['question']] for doc in candidates]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Add scores to candidates
        for i, doc in enumerate(candidates):
            doc['cross_encoder_score'] = float(scores[i])
        
        # Sort by cross-encoder scores
        reranked = sorted(
            candidates,
            key=lambda x: x['cross_encoder_score'],
            reverse=True
        )
        
        # Return top-k
        return reranked[:top_k]
    
    def rerank_batch(self,
                    queries: List[str],
                    candidates_list: List[List[Dict[str, Any]]],
                    top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        Rerank multiple queries in batch.
        
        Args:
            queries: List of query texts
            candidates_list: List of candidate lists for each query
            top_k: Number of top results to return per query
            
        Returns:
            List of reranked candidate lists
        """
        results = []
        for query, candidates in zip(queries, candidates_list):
            reranked = self.rerank(query, candidates, top_k)
            results.append(reranked)
        
        return results
