from typing import List, Dict, Any
from app.retrieval.chroma import ChromaRetriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.rrf import reciprocal_rank_fusion


class HybridRetriever:
    """Hybrid retrieval combining vector search and BM25."""
    
    def __init__(self,
                 chroma_retriever: ChromaRetriever,
                 bm25_retriever: BM25Retriever,
                 rrf_k: int = 60):
        """
        Initialize hybrid retriever.
        
        Args:
            chroma_retriever: ChromaDB vector retriever
            bm25_retriever: BM25 lexical retriever
            rrf_k: RRF constant for fusion
        """
        self.chroma_retriever = chroma_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
    
    def search(self,
               query: str,
               top_k: int = 10,
               vector_top_k: int = 20,
               bm25_top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Perform hybrid search using both vector and BM25 retrieval.
        
        Args:
            query: Query text
            top_k: Number of final results to return
            vector_top_k: Number of results from vector search
            bm25_top_k: Number of results from BM25 search
            
        Returns:
            Fused search results
        """
        # Get results from both retrievers
        vector_results = self.chroma_retriever.search(query, top_k=vector_top_k)
        bm25_results = self.bm25_retriever.search(query, top_k=bm25_top_k)
        
        # Normalize scores to 0-1 range for each retriever
        vector_results = self._normalize_scores(vector_results)
        bm25_results = self._normalize_scores(bm25_results)
        
        # Fuse results using RRF
        fused_results = reciprocal_rank_fusion(
            [vector_results, bm25_results],
            k=self.rrf_k,
            top_k=top_k
        )
        
        return fused_results
    
    def _normalize_scores(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Normalize scores to 0-1 range.
        
        Args:
            results: List of search results
            
        Returns:
            Results with normalized scores
        """
        if not results:
            return results
        
        scores = [r['score'] for r in results]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            # All scores are the same, set to 1.0
            for r in results:
                r['score'] = 1.0
        else:
            for r in results:
                r['score'] = (r['score'] - min_score) / (max_score - min_score)
        
        return results
