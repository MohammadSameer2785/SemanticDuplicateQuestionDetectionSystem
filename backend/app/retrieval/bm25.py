from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi
import numpy as np
from app.preprocessing.text import TextPreprocessor


class BM25Retriever:
    """BM25 retrieval for lexical search."""
    
    def __init__(self, preprocessor: TextPreprocessor = None):
        """
        Initialize BM25 retriever.
        
        Args:
            preprocessor: TextPreprocessor instance
        """
        self.preprocessor = preprocessor or TextPreprocessor()
        self.bm25 = None
        self.documents = []
        self.tokenized_docs = []
    
    def index_documents(self, documents: List[str]) -> None:
        """
        Index documents for BM25 search.
        
        Args:
            documents: List of document texts
        """
        self.documents = documents
        
        # Preprocess and tokenize documents
        self.tokenized_docs = []
        for doc in documents:
            preprocessed = self.preprocessor.preprocess(doc)
            tokens = self.preprocessor.tokenize(preprocessed)
            self.tokenized_docs.append(tokens)
        
        # Initialize BM25
        self.bm25 = BM25Okapi(self.tokenized_docs)
        print(f"Indexed {len(documents)} documents with BM25")
    
    def search(self, 
               query: str,
               top_k: int = 10) -> List[Dict[str, any]]:
        """
        Search for similar documents using BM25.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of search results with scores
        """
        if self.bm25 is None:
            raise ValueError("No documents indexed. Call index_documents first.")
        
        # Preprocess and tokenize query
        preprocessed_query = self.preprocessor.preprocess(query)
        tokenized_query = self.preprocessor.tokenize(preprocessed_query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Format results
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only return results with positive scores
                results.append({
                    'id': str(idx),
                    'question': self.documents[idx],
                    'score': float(scores[idx]),
                    'metadata': None
                })
        
        return results
    
    def get_document_count(self) -> int:
        """
        Get the number of indexed documents.
        
        Returns:
            Number of documents
        """
        return len(self.documents)
