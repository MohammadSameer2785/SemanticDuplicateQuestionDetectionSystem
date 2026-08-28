from typing import List, Dict, Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


class ClassificationMetrics:
    """Metrics for duplicate classification."""
    
    @staticmethod
    def compute_metrics(y_true: List[int],
                       y_pred: List[int],
                       y_scores: List[float] = None) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            y_true: True labels (0 or 1)
            y_pred: Predicted labels (0 or 1)
            y_scores: Predicted scores/probabilities (optional)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1': f1_score(y_true, y_pred, average='binary'),
        }
        
        if y_scores is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
            except ValueError:
                metrics['roc_auc'] = 0.0
        
        return metrics
    
    @staticmethod
    def compute_confusion_matrix(y_true: List[int],
                               y_pred: List[int]) -> Dict[str, int]:
        """
        Compute confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with TP, TN, FP, FN counts
        """
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'true_positives': int(cm[1, 1]),
            'true_negatives': int(cm[0, 0]),
            'false_positives': int(cm[0, 1]),
            'false_negatives': int(cm[1, 0])
        }


class RetrievalMetrics:
    """Metrics for information retrieval."""
    
    @staticmethod
    def recall_at_k(relevant_items: set,
                   retrieved_items: List[str],
                   k: int) -> float:
        """
        Compute Recall@K.
        
        Args:
            relevant_items: Set of relevant item IDs
            retrieved_items: List of retrieved item IDs in order
            k: Number of top items to consider
            
        Returns:
            Recall@K score
        """
        retrieved_at_k = set(retrieved_items[:k])
        relevant_retrieved = len(relevant_items & retrieved_at_k)
        
        if len(relevant_items) == 0:
            return 0.0
        
        return relevant_retrieved / len(relevant_items)
    
    @staticmethod
    def precision_at_k(relevant_items: set,
                      retrieved_items: List[str],
                      k: int) -> float:
        """
        Compute Precision@K.
        
        Args:
            relevant_items: Set of relevant item IDs
            retrieved_items: List of retrieved item IDs in order
            k: Number of top items to consider
            
        Returns:
            Precision@K score
        """
        retrieved_at_k = set(retrieved_items[:k])
        relevant_retrieved = len(relevant_items & retrieved_at_k)
        
        return relevant_retrieved / k if k > 0 else 0.0
    
    @staticmethod
    def mean_reciprocal_rank(relevant_items: set,
                           retrieved_items: List[str]) -> float:
        """
        Compute Mean Reciprocal Rank (MRR).
        
        Args:
            relevant_items: Set of relevant item IDs
            retrieved_items: List of retrieved item IDs in order
            
        Returns:
            MRR score
        """
        for i, item in enumerate(retrieved_items):
            if item in relevant_items:
                return 1.0 / (i + 1)
        
        return 0.0
    
    @staticmethod
    def compute_retrieval_metrics(queries: List[Dict[str, Any]],
                                  k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Compute retrieval metrics for multiple queries.
        
        Args:
            queries: List of query dictionaries with 'relevant' and 'retrieved' keys
            k_values: List of k values for Recall@K and Precision@K
            
        Returns:
            Dictionary of average metrics
        """
        metrics = {f'recall@{k}': [] for k in k_values}
        metrics.update({f'precision@{k}': [] for k in k_values})
        metrics['mrr'] = []
        
        for query in queries:
            relevant = set(query['relevant'])
            retrieved = query['retrieved']
            
            for k in k_values:
                metrics[f'recall@{k}'].append(
                    RetrievalMetrics.recall_at_k(relevant, retrieved, k)
                )
                metrics[f'precision@{k}'].append(
                    RetrievalMetrics.precision_at_k(relevant, retrieved, k)
                )
            
            metrics['mrr'].append(
                RetrievalMetrics.mean_reciprocal_rank(relevant, retrieved)
            )
        
        # Compute averages
        avg_metrics = {}
        for key, values in metrics.items():
            avg_metrics[key] = np.mean(values)
        
        return avg_metrics
