from typing import List, Dict, Any


def reciprocal_rank_fusion(results_list: List[List[Dict[str, Any]]],
                          k: int = 60,
                          top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Combine multiple ranking results using Reciprocal Rank Fusion (RRF).
    
    Args:
        results_list: List of ranking results from different retrievers
        k: RRF constant (higher k gives more weight to lower ranks)
        top_k: Number of top results to return
        
    Returns:
        Fused ranking results
    """
    # Initialize score dictionary
    fused_scores = {}
    
    # Process each ranking
    for results in results_list:
        for rank, result in enumerate(results):
            doc_id = result['id']
            
            # Calculate RRF score: 1 / (k + rank)
            rrf_score = 1.0 / (k + rank + 1)
            
            if doc_id in fused_scores:
                fused_scores[doc_id] += rrf_score
            else:
                fused_scores[doc_id] = rrf_score
    
    # Sort by fused scores
    sorted_results = sorted(
        fused_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    # Get top-k results with original document info
    final_results = []
    seen_ids = set()
    
    for doc_id, score in sorted_results[:top_k]:
        if doc_id not in seen_ids:
            # Find the original document info
            for results in results_list:
                for result in results:
                    if result['id'] == doc_id:
                        final_results.append({
                            'id': doc_id,
                            'question': result['question'],
                            'score': score,
                            'metadata': result.get('metadata')
                        })
                        seen_ids.add(doc_id)
                        break
                if doc_id in seen_ids:
                    break
    
    return final_results
