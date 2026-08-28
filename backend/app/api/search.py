from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from app.embeddings.encoder import SentenceEncoder
from app.retrieval.chroma import ChromaRetriever
from app.config import settings

router = APIRouter()

# Initialize components
encoder = SentenceEncoder()
retriever = ChromaRetriever(collection_name=settings.CHROMA_COLLECTION_NAME)


class SearchRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5


class SearchResult(BaseModel):
    question: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]


@router.post("/search", response_model=SearchResponse)
async def search_similar_questions(request: SearchRequest):
    """
    Search for semantically similar questions.
    
    Args:
        request: SearchRequest with question and top_k parameter
        
    Returns:
        SearchResponse with list of similar questions and scores
    """
    try:
        # Generate embedding for the query
        query_embedding = encoder.encode([request.question])[0]
        
        # Search for similar questions in ChromaDB
        results = retriever.search(
            query_embeddings=[query_embedding],
            n_results=request.top_k or settings.DEFAULT_TOP_K
        )
        
        # Extract results
        similar_questions = []
        if results and 'documents' in results and len(results['documents'][0]) > 0:
            for doc, dist in zip(results['documents'][0], results['distances'][0]):
                # Convert distance to similarity score (cosine distance to similarity)
                similarity = 1 - dist
                similar_questions.append({
                    'question': doc,
                    'score': similarity
                })
        
        return SearchResponse(
            query=request.question,
            results=similar_questions
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
