from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from app.embeddings.encoder import SentenceEncoder
from app.retrieval.chroma import ChromaRetriever
from app.config import settings

router = APIRouter()

# Initialize components
encoder = SentenceEncoder()
retriever = ChromaRetriever(collection_name=settings.CHROMA_COLLECTION_NAME)


class SimilarQuestion(BaseModel):
    question: str
    score: float


class PredictRequest(BaseModel):
    question: str


class PredictResponse(BaseModel):
    is_duplicate: bool
    confidence: float
    similar_questions: Optional[List[SimilarQuestion]] = None


@router.post("/predict", response_model=PredictResponse)
async def predict_duplicate(request: PredictRequest):
    """
    Predict if a question is a duplicate and return confidence score.
    
    Args:
        request: PredictRequest with question text
        
    Returns:
        PredictResponse with is_duplicate flag and confidence score
    """
    try:
        # Generate embedding for the query
        query_embedding = encoder.encode([request.question])[0]
        
        # Search for similar questions in ChromaDB
        results = retriever.search(
            query_embeddings=[query_embedding],
            n_results=settings.DEFAULT_TOP_K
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
        
        # Determine if duplicate based on highest similarity
        is_duplicate = False
        confidence = 0.0
        
        if similar_questions:
            confidence = similar_questions[0]['score']
            is_duplicate = confidence >= settings.DUPLICATE_THRESHOLD
        
        # Return top similar questions (limited)
        top_similar = similar_questions[:settings.RERANK_TOP_K]
        
        return PredictResponse(
            is_duplicate=is_duplicate,
            confidence=confidence,
            similar_questions=top_similar
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
