from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from app.services.pipeline import get_pipeline

router = APIRouter()


class SimilarQuestion(BaseModel):
    id: Optional[str] = None
    question: str
    score: float
    retrieval_score: Optional[float] = None
    cross_encoder_score: Optional[float] = None


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to check for duplicates")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: bool = True


class PredictResponse(BaseModel):
    is_duplicate: bool
    confidence: float
    retrieval_mode: str
    reranked: bool
    latency_ms: float
    similar_questions: List[SimilarQuestion] = []


class CompareRequest(BaseModel):
    question1: str = Field(..., min_length=1)
    question2: str = Field(..., min_length=1)


class CompareResponse(BaseModel):
    question1: str
    question2: str
    is_duplicate: bool
    confidence: float
    bi_encoder_similarity: float
    cross_encoder_score: float
    latency_ms: float


@router.post("/predict", response_model=PredictResponse)
async def predict_duplicate(request: PredictRequest):
    """Predict if a question is a duplicate of any indexed question."""
    try:
        pipeline = get_pipeline()
        result = pipeline.predict(
            question=request.question,
            top_k=request.top_k,
            mode=request.mode,
            rerank=request.rerank,
        )
        return PredictResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/compare", response_model=CompareResponse)
async def compare_questions(request: CompareRequest):
    """Compare two questions directly for semantic duplication."""
    try:
        pipeline = get_pipeline()
        result = pipeline.compare_pair(
            question1=request.question1,
            question2=request.question2,
        )
        return CompareResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
