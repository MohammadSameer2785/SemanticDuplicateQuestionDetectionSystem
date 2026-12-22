from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from app.services.pipeline import get_pipeline

router = APIRouter()


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: bool = True


class SearchResult(BaseModel):
    id: Optional[str] = None
    question: str
    score: float
    retrieval_score: Optional[float] = None
    cross_encoder_score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    retrieval_mode: str
    reranked: bool
    latency_ms: float
    results: List[SearchResult]


@router.post("/search", response_model=SearchResponse)
async def search_similar_questions(request: SearchRequest):
    """Search for semantically similar questions using hybrid/vector/BM25 retrieval + reranking."""
    try:
        pipeline = get_pipeline()
        results, active_mode, latency_ms = pipeline.search(
            query=request.question,
            top_k=request.top_k,
            mode=request.mode,
            rerank=request.rerank,
        )
        return SearchResponse(
            query=request.question,
            retrieval_mode=active_mode,
            reranked=request.rerank,
            latency_ms=latency_ms,
            results=results,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_system_stats():
    """Return index counts, active models, and evaluation benchmarks."""
    try:
        pipeline = get_pipeline()
        return pipeline.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
