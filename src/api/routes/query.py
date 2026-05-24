"""FastAPI routes for RAG query and vector search endpoints."""
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.rag.chain import RAGChain

router = APIRouter()

_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    """Return the module-level RAGChain singleton, initialising it on first call."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    num_retrieved: int
    num_reranked: int


class SearchRequest(BaseModel):
    question: str
    top_k: int = 10


class SearchResultItem(BaseModel):
    title: str
    url: str
    text: str
    score: float


class SearchResponse(BaseModel):
    results: List[SearchResultItem]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse, tags=["rag"])
def query_rag(req: QueryRequest):
    """Full RAG pipeline: retrieve → rerank → LLM generation."""
    try:
        chain = get_rag_chain()
        response = chain.query(req.question, top_k=req.top_k)
        return QueryResponse(
            answer=response.answer,
            sources=response.sources,
            num_retrieved=response.num_retrieved,
            num_reranked=response.num_reranked,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/search", response_model=SearchResponse, tags=["search"])
def search_rag(req: SearchRequest):
    """Vector search without LLM generation."""
    try:
        chain = get_rag_chain()
        results = chain.search_only(req.question, top_k=req.top_k)
        return SearchResponse(
            results=[
                SearchResultItem(
                    title=r.title,
                    url=r.url,
                    text=r.text,
                    score=r.score,
                )
                for r in results
            ]
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
