"""Qdrant hybrid search: dense (bge-m3) + sparse (BM25) with RRF fusion."""
from dataclasses import dataclass

from fastembed import SparseTextEmbedding
from langchain_ollama import OllamaEmbeddings
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    NamedVector,
    NamedSparseVector,
    SparseVector,
    FusionQuery,
    Prefetch,
    Fusion,
)
from src.config import settings


@dataclass
class SearchResult:
    chunk_id: str
    parent_id: str
    text: str           # child chunk text
    parent_text: str    # full parent context
    page_id: str
    title: str
    url: str
    breadcrumb: str
    score: float
    last_modified: str


class HybridSearcher:
    BM25_MODEL = "Qdrant/bm25"
    DENSE_VECTOR = "dense"
    SPARSE_VECTOR = "sparse"

    def __init__(self):
        self._client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_http_port,
            check_compatibility=False,
        )
        self._embedder = OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )
        self._sparse_model = SparseTextEmbedding(model_name=self.BM25_MODEL)
        logger.info("HybridSearcher initialized.")

    def _to_search_results(self, points) -> list[SearchResult]:
        results = []
        for r in points:
            p = r.payload
            results.append(SearchResult(
                chunk_id=p.get("chunk_id", ""),
                parent_id=p.get("parent_id", ""),
                text=p.get("text", ""),
                parent_text=p.get("parent_text", p.get("text", "")),
                page_id=p.get("page_id", ""),
                title=p.get("title", ""),
                url=p.get("url", ""),
                breadcrumb=p.get("breadcrumb", ""),
                score=r.score,
                last_modified=p.get("last_modified", ""),
            ))
        return results

    def search(self, query: str, top_k: int = 20) -> list[SearchResult]:
        """Hybrid search with RRF fusion, filtered to child chunks only."""
        dense_vec = self._embedder.embed_query(query)

        sparse_emb = list(self._sparse_model.embed([query]))[0]
        sparse_vec = SparseVector(
            indices=sparse_emb.indices.tolist(),
            values=sparse_emb.values.tolist(),
        )

        child_filter = Filter(
            must=[FieldCondition(key="chunk_type", match=MatchValue(value="child"))]
        )

        try:
            points = self._client.query_points(
                collection_name=settings.qdrant_collection,
                prefetch=[
                    Prefetch(
                        query=dense_vec,
                        using=self.DENSE_VECTOR,
                        limit=top_k * 2,
                        filter=child_filter,
                    ),
                    Prefetch(
                        query=sparse_vec,
                        using=self.SPARSE_VECTOR,
                        limit=top_k * 2,
                        filter=child_filter,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            ).points
            return self._to_search_results(points)

        except Exception as exc:
            logger.warning(f"query_points FusionQuery failed ({exc}), falling back to manual RRF.")
            return self._search_manual_rrf(dense_vec, sparse_vec, child_filter, top_k)

    def _search_manual_rrf(self, dense_vec, sparse_vec, child_filter, top_k: int) -> list[SearchResult]:
        """Fallback: separate dense + sparse searches merged with manual RRF."""

        def rrf_score(rank: int, k: int = 60) -> float:
            return 1.0 / (k + rank + 1)

        dense_results = self._client.search(
            collection_name=settings.qdrant_collection,
            query_vector=NamedVector(name=self.DENSE_VECTOR, vector=dense_vec),
            query_filter=child_filter,
            limit=top_k * 2,
            with_payload=True,
        )
        sparse_results = self._client.search(
            collection_name=settings.qdrant_collection,
            query_vector=NamedSparseVector(name=self.SPARSE_VECTOR, vector=sparse_vec),
            query_filter=child_filter,
            limit=top_k * 2,
            with_payload=True,
        )

        scores: dict[str, dict] = {}
        for rank, r in enumerate(dense_results):
            cid = r.payload.get("chunk_id", str(r.id))
            scores[cid] = {"result": r, "score": rrf_score(rank)}
        for rank, r in enumerate(sparse_results):
            cid = r.payload.get("chunk_id", str(r.id))
            if cid in scores:
                scores[cid]["score"] += rrf_score(rank)
            else:
                scores[cid] = {"result": r, "score": rrf_score(rank)}

        sorted_items = sorted(scores.values(), key=lambda x: x["score"], reverse=True)[:top_k]

        results = []
        for item in sorted_items:
            r = item["result"]
            p = r.payload
            results.append(SearchResult(
                chunk_id=p.get("chunk_id", ""),
                parent_id=p.get("parent_id", ""),
                text=p.get("text", ""),
                parent_text=p.get("parent_text", p.get("text", "")),
                page_id=p.get("page_id", ""),
                title=p.get("title", ""),
                url=p.get("url", ""),
                breadcrumb=p.get("breadcrumb", ""),
                score=item["score"],
                last_modified=p.get("last_modified", ""),
            ))
        return results
