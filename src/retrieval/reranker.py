"""Cross-encoder re-ranking using sentence-transformers CrossEncoder with bge-reranker-v2-m3.

Note: FlagEmbedding >= 1.4 is incompatible with transformers >= 5.x (prepare_for_model removed).
Using sentence_transformers.CrossEncoder instead, which is compatible with transformers 5.x.
"""
import os

from loguru import logger

from src.config import settings
from src.retrieval.hybrid_search import SearchResult

# Use HF mirror for model download on first run
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


class Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder

        logger.info(f"Loading reranker model '{settings.reranker_model}'…")
        self._model = CrossEncoder(
            settings.reranker_model,
            max_length=512,
        )
        logger.info("Reranker loaded.")

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int = None
    ) -> list[SearchResult]:
        """Re-rank results using cross-encoder scores."""
        top_k = top_k or settings.rerank_top_k
        if not results:
            return results

        pairs = [[query, r.parent_text or r.text] for r in results]

        try:
            import numpy as np
            raw_scores = self._model.predict(pairs)
            # Normalize to [0, 1] with sigmoid
            scores = (1.0 / (1.0 + np.exp(-np.array(raw_scores)))).tolist()
            if isinstance(scores, float):
                scores = [scores]
        except Exception as exc:
            logger.warning(f"Reranker failed: {exc}. Returning original order.")
            return results[:top_k]

        scored = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
        reranked = []
        for score, r in scored[:top_k]:
            r.score = float(score)
            reranked.append(r)

        logger.debug(f"Reranked {len(results)} → {len(reranked)} results")
        return reranked
