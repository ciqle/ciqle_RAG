"""Qdrant vector indexer: dense (bge-m3) + sparse (BM25) vectors."""
import os
import time
from typing import Any

# Use HF mirror if HuggingFace is unreachable (fastembed model download)
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from fastembed import SparseTextEmbedding
from langchain_ollama import OllamaEmbeddings
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    NamedSparseVector,
    NamedVector,
    PayloadSchemaType,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from tqdm import tqdm

from src.indexing.chunker import DocumentChunk


class QdrantIndexer:
    DENSE_VECTOR = "dense"
    SPARSE_VECTOR = "sparse"
    BM25_MODEL = "Qdrant/bm25"

    def __init__(self, settings):
        self.settings = settings
        self.collection = settings.qdrant_collection

        self._qdrant = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_http_port,
            check_compatibility=False,
        )

        self._embedder = OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )

        logger.info(f"Loading BM25 sparse model '{self.BM25_MODEL}'…")
        self._sparse_model = SparseTextEmbedding(model_name=self.BM25_MODEL)
        logger.info("QdrantIndexer ready.")

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create collection if it does not exist."""
        existing = {c.name for c in self._qdrant.get_collections().collections}
        if self.collection in existing:
            logger.info(f"Collection '{self.collection}' already exists.")
            return

        from qdrant_client.models import VectorsConfig
        self._qdrant.create_collection(
            collection_name=self.collection,
            vectors_config={
                self.DENSE_VECTOR: VectorParams(size=1024, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                self.SPARSE_VECTOR: SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                ),
            },
        )
        # Index payload fields for filtering
        for field, schema in [
            ("page_id", PayloadSchemaType.KEYWORD),
            ("chunk_type", PayloadSchemaType.KEYWORD),
        ]:
            self._qdrant.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=schema,
            )
        logger.info(f"Collection '{self.collection}' created.")

    def drop_collection(self) -> None:
        """Drop the entire Qdrant collection (used for full rebuild)."""
        try:
            self._qdrant.delete_collection(self.collection)
            logger.info(f"Collection '{self.collection}' dropped.")
        except Exception as exc:
            logger.warning(f"Could not drop collection '{self.collection}': {exc}")

    def get_collection_info(self) -> dict:
        info = self._qdrant.get_collection(self.collection)
        return {
            "name": self.collection,
            "points_count": info.points_count,
            "status": str(info.status),
        }

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: list[DocumentChunk], batch_size: int = 50) -> None:
        """Embed child chunks and upsert all chunks (parents + children) to Qdrant.
        
        Caller must invoke ensure_collection() before calling this method.
        """
        # Separate parents and children
        parents: dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks if c.chunk_type == "parent"}
        children = [c for c in chunks if c.chunk_type == "child"]

        # If a page has no children (short page), embed the parent itself
        parent_ids_with_children = {c.parent_id for c in children}
        lone_parents = [p for pid, p in parents.items() if pid not in parent_ids_with_children]

        embed_targets = children + lone_parents  # chunks that get vectors

        total_batches = (len(embed_targets) + batch_size - 1) // batch_size
        logger.info(
            f"Indexing {len(embed_targets)} embed-targets "
            f"({len(children)} children + {len(lone_parents)} lone parents) "
            f"in {total_batches} batches."
        )

        for batch_idx in tqdm(range(total_batches), desc="Indexing batches", unit="batch"):
            batch = embed_targets[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            texts = [c.text for c in batch]

            # Dense embeddings
            dense_vecs = self._embed_with_retry(texts)

            # Sparse BM25 embeddings
            sparse_results = list(self._sparse_model.embed(texts))

            points: list[PointStruct] = []
            for chunk, dense, sparse_emb in zip(batch, dense_vecs, sparse_results):
                parent = parents.get(chunk.parent_id)
                parent_text = parent.text if parent else chunk.text

                payload: dict[str, Any] = {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "chunk_type": chunk.chunk_type,
                    "text": chunk.text,
                    "parent_text": parent_text,
                    "page_id": chunk.page_id,
                    "title": chunk.title,
                    "url": chunk.url,
                    "breadcrumb": chunk.breadcrumb,
                    "space_key": chunk.space_key,
                    "last_modified": chunk.last_modified,
                }

                sparse_vec = SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist(),
                )

                points.append(
                    PointStruct(
                        id=chunk.chunk_id,
                        vector={
                            self.DENSE_VECTOR: dense,
                            self.SPARSE_VECTOR: sparse_vec,
                        },
                        payload=payload,
                    )
                )

            self._qdrant.upsert(collection_name=self.collection, points=points, wait=True)

        # Also upsert parent chunks that have children (no vector, payload only)
        parents_with_children = [p for pid, p in parents.items() if pid in parent_ids_with_children]
        if parents_with_children:
            logger.info(f"Upserting {len(parents_with_children)} parent payload-only points…")
            parent_points: list[PointStruct] = []
            for p in parents_with_children:
                payload = {
                    "chunk_id": p.chunk_id,
                    "parent_id": p.parent_id,
                    "chunk_type": "parent",
                    "text": p.text,
                    "parent_text": p.text,
                    "page_id": p.page_id,
                    "title": p.title,
                    "url": p.url,
                    "breadcrumb": p.breadcrumb,
                    "space_key": p.space_key,
                    "last_modified": p.last_modified,
                }
                # Parent chunks use a zero dense vector to satisfy collection schema
                zero_vec = [0.0] * 1024
                sparse_vec = SparseVector(indices=[], values=[])
                parent_points.append(
                    PointStruct(
                        id=p.chunk_id,
                        vector={
                            self.DENSE_VECTOR: zero_vec,
                            self.SPARSE_VECTOR: sparse_vec,
                        },
                        payload=payload,
                    )
                )
                if len(parent_points) >= 100:
                    self._qdrant.upsert(
                        collection_name=self.collection, points=parent_points, wait=True
                    )
                    parent_points = []
            if parent_points:
                self._qdrant.upsert(
                    collection_name=self.collection, points=parent_points, wait=True
                )

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def delete_by_page_id(self, page_id: str) -> None:
        """Delete all chunks belonging to a given page."""
        self._qdrant.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="page_id", match=MatchValue(value=page_id))]
            ),
        )
        logger.debug(f"Deleted all chunks for page_id={page_id}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _embed_with_retry(self, texts: list[str], retries: int = 3) -> list[list[float]]:
        for attempt in range(retries):
            try:
                return self._embedder.embed_documents(texts)
            except Exception as exc:
                if attempt == retries - 1:
                    raise
                wait = 2.0 * (2 ** attempt)
                logger.warning(f"Embedding attempt {attempt + 1} failed: {exc}. Retry in {wait:.1f}s…")
                time.sleep(wait)
        raise RuntimeError("unreachable")
