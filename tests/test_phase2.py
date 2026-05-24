"""Tests for Phase 2: ParentChildChunker and QdrantIndexer."""
from unittest.mock import patch

import pytest

from src.indexing.chunker import ParentChildChunker

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Text long enough to produce multiple parent chunks
LONG_TEXT = "This is test content for chunking. " * 120  # ~4200 chars > PARENT_CHUNK_SIZE


def _make_page(text=None, page_id="test_page_1"):
    from src.confluence.loader import ConfluencePage

    return ConfluencePage(
        page_id=page_id,
        title="Test Page",
        text=text if text is not None else LONG_TEXT,
        raw_html="<p>test</p>",
        version=1,
        last_modified="2024-01-01T00:00:00Z",
        url="http://example.com/test",
        parent_id=None,
        breadcrumb="Space > Test Page",
        space_key="TEST",
    )


def _qdrant_available() -> bool:
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host="192.168.5.20", port=6333, timeout=2.0)
        client.get_collections()
        return True
    except Exception:
        return False


qdrant_available = _qdrant_available()


# ---------------------------------------------------------------------------
# ParentChildChunker tests
# ---------------------------------------------------------------------------

def test_chunker_long_page_produces_parents_and_children():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page(LONG_TEXT))

    parents = [c for c in chunks if c.chunk_type == "parent"]
    children = [c for c in chunks if c.chunk_type == "child"]

    assert len(parents) >= 1
    assert len(children) >= 1


def test_child_parent_id_points_to_a_parent():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page(LONG_TEXT))

    parent_ids = {c.chunk_id for c in chunks if c.chunk_type == "parent"}
    children = [c for c in chunks if c.chunk_type == "child"]

    assert len(children) > 0
    for child in children:
        assert child.parent_id in parent_ids, (
            f"child.parent_id={child.parent_id!r} not in parent_ids={parent_ids}"
        )


def test_parent_chunk_parent_id_equals_own_chunk_id():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page(LONG_TEXT))

    parents = [c for c in chunks if c.chunk_type == "parent"]
    for parent in parents:
        assert parent.parent_id == parent.chunk_id


def test_chunk_metadata_fields_populated():
    chunker = ParentChildChunker()
    page = _make_page(LONG_TEXT, page_id="meta_test_page")
    chunks = chunker.chunk_page(page)

    for chunk in chunks:
        assert chunk.page_id == "meta_test_page"
        assert chunk.title == "Test Page"
        assert chunk.url == "http://example.com/test"
        assert chunk.space_key == "TEST"
        assert chunk.last_modified == "2024-01-01T00:00:00Z"
        assert chunk.breadcrumb == "Space > Test Page"


def test_chunk_ids_are_unique():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page(LONG_TEXT))

    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_ids found"


def test_short_page_produces_single_parent_no_children():
    chunker = ParentChildChunker()
    short_text = "Short page content."
    chunks = chunker.chunk_page(_make_page(short_text, page_id="short"))

    assert len(chunks) == 1
    assert chunks[0].chunk_type == "parent"
    assert chunks[0].parent_id == chunks[0].chunk_id


def test_empty_page_returns_empty_list():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page("", page_id="empty"))
    assert chunks == []


def test_whitespace_only_page_returns_empty_list():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page("   \n\n  ", page_id="whitespace"))
    assert chunks == []


def test_chunk_text_is_non_empty():
    chunker = ParentChildChunker()
    chunks = chunker.chunk_page(_make_page(LONG_TEXT))
    for chunk in chunks:
        assert chunk.text.strip(), f"Empty text in chunk {chunk.chunk_id}"


# ---------------------------------------------------------------------------
# QdrantIndexer.ensure_collection (requires real Qdrant)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not qdrant_available, reason="Qdrant not available at 192.168.5.20:6333")
def test_ensure_collection_idempotent():
    """ensure_collection() should not raise if called twice."""
    from src.config import settings
    from src.indexing.indexer import QdrantIndexer

    with patch("src.indexing.indexer.OllamaEmbeddings"), \
         patch("src.indexing.indexer.SparseTextEmbedding"):
        indexer = QdrantIndexer(settings)
        indexer.collection = "_test_phase2_ensure_coll"

        try:
            indexer.ensure_collection()
            indexer.ensure_collection()  # idempotent — should not raise
        finally:
            indexer.drop_collection()
