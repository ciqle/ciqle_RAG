"""Shared pytest fixtures for ciqle_RAG test suite."""
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mock_rag_chain():
    """MagicMock that mimics RAGChain behaviour."""
    from src.rag.chain import RAGResponse
    from src.retrieval.hybrid_search import SearchResult

    mock_chain = MagicMock()
    mock_chain.query.return_value = RAGResponse(
        answer="Test answer",
        sources=[
            {"title": "Test Page", "url": "http://example.com/page1", "page_id": "1", "score": 0.9}
        ],
        query_variants=[],
        num_retrieved=5,
        num_reranked=2,
    )
    mock_chain.search_only.return_value = [
        SearchResult(
            chunk_id="c1",
            parent_id="p1",
            text="Test text content",
            parent_text="Test parent text",
            page_id="1",
            title="Test Page",
            url="http://example.com/page1",
            breadcrumb="Space > Test Page",
            score=0.9,
            last_modified="2024-01-01T00:00:00",
        )
    ]
    return mock_chain


@pytest.fixture
def sample_pages():
    """Two fake ConfluencePage objects for testing."""
    from src.confluence.loader import ConfluencePage

    return [
        ConfluencePage(
            page_id="page_001",
            title="Getting Started",
            text="This is the first test page content with some text.",
            raw_html="<p>This is the first test page content with some text.</p>",
            version=1,
            last_modified="2024-01-01T00:00:00Z",
            url="http://example.com/page1",
            parent_id=None,
            breadcrumb="MySpace > Getting Started",
            space_key="TEST",
        ),
        ConfluencePage(
            page_id="page_002",
            title="Advanced Guide",
            text=("This is the second test page. " * 80),  # long text for chunking
            raw_html="<p>This is the second test page.</p>",
            version=2,
            last_modified="2024-02-01T00:00:00Z",
            url="http://example.com/page2",
            parent_id="page_001",
            breadcrumb="MySpace > Getting Started > Advanced Guide",
            space_key="TEST",
        ),
    ]


@pytest.fixture
def sample_chunks():
    """One parent + one child DocumentChunk for testing."""
    from src.indexing.chunker import DocumentChunk

    parent = DocumentChunk(
        chunk_id="parent_chunk_1",
        parent_id="parent_chunk_1",
        chunk_type="parent",
        text="Parent chunk text content used for LLM context window.",
        page_id="page_001",
        title="Getting Started",
        url="http://example.com/page1",
        breadcrumb="MySpace > Getting Started",
        space_key="TEST",
        last_modified="2024-01-01T00:00:00Z",
    )
    child = DocumentChunk(
        chunk_id="child_chunk_1",
        parent_id="parent_chunk_1",
        chunk_type="child",
        text="Child chunk for embedding.",
        page_id="page_001",
        title="Getting Started",
        url="http://example.com/page1",
        breadcrumb="MySpace > Getting Started",
        space_key="TEST",
        last_modified="2024-01-01T00:00:00Z",
    )
    return [parent, child]
