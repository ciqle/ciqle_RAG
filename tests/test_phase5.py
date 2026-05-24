"""Tests for Phase 5: FastAPI endpoints and Gradio UI."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_mock_chain():
    """Return a MagicMock that mimics RAGChain behaviour."""
    from src.rag.chain import RAGResponse
    from src.retrieval.hybrid_search import SearchResult

    mock_chain = MagicMock()

    mock_chain.query.return_value = RAGResponse(
        answer="这是一个测试答案。",
        sources=[
            {"title": "Test Page", "url": "https://example.com/page1", "page_id": "123", "score": 0.95}
        ],
        query_variants=[],
        num_retrieved=10,
        num_reranked=3,
    )

    mock_chain.search_only.return_value = [
        SearchResult(
            chunk_id="c1",
            parent_id="p1",
            text="Some relevant text about the topic.",
            parent_text="Full parent text content here.",
            page_id="123",
            title="Test Page",
            url="https://example.com/page1",
            breadcrumb="Space > Test Page",
            score=0.92,
            last_modified="2024-01-01T00:00:00",
        )
    ]
    return mock_chain


@pytest.fixture
def client():
    """TestClient with RAGChain mocked to avoid real Qdrant calls."""
    mock_chain = _make_mock_chain()

    # Patch the singleton in the routes module before importing the app
    with patch("src.api.routes.query._rag_chain", mock_chain):
        from src.api.app import create_app
        test_app = create_app()
        # Use lifespan=False so the lifespan doesn't try to init a real chain
        with TestClient(test_app, raise_server_exceptions=True) as c:
            yield c


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

def test_root_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_api_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /api/search
# ---------------------------------------------------------------------------

def test_search_returns_results(client):
    resp = client.post("/api/search", json={"question": "什么是CI/CD?", "top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert "results" in data
    assert isinstance(data["results"], list)
    assert len(data["results"]) >= 1
    first = data["results"][0]
    assert "title" in first
    assert "url" in first
    assert "text" in first
    assert "score" in first


def test_search_default_top_k(client):
    resp = client.post("/api/search", json={"question": "test"})
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# POST /api/query
# ---------------------------------------------------------------------------

def test_query_returns_answer_and_sources(client):
    resp = client.post("/api/query", json={"question": "什么是持续集成?", "top_k": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "sources" in data
    assert "num_retrieved" in data
    assert "num_reranked" in data
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert data["num_retrieved"] >= 0
    assert data["num_reranked"] >= 0


def test_query_default_top_k(client):
    resp = client.post("/api/query", json={"question": "test"})
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_query_chain_error_returns_500():
    mock_chain = MagicMock()
    mock_chain.query.side_effect = RuntimeError("Qdrant connection refused")

    with patch("src.api.routes.query._rag_chain", mock_chain):
        from src.api.app import create_app
        test_app = create_app()
        with TestClient(test_app, raise_server_exceptions=False) as c:
            resp = c.post("/api/query", json={"question": "test"})
    assert resp.status_code == 500
    assert "detail" in resp.json()


def test_search_chain_error_returns_500():
    mock_chain = MagicMock()
    mock_chain.search_only.side_effect = RuntimeError("Search failed")

    with patch("src.api.routes.query._rag_chain", mock_chain):
        from src.api.app import create_app
        test_app = create_app()
        with TestClient(test_app, raise_server_exceptions=False) as c:
            resp = c.post("/api/search", json={"question": "test"})
    assert resp.status_code == 500
    assert "detail" in resp.json()


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def test_gradio_create_demo():
    """create_demo() should return a gr.Blocks instance without errors."""
    # Mock chain so no real model loads
    mock_chain = _make_mock_chain()
    with patch("src.ui.gradio_app._chain", mock_chain):
        from src.ui.gradio_app import create_demo
        import gradio as gr
        demo = create_demo()
        assert isinstance(demo, gr.Blocks)
