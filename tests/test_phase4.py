"""Tests for Phase 4: HybridSearcher, Reranker, and RAGChain."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Qdrant availability check
# ---------------------------------------------------------------------------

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
# Helper: build a SearchResult
# ---------------------------------------------------------------------------

def _make_result(chunk_id="c1", page_id="p1", score=0.9):
    from src.retrieval.hybrid_search import SearchResult

    return SearchResult(
        chunk_id=chunk_id,
        parent_id="parent1",
        text="Test text content for retrieval.",
        parent_text="Full parent text content for LLM context.",
        page_id=page_id,
        title="Test Page",
        url="http://example.com/page",
        breadcrumb="Space > Test Page",
        score=score,
        last_modified="2024-01-01T00:00:00Z",
    )


# ---------------------------------------------------------------------------
# HybridSearcher (requires real Qdrant + Ollama + BM25 model)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not qdrant_available, reason="Qdrant not available at 192.168.5.20:6333")
def test_hybrid_searcher_returns_list_of_search_results():
    from src.retrieval.hybrid_search import HybridSearcher, SearchResult

    searcher = HybridSearcher()
    results = searcher.search("test query", top_k=5)

    assert isinstance(results, list)
    for r in results:
        assert isinstance(r, SearchResult)
        assert isinstance(r.score, float)
        assert isinstance(r.chunk_id, str)


# ---------------------------------------------------------------------------
# Reranker (CrossEncoder mocked to avoid loading 1.1 GB model)
# ---------------------------------------------------------------------------

def test_reranker_reranks_results_by_score():
    results = [_make_result("c1", score=0.5), _make_result("c2", score=0.3)]

    with patch("sentence_transformers.CrossEncoder") as MockCE:
        mock_model = MockCE.return_value
        # c1 gets higher raw score → should rank first after sigmoid
        mock_model.predict.return_value = np.array([2.0, 1.0])

        from src.retrieval.reranker import Reranker
        reranker = Reranker()
        reranked = reranker.rerank("test query", results, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].score >= reranked[1].score


def test_reranker_top_k_limits_output():
    results = [_make_result(f"c{i}", score=float(i) * 0.1) for i in range(5)]

    with patch("sentence_transformers.CrossEncoder") as MockCE:
        MockCE.return_value.predict.return_value = np.array([5.0, 4.0, 3.0, 2.0, 1.0])

        from src.retrieval.reranker import Reranker
        reranker = Reranker()
        reranked = reranker.rerank("test query", results, top_k=3)

    assert len(reranked) == 3


def test_reranker_empty_input_returns_empty():
    with patch("sentence_transformers.CrossEncoder"):
        from src.retrieval.reranker import Reranker
        reranker = Reranker()
        reranked = reranker.rerank("test query", [], top_k=5)

    assert reranked == []


def test_reranker_scores_normalized_between_0_and_1():
    results = [_make_result("c1"), _make_result("c2")]

    with patch("sentence_transformers.CrossEncoder") as MockCE:
        # Large positive and large negative raw scores
        MockCE.return_value.predict.return_value = np.array([10.0, -10.0])

        from src.retrieval.reranker import Reranker
        reranker = Reranker()
        reranked = reranker.rerank("test query", results, top_k=2)

    for r in reranked:
        assert 0.0 <= r.score <= 1.0


def test_reranker_predict_called_with_correct_pairs():
    results = [_make_result("c1"), _make_result("c2")]
    query = "my test query"

    with patch("sentence_transformers.CrossEncoder") as MockCE:
        mock_model = MockCE.return_value
        mock_model.predict.return_value = np.array([1.0, 0.5])

        from src.retrieval.reranker import Reranker
        reranker = Reranker()
        reranker.rerank(query, results, top_k=2)

    call_args = mock_model.predict.call_args[0][0]
    assert len(call_args) == 2
    for pair in call_args:
        assert pair[0] == query
        assert isinstance(pair[1], str)


# ---------------------------------------------------------------------------
# RAGChain.query() — all heavy components mocked
# ---------------------------------------------------------------------------

def test_rag_chain_query_returns_rag_response():
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from src.rag.chain import RAGChain, RAGResponse

    mock_result = _make_result()

    with patch("src.rag.chain.MultiQueryRetriever") as MockMQ, \
         patch("src.rag.chain.Reranker") as MockReranker, \
         patch("src.rag.chain.ChatOpenAI"):

        MockMQ.return_value.retrieve.return_value = [mock_result]
        MockReranker.return_value.rerank.return_value = [mock_result]

        chain = RAGChain()

    # Replace LLM with a real Runnable so prompt | llm works correctly
    chain._llm = RunnableLambda(lambda _: AIMessage(content="Mocked answer"))

    response = chain.query("What is CI/CD?")

    assert isinstance(response, RAGResponse)
    assert response.answer == "Mocked answer"
    assert response.num_retrieved == 1
    assert response.num_reranked == 1
    assert len(response.sources) == 1


def test_rag_chain_query_extracts_sources():
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from src.rag.chain import RAGChain

    r1 = _make_result("c1", page_id="page1")
    r2 = _make_result("c2", page_id="page2")

    with patch("src.rag.chain.MultiQueryRetriever") as MockMQ, \
         patch("src.rag.chain.Reranker") as MockReranker, \
         patch("src.rag.chain.ChatOpenAI"):

        MockMQ.return_value.retrieve.return_value = [r1, r2]
        MockReranker.return_value.rerank.return_value = [r1, r2]

        chain = RAGChain()

    chain._llm = RunnableLambda(lambda _: AIMessage(content="Two sources answer"))
    response = chain.query("multi-source question")

    assert len(response.sources) == 2
    page_ids = {s["page_id"] for s in response.sources}
    assert page_ids == {"page1", "page2"}


def test_rag_chain_strips_think_tags():
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from src.rag.chain import RAGChain

    mock_result = _make_result()

    with patch("src.rag.chain.MultiQueryRetriever") as MockMQ, \
         patch("src.rag.chain.Reranker") as MockReranker, \
         patch("src.rag.chain.ChatOpenAI"):

        MockMQ.return_value.retrieve.return_value = [mock_result]
        MockReranker.return_value.rerank.return_value = [mock_result]

        chain = RAGChain()

    chain._llm = RunnableLambda(
        lambda _: AIMessage(content="<think>internal reasoning</think>Clean answer")
    )
    response = chain.query("question with think tags")

    assert "<think>" not in response.answer
    assert response.answer == "Clean answer"


def test_rag_chain_deduplicates_sources_by_page_id():
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from src.rag.chain import RAGChain

    # Two chunks from the same page
    r1 = _make_result("c1", page_id="same_page")
    r2 = _make_result("c2", page_id="same_page")

    with patch("src.rag.chain.MultiQueryRetriever") as MockMQ, \
         patch("src.rag.chain.Reranker") as MockReranker, \
         patch("src.rag.chain.ChatOpenAI"):

        MockMQ.return_value.retrieve.return_value = [r1, r2]
        MockReranker.return_value.rerank.return_value = [r1, r2]

        chain = RAGChain()

    chain._llm = RunnableLambda(lambda _: AIMessage(content="Deduplicated"))
    response = chain.query("dedup test")

    # Both chunks from same page → only one source entry
    assert len(response.sources) == 1
    assert response.sources[0]["page_id"] == "same_page"
