"""Tests for Phase 1: Settings and service connectivity."""
import pytest


# ---------------------------------------------------------------------------
# Service availability helpers (evaluated once at collection time)
# ---------------------------------------------------------------------------

def _qdrant_available() -> bool:
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host="192.168.5.20", port=6333, timeout=2.0)
        client.get_collections()
        return True
    except Exception:
        return False


def _ollama_available() -> bool:
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


qdrant_available = _qdrant_available()
ollama_available = _ollama_available()


# ---------------------------------------------------------------------------
# Settings tests
# ---------------------------------------------------------------------------

def test_settings_instantiates():
    """Settings loads without raising (uses defaults + .env)."""
    from src.config import Settings
    s = Settings()
    assert s is not None


def test_settings_qdrant_defaults():
    from src.config import settings
    assert settings.qdrant_host == "192.168.5.20"
    assert settings.qdrant_http_port == 6333
    assert isinstance(settings.qdrant_collection, str)
    assert len(settings.qdrant_collection) > 0


def test_settings_ollama_defaults():
    from src.config import settings
    assert "bge-m3" in settings.ollama_embed_model
    assert "11434" in settings.ollama_base_url or "localhost" in settings.ollama_base_url


def test_settings_llm_defaults():
    from src.config import settings
    assert settings.llm_model == "qwen3-8b-awq"
    assert settings.llm_temperature >= 0.0
    assert settings.llm_max_tokens > 0


def test_settings_chunking_defaults():
    from src.config import settings
    assert settings.parent_chunk_size > settings.child_chunk_size
    assert settings.retrieval_top_k >= settings.rerank_top_k


def test_settings_reranker_model():
    from src.config import settings
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"


def test_settings_types():
    from src.config import settings
    assert isinstance(settings.qdrant_http_port, int)
    assert isinstance(settings.app_port, int)
    assert isinstance(settings.llm_temperature, float)
    assert isinstance(settings.retrieval_top_k, int)


# ---------------------------------------------------------------------------
# Connection tests (skipped when services unavailable)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not qdrant_available, reason="Qdrant not available at 192.168.5.20:6333")
def test_qdrant_connection():
    from qdrant_client import QdrantClient
    from src.config import settings

    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_http_port,
        check_compatibility=False,
    )
    result = client.get_collections()
    assert result is not None
    assert hasattr(result, "collections")


@pytest.mark.skipif(not ollama_available, reason="Ollama not available at localhost:11434")
def test_ollama_connection():
    from langchain_ollama import OllamaEmbeddings
    from src.config import settings

    embeddings = OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    vec = embeddings.embed_query("test")
    assert isinstance(vec, list)
    assert len(vec) == 1024
