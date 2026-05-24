"""验证环境连接：bge-m3 Ollama、Qdrant、qwen3 LLM"""
import sys
import re

import pytest


def _ollama_available() -> bool:
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def _qdrant_available() -> bool:
    try:
        from qdrant_client import QdrantClient
        c = QdrantClient(host="192.168.5.20", port=6333, timeout=2.0)
        c.get_collections()
        return True
    except Exception:
        return False


def _vllm_available() -> bool:
    try:
        import httpx
        r = httpx.get("http://192.168.5.55:30800/v1/models", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


ollama_available = _ollama_available()
qdrant_available = _qdrant_available()
vllm_available = _vllm_available()


@pytest.mark.skipif(not ollama_available, reason="Ollama not available at localhost:11434")
def test_ollama_embedding():
    """测试 bge-m3 embedding"""
    from langchain_ollama import OllamaEmbeddings
    embeddings = OllamaEmbeddings(
        model="bge-m3",
        base_url="http://localhost:11434"
    )
    result = embeddings.embed_query("测试中文 embedding")
    assert len(result) == 1024, f"Expected 1024 dims, got {len(result)}"
    print(f"✅ bge-m3 embedding OK: {len(result)} dims")


@pytest.mark.skipif(not qdrant_available, reason="Qdrant not available at 192.168.5.20:6333")
def test_qdrant_connection():
    """测试 Qdrant 连接"""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config import settings
    from qdrant_client import QdrantClient
    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_http_port,
        check_compatibility=settings.qdrant_check_compatibility,
    )
    collections = client.get_collections()
    print(f"✅ Qdrant OK: {len(collections.collections)} collections")


@pytest.mark.skipif(not vllm_available, reason="vLLM not available at 192.168.5.55:30800")
def test_llm_with_think_filter():
    """测试 qwen3 LLM 调用，验证 think-tag 过滤"""
    from openai import OpenAI
    client = OpenAI(
        base_url="http://192.168.5.55:30800/v1",
        api_key="dummy"
    )
    response = client.chat.completions.create(
        model="qwen3-8b-awq",
        messages=[{"role": "user", "content": "你好，用一句话介绍自己。/no_think"}],
        max_tokens=200,
        temperature=0.1
    )
    raw = response.choices[0].message.content
    # 过滤 <think>...</think> 标签
    clean = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
    print(f"✅ LLM OK, raw={repr(raw[:100])}, clean={repr(clean)}")
    assert len(clean) > 0, "Clean response should not be empty"


if __name__ == "__main__":
    print("=== Phase 1 连接验证 ===")
    errors = []
    for test in [test_ollama_embedding, test_qdrant_connection, test_llm_with_think_filter]:
        try:
            test()
        except Exception as e:
            print(f"❌ {test.__name__} FAILED: {e}")
            errors.append(e)
    if errors:
        sys.exit(1)
    print("\n✅ 所有验证通过！")
