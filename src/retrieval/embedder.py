"""bge-m3 embedding wrapper via Ollama."""
from langchain_ollama import OllamaEmbeddings
from src.config import settings


def get_embeddings() -> OllamaEmbeddings:
    """Return a configured OllamaEmbeddings instance for bge-m3."""
    return OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
