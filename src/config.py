from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Confluence
    confluence_url: str = "https://mingh.atlassian.net/wiki"
    confluence_email: str = ""
    confluence_api_token: str = ""
    confluence_space_key: str = "~7120206517c0bdcce7440ea75b956071659b14"

    # Qdrant
    qdrant_host: str = "192.168.5.20"
    qdrant_http_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_collection: str = "confluence_pages"
    # Server is v1.15.5; skip strict version check to avoid warning
    qdrant_check_compatibility: bool = False

    # Ollama embedding
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "bge-m3"

    # LLM (vLLM OpenAI-compatible, qwen3 returns <think> tags)
    llm_base_url: str = "http://192.168.5.55:30800/v1"
    llm_api_key: str = "dummy"
    llm_model: str = "qwen3-8b-awq"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    # Re-ranker (FlagEmbedding, downloaded from HuggingFace on first run)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    sync_cron: str = "0 2 * * *"
    log_level: str = "INFO"

    # Chunking: parent for LLM context, child for embedding precision
    parent_chunk_size: int = 1000
    parent_chunk_overlap: int = 100
    child_chunk_size: int = 200
    child_chunk_overlap: int = 50

    # Retrieval
    retrieval_top_k: int = 20        # candidates before re-ranking
    rerank_top_k: int = 5            # final results after re-ranking
    multi_query_count: int = 3       # number of query variants to generate

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "case_sensitive": False}


settings = Settings()
