# ciqle_RAG

Confluence → Qdrant RAG system with hybrid search, re-ranking, and multi-query expansion.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   Ingestion Pipeline                             │
│                                                                 │
│  Confluence API → Page Extraction → HTML Clean → Parent-Child   │
│       ↓                                                         │
│  [dense: bge-m3] + [sparse: BM25/fastembed]                     │
│       ↓                                                         │
│  Qdrant Collection (confluence_pages)                           │
│       ↓                                                         │
│  Sync State DB (SQLite — page_id + version + last_modified)     │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                   Retrieval Pipeline                             │
│                                                                 │
│  User Query                                                     │
│      ↓                                                          │
│  Multi-Query Expansion (qwen3, generates 3 variants)            │
│      ↓                                                          │
│  Hybrid Search × 3 queries → RRF fusion                         │
│  (dense bge-m3 + sparse BM25 → Qdrant)                          │
│      ↓                                                          │
│  Re-ranking (bge-reranker-v2-m3, Top-K)                         │
│      ↓                                                          │
│  Parent Doc Retrieval (child chunk finds parent context)        │
│      ↓                                                          │
│  LLM Generation (qwen3-8b-awq)                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Parent-Child Chunking:** Parent chunks (~1000 tokens) store full context in the payload; child chunks (~200 tokens) are embedded for precise recall. Retrieval uses child similarity, LLM receives parent context.

## Quick Start

### Prerequisites

- conda env `RAG` (Python 3.11)
- Qdrant at `192.168.5.20:6333`
- Ollama with `bge-m3` model
- vLLM at `192.168.5.55:30800/v1` (`qwen3-8b-awq`)

### Setup

```bash
conda env create -f environment.yml
conda activate RAG
cp .env.example .env
# edit .env with your Confluence credentials
```

### Commands

```bash
# Full ingest from Confluence
python -m cli.main ingest

# Incremental sync (detect changes since last run)
python -m cli.main sync

# Single query
python -m cli.main query "your question here"

# Start API server + Gradio UI
python -m cli.main serve

# Start daily scheduler (runs sync at 02:00)
python -m cli.main scheduler

# Show sync status
python -m cli.main status
```

### API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/query` | Full RAG query (retrieve + rerank + generate) |
| `POST` | `/api/search` | Hybrid vector search only (no LLM) |
| `GET`  | `/health` | Health check |

**Query request:**
```json
POST /api/query
{"question": "What is CI/CD?", "top_k": 5}
```

**Query response:**
```json
{
  "answer": "CI/CD stands for...",
  "sources": [{"title": "...", "url": "...", "page_id": "...", "score": 0.95}],
  "num_retrieved": 20,
  "num_reranked": 5
}
```

## Key Features

- **Hybrid search** — dense (bge-m3 via Ollama) + sparse (BM25 via fastembed) with RRF fusion
- **Multi-query expansion** — qwen3 generates 3 query variants to improve recall
- **Cross-encoder re-ranking** — bge-reranker-v2-m3 reorders top candidates
- **Parent-child chunking** — precise child embeddings with full parent context for LLM
- **Incremental sync** — SQLite state tracking; only changed pages are re-indexed
- **FastAPI REST API** — async, OpenAPI docs at `/docs`
- **Gradio Web UI** — served alongside the API at `/ui`

## Project Structure

```
ciqle_RAG/
├── src/
│   ├── config.py                  # pydantic-settings global config
│   ├── confluence/loader.py       # Confluence API + HTML cleaning
│   ├── indexing/
│   │   ├── chunker.py             # Parent-Child chunker
│   │   ├── indexer.py             # Qdrant upsert (dense + sparse)
│   │   └── sync_state.py          # SQLite sync state
│   ├── retrieval/
│   │   ├── hybrid_search.py       # Qdrant hybrid search + RRF
│   │   ├── multi_query.py         # Multi-query expansion
│   │   └── reranker.py            # CrossEncoder re-ranking
│   ├── rag/chain.py               # Full RAG pipeline
│   ├── api/                       # FastAPI app + routes
│   └── ui/gradio_app.py           # Gradio web UI
├── cli/main.py                    # Click CLI
├── scheduler/daily_sync.py        # APScheduler daily sync
├── tests/                         # pytest test suite
├── docs/plan.md                   # Development plan
├── environment.yml                # conda environment
└── .env.example                   # environment variable template
```

## Configuration

All settings live in `.env` (see `.env.example`). Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_HOST` | `192.168.5.20` | Qdrant server host |
| `QDRANT_HTTP_PORT` | `6333` | Qdrant HTTP port |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_EMBED_MODEL` | `bge-m3` | Embedding model |
| `LLM_BASE_URL` | `http://192.168.5.55:30800/v1` | vLLM endpoint |
| `LLM_MODEL` | `qwen3-8b-awq` | LLM model name |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Re-ranker model (downloaded on first use) |
| `CONFLUENCE_URL` | — | Confluence base URL |
| `CONFLUENCE_EMAIL` | — | Atlassian account email |
| `CONFLUENCE_API_TOKEN` | — | Atlassian API token |

## Running Tests

```bash
conda run -n RAG python -m pytest tests/ -v --tb=short
```

Tests requiring real services (Qdrant, Ollama, vLLM) are automatically skipped when those services are unavailable.
