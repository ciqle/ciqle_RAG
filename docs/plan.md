# ciqle_RAG — 项目开发计划

> Confluence → Qdrant RAG 全量同步与检索系统

---

## 一、项目目标

基于 LangChain 框架，构建一个将 Atlassian Confluence Space 中所有文章同步到 Qdrant 向量数据库的 RAG 应用，具体目标：

1. **全量导入**：一次性将指定 Confluence Space 下所有页面导入向量库
2. **每日增量同步**：检测 Confluence 页面的变更（新增/修改/删除），保持向量库与 Confluence 完全同步
3. **高召回率检索**：使用 Multi-Query + Hybrid Search + Re-ranking 全家桶方案
4. **多种交互界面**：REST API（FastAPI）+ CLI + Web UI（Gradio）

---

## 二、技术选型

| 组件 | 选型 | 说明 |
|------|------|------|
| 框架 | LangChain | 主框架，串联各组件 |
| Embedding 模型 | `bge-m3` via Ollama | 多语言，1024 维，支持中英文混合 |
| Sparse 向量 | `fastembed` BM25 | Qdrant 官方推荐的稀疏向量方案 |
| Re-ranker | `bge-reranker-v2-m3` via FlagEmbedding | 本地运行，M4 Max 完全够用 |
| 向量数据库 | Qdrant 192.168.5.20:6333 | 支持 hybrid search（稠密+稀疏） |
| LLM | `qwen3-8b-awq` via vLLM | OpenAI-compatible，192.168.5.55:30800/v1 |
| Confluence 访问 | `atlassian-python-api` | API Token + 邮箱认证 |
| REST API | FastAPI + uvicorn | 异步高性能 |
| Web UI | Gradio | 快速构建，适合工具类应用 |
| CLI | Click | 命令行工具 |
| 定时任务 | APScheduler | 每日定时同步 |
| 配置管理 | pydantic-settings + python-dotenv | .env 文件管理 |
| Python 环境 | conda env: `RAG`，Python 3.11 | |

### 关键技术注意事项

- **Qwen3 thinking 模式**：vLLM 返回的响应中包含 `<think>...</think>` 标签，需在 LangChain Output Parser 中过滤
- **bge-m3 via Ollama**：embed 接口，非 chat 接口
- **Re-ranker**：FlagEmbedding 的 `FlagReranker`，首次运行会从 HuggingFace 下载 `BAAI/bge-reranker-v2-m3`（约 1.1GB），建议提前下载
- **Qdrant Hybrid Search**：使用 `NamedVector` 同时存储 dense 和 sparse 向量，查询时融合（RRF）

---

## 三、系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        数据摄取管道 (Ingestion Pipeline)          │
│                                                                 │
│  Confluence API → 页面提取 → HTML清洗 → Parent-Child Chunking    │
│       ↓                                                         │
│  [dense: bge-m3] + [sparse: BM25/fastembed]                     │
│       ↓                                                         │
│  Qdrant Collection (confluence_pages)                           │
│       ↓                                                         │
│  Sync State DB (SQLite，记录 page_id + version + last_modified)   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        检索管道 (Retrieval Pipeline)             │
│                                                                 │
│  用户 Query                                                     │
│      ↓                                                          │
│  Multi-Query Expansion (qwen3, 生成3个变体)                      │
│      ↓                                                          │
│  Hybrid Search × 3 queries → RRF 融合                           │
│  (dense bge-m3 + sparse BM25 → Qdrant)                         │
│      ↓                                                          │
│  Re-ranking (bge-reranker-v2-m3, Top-K)                         │
│      ↓                                                          │
│  Parent Doc Retrieval (用 child chunk 找 parent context)         │
│      ↓                                                          │
│  LLM Generation (qwen3-8b-awq)                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Parent-Child Chunking 策略

- **Parent chunk**：1000 tokens，包含完整上下文，存储在 Qdrant payload 中
- **Child chunk**：200 tokens（50 overlap），用于 embedding 匹配（更精确）
- 检索时以 child chunk 找相似度，返回 parent chunk 给 LLM，兼顾精准召回和上下文完整性

---

## 四、项目目录结构

```
ciqle_RAG/
├── docs/
│   └── plan.md                    # 本文档
├── src/
│   ├── config.py                  # 全局配置（pydantic-settings）
│   ├── confluence/
│   │   ├── __init__.py
│   │   ├── loader.py              # Confluence 页面加载（atlassian-python-api）
│   │   └── sync.py                # 增量同步逻辑（diff + upsert + delete）
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── chunker.py             # Parent-Child 文档分块
│   │   └── indexer.py             # 向量化 + 写入 Qdrant
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── embedder.py            # bge-m3 Ollama embedding 封装
│   │   ├── hybrid_search.py       # Qdrant hybrid search 封装
│   │   ├── multi_query.py         # LangChain MultiQueryRetriever
│   │   └── reranker.py            # FlagEmbedding bge-reranker-v2-m3
│   ├── rag/
│   │   ├── __init__.py
│   │   └── chain.py               # RAG chain（with think-tag 过滤）
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py                 # FastAPI 应用入口
│   │   └── routes/
│   │       ├── query.py           # POST /query, POST /search
│   │       └── admin.py           # POST /sync, GET /status
│   └── ui/
│       ├── __init__.py
│       └── app.py                 # Gradio Web UI
├── cli/
│   ├── __init__.py
│   └── main.py                    # Click CLI (ingest/sync/query/serve)
├── scheduler/
│   └── daily_sync.py              # APScheduler 每日 02:00 自动同步
├── data/
│   └── sync_state.db              # SQLite 同步状态库（.gitignore）
├── tests/
│   ├── test_loader.py
│   ├── test_retrieval.py
│   └── test_rag.py
├── .env.example                   # 环境变量模板
├── .gitignore
├── environment.yml                # Conda 环境定义
├── requirements.txt               # pip 依赖
└── README.md
```

---

## 五、Confluence 同步策略

### 全量同步（首次）
1. 通过 Confluence REST API 获取指定 Space 下所有页面（分页）
2. 提取内容：title、body（storage format HTML）、version、last_modified、URL
3. 清洗 HTML（BeautifulSoup）→ 纯文本
4. Parent-Child 分块 → 向量化 → 写入 Qdrant
5. 记录 `{page_id, version, last_modified}` 到 SQLite

### 增量同步（每日）
1. 从 Confluence 获取 Space 下所有页面的 `{id, version, last_modified}`（轻量）
2. 与 SQLite 本地状态对比：
   - **新增页面**：全量处理 + 写入 Qdrant + 更新 SQLite
   - **修改页面**（version/last_modified 变化）：删除旧 chunks → 重新处理 + 写入
   - **删除页面**（本地有记录但 Confluence 已无）：从 Qdrant 删除 + 更新 SQLite
3. 记录同步日志

### Qdrant Collection 设计
```python
Collection: "confluence_pages"
Vectors:
  - dense:  size=1024, distance=Cosine  # bge-m3
  - sparse: (BM25 via fastembed)        # keyword matching
Payload:
  - page_id: str
  - chunk_id: str
  - chunk_type: "parent" | "child"
  - parent_id: str (child chunks 指向 parent)
  - title: str
  - url: str
  - space_key: str
  - last_modified: str
  - text: str (完整文本)
```

---

## 六、API 接口设计

### REST API (FastAPI)

```
POST /api/v1/query
  Body: { "question": str, "top_k": int = 5, "stream": bool = false }
  Response: { "answer": str, "sources": [...] }

POST /api/v1/search
  Body: { "query": str, "top_k": int = 10 }
  Response: { "results": [{ "content": str, "metadata": {...}, "score": float }] }

POST /api/v1/admin/sync
  Body: { "full": bool = false }
  Response: { "job_id": str, "status": "started" }

GET  /api/v1/admin/sync/status
  Response: { "last_sync": str, "total_pages": int, "status": str }

GET  /api/v1/health
  Response: { "status": "ok", "qdrant": bool, "ollama": bool, "llm": bool }
```

### CLI 命令

```bash
python -m cli ingest          # 全量导入
python -m cli sync            # 增量同步
python -m cli query "问题"    # 单次查询
python -m cli serve           # 启动 FastAPI + Gradio
python -m cli scheduler       # 启动定时任务守护进程
```

---

## 七、开发阶段划分

### Phase 1：环境搭建与基础验证
- [ ] 创建 conda env `RAG`，安装所有依赖
- [ ] 验证 bge-m3 Ollama embedding
- [ ] 验证 Qdrant 连接 + 写入/读取
- [ ] 验证 qwen3-8b-awq LLM 调用 + think-tag 过滤

### Phase 2：数据摄取管道
- [ ] Confluence Loader（API 认证 + 全量页面获取）
- [ ] HTML 清洗 + 元数据提取
- [ ] Parent-Child Chunker
- [ ] Qdrant Indexer（dense + sparse）
- [ ] SQLite 同步状态管理
- [ ] CLI `ingest` 命令

### Phase 3：增量同步
- [ ] Diff 检测逻辑
- [ ] 增量 upsert/delete
- [ ] CLI `sync` 命令
- [ ] APScheduler 定时任务

### Phase 4：检索管道
- [ ] Hybrid Search 封装
- [ ] Multi-Query Retriever
- [ ] Re-ranker（bge-reranker-v2-m3）
- [ ] Parent Doc 召回
- [ ] RAG Chain（with Qwen3 think-tag 过滤）

### Phase 5：接口层
- [ ] FastAPI REST API
- [ ] Gradio Web UI
- [ ] CLI `query` / `serve` 命令

### Phase 6：测试与文档
- [ ] 单元测试 / 集成测试
- [ ] README 完善

---

## 八、.env 配置项

```ini
# Confluence
CONFLUENCE_URL=https://mingh.atlassian.net/wiki
CONFLUENCE_EMAIL=your-email@example.com
CONFLUENCE_API_TOKEN=your-api-token
CONFLUENCE_SPACE_KEY=~7120206517c0bdcce7440ea75b956071659b14

# Qdrant
QDRANT_HOST=192.168.5.20
QDRANT_HTTP_PORT=6333
QDRANT_GRPC_PORT=6334
QDRANT_COLLECTION=confluence_pages

# Ollama (Embedding)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=bge-m3

# LLM (vLLM OpenAI-compatible)
LLM_BASE_URL=http://192.168.5.55:30800/v1
LLM_API_KEY=dummy
LLM_MODEL=qwen3-8b-awq
LLM_TEMPERATURE=0.1

# Re-ranker
RERANKER_MODEL=BAAI/bge-reranker-v2-m3

# App
APP_HOST=0.0.0.0
APP_PORT=8000
SYNC_CRON=0 2 * * *
LOG_LEVEL=INFO
```
