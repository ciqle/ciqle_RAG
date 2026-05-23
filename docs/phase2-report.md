# Phase 2 完成报告 — 数据摄取管道

完成时间：2026-05-23

## 1. 实现的文件

| 文件 | 行数 | 描述 |
|------|------|------|
| `src/confluence/loader.py` | 165 | Confluence 加载器（API Token，分页，HTML 清洗，重试） |
| `src/indexing/chunker.py` | 111 | Parent-Child 分块器（parent 1200c / child 250c） |
| `src/indexing/indexer.py` | 250 | Qdrant 索引器（dense bge-m3 + sparse BM25） |
| `src/indexing/sync_state.py` | 75 | SQLite 增量同步状态管理 |
| `cli/main.py` | 160 | Click CLI（ingest + sync 命令） |

## 2. 导入结果

| 指标 | 数值 |
|------|------|
| Confluence 总页面数 | 293 |
| 成功加载页面数 | 261 |
| 加载失败页面数 | 32（空页面或权限限制，已记录到日志） |
| Parent chunks | 691 |
| Child chunks | 3,484 |
| Qdrant points 总数 | 4,175 |
| 导入耗时 | ~208 秒（3.5 分钟） |

## 3. Qdrant Collection 配置

```
Collection: confluence_pages
Dense vector:  size=1024, distance=Cosine, name="dense"
Sparse vector: BM25 via fastembed Qdrant/bm25, name="sparse"
Payload index: page_id (KEYWORD), chunk_type (KEYWORD)
```

## 4. Chunking 策略

- **Parent chunk**：1200 字符（≈1000 tokens），overlap 120
- **Child chunk**：250 字符（≈200 tokens），overlap 50
- 短页面（≤1200字符）：整页作为单一 lone parent，直接 embed，无 child
- 每个 child 存储 `parent_id` 和 `parent_text`（完整上下文），检索后直接返回给 LLM

## 5. 关键设计决策

### Parent-only 存储模式
- Child chunks：存入 Qdrant，有 dense+sparse 向量，用于相似度检索
- Parent chunks（有 child 的）：存入 Qdrant，**无向量**（全零 dense + 空 sparse），纯 payload，用于上下文召回
- 检索时必须过滤 `chunk_type = "child"`，避免全零向量污染结果

### 增量同步 SQLite
- 记录：`page_id, version, last_modified, title, indexed_at, updated_at`
- ingest --full 时同时清空 Qdrant collection + SQLite 记录

## 6. Bug 修复记录（验收后修复）

| Bug | 位置 | 描述 | 修复方式 |
|-----|------|------|---------|
| Bug-1 | cli/main.py | `ingest --full` 未清空 sync_state.db | 添加 `SyncStateDB.clear_all()`，--full 时同步调用 |
| Bug-2 | cli/main.py | 访问私有属性 `indexer._qdrant` | 添加公开方法 `QdrantIndexer.drop_collection()` |
| Bug-3 | loader.py + cli/main.py | 失败页面静默跳过，不报告 | `load_all_pages()` 返回 `(pages, failed)` 元组，CLI 报告失败数并以 exit(1) 退出 |
| Perf-1 | indexer.py | `index_chunks()` 每次调用 `ensure_collection()` | 从方法体移除调用，改为 docstring 说明，调用方负责 |
| Style-1 | loader.py | `import re` 在函数体内 | 移至模块顶层 |
| Style-2 | cli/main.py | `SyncStateDB` 未关闭 | 使用 try/finally 确保 `db.close()` |

## 7. 运行方式

```bash
# 全量导入
conda run -n RAG python -m cli.main ingest

# 强制全量重建（清空后重新导入）
conda run -n RAG python -m cli.main ingest --full

# 增量同步
conda run -n RAG python -m cli.main sync
```
