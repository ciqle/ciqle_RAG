"""RAG chain: Multi-Query + Hybrid Search + Re-ranking + LLM generation."""
import re
from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from loguru import logger

from src.config import settings
from src.retrieval.hybrid_search import SearchResult
from src.retrieval.multi_query import MultiQueryRetriever
from src.retrieval.reranker import Reranker


RAG_SYSTEM_PROMPT = """你是一个智能助手，基于提供的文档内容回答用户问题。

请遵循以下原则：
1. 只基于提供的文档内容回答，不要凭空猜测
2. 如果文档中没有相关信息，请明确说明"根据现有文档，无法找到相关信息"
3. 引用来源时，使用文档标题
4. 回答要简洁、准确、有条理
5. 如果用户问题涉及多个文档，综合多个文档内容回答

参考文档：
{context}"""

RAG_HUMAN_PROMPT = "{question}"


def _strip_think(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning tags."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _format_context(results: list[SearchResult]) -> str:
    """Format search results into context string for LLM."""
    if not results:
        return "（未找到相关文档）"

    parts = []
    seen_pages: set[str] = set()
    for i, r in enumerate(results, 1):
        if r.page_id in seen_pages:
            continue
        seen_pages.add(r.page_id)
        parts.append(
            f"【文档{i}】{r.title}\n"
            f"来源：{r.url}\n"
            f"内容：{r.parent_text[:1500]}\n"
        )

    return "\n---\n".join(parts)


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict]   # [{title, url, page_id, score}]
    query_variants: list[str]
    num_retrieved: int
    num_reranked: int = 0


class RAGChain:
    def __init__(self):
        self._retriever = MultiQueryRetriever()
        self._reranker = Reranker()
        self._llm = ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", RAG_HUMAN_PROMPT),
        ])
        logger.info("RAGChain initialized.")

    def query(self, question: str, top_k: int = None) -> RAGResponse:
        """Full RAG pipeline: retrieve → rerank → generate."""
        top_k = top_k or settings.rerank_top_k

        logger.info(f"RAG query: {question!r}")
        candidates = self._retriever.retrieve(question, top_k=settings.retrieval_top_k)
        logger.info(f"Retrieved {len(candidates)} candidates")

        reranked = self._reranker.rerank(question, candidates, top_k=top_k)
        logger.info(f"Re-ranked to {len(reranked)} results")

        context = _format_context(reranked)

        chain = self._prompt | self._llm
        raw_response = chain.invoke({"context": context, "question": question})
        raw_text = (
            raw_response.content
            if hasattr(raw_response, "content")
            else str(raw_response)
        )
        answer = _strip_think(raw_text)

        sources = []
        seen: set[str] = set()
        for r in reranked:
            if r.page_id not in seen:
                seen.add(r.page_id)
                sources.append({
                    "title": r.title,
                    "url": r.url,
                    "page_id": r.page_id,
                    "score": round(r.score, 4),
                })

        return RAGResponse(
            answer=answer,
            sources=sources,
            query_variants=[],
            num_retrieved=len(candidates),
            num_reranked=len(reranked),
        )

    def search_only(self, query: str, top_k: int = None) -> list[SearchResult]:
        """Retrieve and re-rank without LLM generation (for search API)."""
        top_k = top_k or settings.retrieval_top_k
        candidates = self._retriever.retrieve(query, top_k=top_k)
        return self._reranker.rerank(query, candidates, top_k=top_k)
