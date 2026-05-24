"""Multi-query retrieval: expand query with LLM variants then merge results."""
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from loguru import logger

from src.config import settings
from src.retrieval.hybrid_search import HybridSearcher, SearchResult


MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "你是一个搜索查询优化专家。给定一个用户问题，生成{n}个不同角度的搜索查询变体，"
        "帮助找到更多相关信息。直接输出查询列表，每行一个，不要编号，不要解释。",
    ),
    ("user", "原始问题：{question}\n\n请生成{n}个搜索查询变体："),
])


def _strip_think(text: str) -> str:
    """Remove <think>...</think> tags from LLM output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class MultiQueryRetriever:
    def __init__(self, searcher: HybridSearcher = None):
        self._searcher = searcher or HybridSearcher()
        self._llm = ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=0.1,
        )
        self._query_chain = MULTI_QUERY_PROMPT | self._llm | StrOutputParser()
        logger.info("MultiQueryRetriever initialized.")

    def _generate_queries(self, question: str) -> list[str]:
        """Generate query variants using LLM."""
        n = settings.multi_query_count
        try:
            raw = self._query_chain.invoke({"question": question, "n": n})
            clean = _strip_think(raw)
            queries = [q.strip() for q in clean.split("\n") if q.strip()]
            queries = queries[:n]
            logger.debug(f"Generated {len(queries)} query variants: {queries}")
        except Exception as exc:
            logger.warning(f"Query generation failed: {exc}. Using original query only.")
            queries = []
        return [question] + queries  # always include original

    def retrieve(self, question: str, top_k: int = None) -> list[SearchResult]:
        """Retrieve with multi-query expansion and RRF merge."""
        top_k = top_k or settings.retrieval_top_k
        queries = self._generate_queries(question)

        all_results: dict[str, dict] = {}

        def rrf(rank: int, k: int = 60) -> float:
            return 1.0 / (k + rank + 1)

        for query in queries:
            try:
                results = self._searcher.search(query, top_k=top_k)
                for rank, r in enumerate(results):
                    cid = r.chunk_id
                    new_score = rrf(rank)
                    if cid in all_results:
                        all_results[cid]["score"] += new_score
                    else:
                        all_results[cid] = {"result": r, "score": new_score}
            except Exception as exc:
                logger.warning(f"Search failed for query '{query}': {exc}")

        merged = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
        final = []
        for item in merged[:top_k]:
            r = item["result"]
            r.score = item["score"]
            final.append(r)

        logger.debug(f"MultiQuery retrieved {len(final)} results for '{question[:50]}'")
        return final
