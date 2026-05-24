import sys, os, time
sys.path.insert(0, '.')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("Step 1: Hybrid search")
from src.retrieval.hybrid_search import HybridSearcher
s = HybridSearcher()
r = s.search('缓存穿透', top_k=5)
print(f"  {len(r)} results, top: {r[0].title if r else 'none'}")

print("Step 2: Reranker")
from src.retrieval.reranker import Reranker
rr = Reranker()
ranked = rr.rerank('缓存穿透如何解决', r, top_k=3)
print(f"  {len(ranked)} reranked, top score: {ranked[0].score:.4f} - {ranked[0].title}")

print("Step 3: LLM only")
from langchain_openai import ChatOpenAI
from src.config import settings
llm = ChatOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, model=settings.llm_model, temperature=0.1, max_tokens=100)
resp = llm.invoke("缓存穿透是什么？一句话回答。/no_think")
import re
ans = re.sub(r'<think>.*?</think>', '', resp.content, flags=re.DOTALL).strip()
print(f"  LLM OK: {ans[:100]}")

print("Step 4: Full RAG chain")
from src.rag.chain import RAGChain
chain = RAGChain()
response = chain.query('缓存穿透是什么？', top_k=3)
print(f"  answer: {response.answer[:200]}")
print(f"  sources: {len(response.sources)}")

print("ALL DONE")
