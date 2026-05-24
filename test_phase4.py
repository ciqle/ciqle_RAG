"""End-to-end Phase 4 validation."""
import sys, os
sys.path.insert(0, '.')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("=== Phase 4 End-to-End Test ===\n")

# 1. Hybrid Search
print("1. Testing Hybrid Search...")
from src.retrieval.hybrid_search import HybridSearcher
searcher = HybridSearcher()
results = searcher.search('缓存穿透如何解决', top_k=5)
assert len(results) > 0, "No results"
print(f"   OK: {len(results)} results, top: [{results[0].score:.4f}] {results[0].title}")

# 2. Reranker
print("2. Testing Reranker...")
from src.retrieval.reranker import Reranker
reranker = Reranker()
reranked = reranker.rerank('缓存穿透如何解决', results, top_k=3)
assert len(reranked) > 0
print(f"   OK: reranked to {len(reranked)}, top: [{reranked[0].score:.4f}] {reranked[0].title}")

# 3. Multi-Query
print("3. Testing MultiQueryRetriever...")
from src.retrieval.multi_query import MultiQueryRetriever
retriever = MultiQueryRetriever(searcher=searcher)
mq_results = retriever.retrieve('ThreadLocal 内存泄漏原因', top_k=10)
assert len(mq_results) > 0
print(f"   OK: {len(mq_results)} results via multi-query")

# 4. Full RAG Chain
print("4. Testing RAG Chain (full end-to-end)...")
from src.rag.chain import RAGChain
chain = RAGChain()
response = chain.query('缓存穿透和缓存雪崩的区别是什么？如何解决？', top_k=3)
assert response.answer, "Empty answer"
assert len(response.sources) > 0, "No sources"
print(f"   OK: {response.num_retrieved} retrieved, {len(response.sources)} sources")
print(f"   Answer preview: {response.answer[:150]}...")

print("\n=== All Phase 4 Tests PASSED ===")
