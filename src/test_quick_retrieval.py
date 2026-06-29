"""
快速测试：验证多路召回+重排序的实际效果
"""
import sys
sys.path.append('..')

import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
import torch

# 简化导入
import importlib.util, pathlib
_recall_path = pathlib.Path(__file__).parent / "10_multi_recall_rerank.py"
_recall_spec = importlib.util.spec_from_file_location("multi_recall", _recall_path)
_recall_mod = importlib.util.module_from_spec(_recall_spec)
_recall_spec.loader.exec_module(_recall_mod)
MultiRecallRetriever = _recall_mod.MultiRecallRetriever
Reranker = _recall_mod.Reranker

from config.config import (
    EMBEDDING_MODEL_PATH, CHUNK_SIZE, CHUNK_OVERLAP,
    VECTOR_DB_PATH, RERANKER_MODEL_PATH
)


def test_retrieval():
    """测试检索效果"""
    print("=" * 60)
    print("多路召回+重排序 快速测试")
    print("=" * 60)

    # 1. 加载文档
    print("\n[1/5] 加载文档...")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_docs.txt')
    loader = TextLoader(data_path, encoding='utf-8')
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = splitter.split_documents(documents)
    print(f"   文档分块完成，共 {len(texts)} 个块")

    # 2. 加载Embedding
    print("\n[2/5] 加载Embedding模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )
    print("   Embedding模型加载完成")

    # 3. 初始化检索器
    print("\n[3/5] 初始化多路召回检索器...")
    retriever = MultiRecallRetriever(
        embeddings=embeddings,
        vector_store_path=VECTOR_DB_PATH,
        documents=texts
    )

    # 4. 初始化Reranker
    print("\n[4/5] 初始化Reranker...")
    reranker = Reranker(model_path=RERANKER_MODEL_PATH)

    # 5. 测试查询
    print("\n[5/5] 测试查询...")
    query = "什么是RAG技术？"
    print(f"\n查询问题: {query}")
    print("=" * 60)

    # 向量检索
    print("\n【方法1：向量检索】")
    vector_results = retriever.vector_search(query, top_k=3)
    for r in vector_results:
        print(f"  排名#{r.rank} | 分数: {r.score:.4f} | 内容: {r.doc.page_content[:80]}...")

    # BM25检索
    print("\n【方法2：BM25检索】")
    bm25_results = retriever.bm25_search(query, top_k=3)
    for r in bm25_results:
        print(f"  排名#{r.rank} | 分数: {r.score:.4f} | 内容: {r.doc.page_content[:80]}...")

    # 混合检索
    print("\n【方法3：混合检索】")
    hybrid_results = retriever.hybrid_search(query, top_k=3, vector_weight=0.6)
    for r in hybrid_results:
        print(f"  排名#{r.rank} | 分数: {r.score:.4f} | 内容: {r.doc.page_content[:80]}...")

    # 重排序
    print("\n【方法4：重排序】")
    rerank_results = reranker.rerank(query, hybrid_results.copy(), top_k=3)
    for r in rerank_results:
        print(f"  排名#{r.rank} | 分数: {r.score:.4f} | 内容: {r.doc.page_content[:80]}...")

    # 计算平均分数
    print("\n" + "=" * 60)
    print("平均相关性分数对比")
    print("=" * 60)

    avg_vector = sum(r.score for r in vector_results) / len(vector_results)
    avg_bm25 = sum(r.score for r in bm25_results) / len(bm25_results)
    avg_hybrid = sum(r.score for r in hybrid_results) / len(hybrid_results)
    avg_rerank = sum(r.score for r in rerank_results) / len(rerank_results)

    print(f"向量检索: {avg_vector:.4f}")
    print(f"BM25检索: {avg_bm25:.4f}")
    print(f"混合检索: {avg_hybrid:.4f}")
    print(f"重排序:   {avg_rerank:.4f}")

    # 计算提升
    if avg_vector > 0:
        hybrid_improvement = ((avg_hybrid - avg_vector) / avg_vector) * 100
        rerank_improvement = ((avg_rerank - avg_vector) / avg_vector) * 100
        print(f"\n混合检索 vs 向量检索: {hybrid_improvement:+.2f}%")
        print(f"重排序 vs 向量检索:   {rerank_improvement:+.2f}%")

    print("\n测试完成！")


if __name__ == "__main__":
    test_retrieval()
