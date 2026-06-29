"""
示例10：多路召回 + 重排序（Reranking）

核心技术：
1. 多路召回：向量检索（FAISS）+ 关键词检索（BM25）
2. 混合检索：融合多种检索结果
3. 重排序：使用 Reranker 模型对召回结果重新排序

对比展示：
- 单一向量检索
- 多路召回（向量+BM25）
- 重排序后的结果
"""
import sys
sys.path.append('..')

import os
from typing import List, Dict, Tuple
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi
import jieba
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
import torch

from config.config import (
    EMBEDDING_MODEL_PATH, CHUNK_SIZE, CHUNK_OVERLAP, VECTOR_DB_PATH
)


@dataclass
class RetrievalResult:
    """检索结果数据类"""
    doc: Document
    score: float
    source: str  # 'vector', 'bm25', 'hybrid', 'rerank'
    rank: int


class MultiRecallRetriever:
    """多路召回检索器"""

    def __init__(self, embeddings, vector_store_path: str, documents: List[Document]):
        """
        初始化多路召回检索器

        Args:
            embeddings: Embedding模型
            vector_store_path: 向量库路径
            documents: 文档列表（用于BM25索引）
        """
        self.embeddings = embeddings
        self.documents = documents

        # 1. 加载或创建向量库
        if os.path.exists(vector_store_path):
            try:
                self.vectorstore = FAISS.load_local(
                    vector_store_path, embeddings,
                    allow_dangerous_deserialization=True
                )
            except TypeError:
                self.vectorstore = FAISS.load_local(vector_store_path, embeddings)
        else:
            self.vectorstore = FAISS.from_documents(documents, embeddings)
            self.vectorstore.save_local(vector_store_path)

        # 2. 构建BM25索引
        print("[初始化] 构建BM25索引...")
        self.corpus = [doc.page_content for doc in documents]
        # 使用jieba分词（中文友好）
        self.tokenized_corpus = [list(jieba.cut(doc)) for doc in self.corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"[初始化] BM25索引完成，文档数：{len(self.corpus)}")

    def vector_search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """向量检索"""
        results = self.vectorstore.similarity_search_with_score(query, k=top_k)

        # FAISS返回的是距离（L2距离），需要转换为相似度分数
        # 使用公式：similarity = 1 / (1 + distance)
        return [
            RetrievalResult(
                doc=doc,
                score=1.0 / (1.0 + float(score)),  # 距离转相似度
                source='vector',
                rank=i+1
            )
            for i, (doc, score) in enumerate(results)
        ]

    def bm25_search(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """BM25关键词检索"""
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)

        # 获取top_k索引
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievalResult(
                doc=self.documents[idx],
                score=float(scores[idx]),
                source='bm25',
                rank=i+1
            )
            for i, idx in enumerate(top_indices)
        ]

    def hybrid_search(self, query: str, top_k: int = 5,
                     vector_weight: float = 0.5) -> List[RetrievalResult]:
        """
        混合检索：融合向量检索和BM25检索

        Args:
            query: 查询文本
            top_k: 返回结果数
            vector_weight: 向量检索权重（0-1），BM25权重为 1-vector_weight
        """
        # 获取两种检索结果（多召回一些，后面融合）
        vector_results = self.vector_search(query, top_k=top_k*2)
        bm25_results = self.bm25_search(query, top_k=top_k*2)

        # 归一化分数到 [0, 1]（Min-Max归一化）
        def normalize_scores(results: List[RetrievalResult]) -> List[RetrievalResult]:
            if not results:
                return results
            scores = [r.score for r in results]
            min_score, max_score = min(scores), max(scores)
            # 如果所有分数相同，直接返回
            if max_score - min_score < 1e-6:
                for r in results:
                    r.score = 1.0
                return results
            # Min-Max归一化
            for r in results:
                r.score = (r.score - min_score) / (max_score - min_score)
            return results

        vector_results = normalize_scores(vector_results)
        bm25_results = normalize_scores(bm25_results)

        # 融合分数（使用文档内容作为唯一标识）
        doc_scores = {}
        doc_objects = {}  # 保存Document对象

        for r in vector_results:
            content = r.doc.page_content
            doc_scores[content] = r.score * vector_weight
            doc_objects[content] = r.doc

        for r in bm25_results:
            content = r.doc.page_content
            bm25_weight = 1 - vector_weight
            if content in doc_scores:
                doc_scores[content] += r.score * bm25_weight
            else:
                doc_scores[content] = r.score * bm25_weight
                doc_objects[content] = r.doc

        # 排序并返回top_k
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            RetrievalResult(
                doc=doc_objects[content],
                score=score,
                source='hybrid',
                rank=i+1
            )
            for i, (content, score) in enumerate(sorted_docs)
        ]


class Reranker:
    """重排序器（使用 BGE Reranker 模型）"""

    def __init__(self, model_path: str = None):
        """
        初始化Reranker

        Args:
            model_path: Reranker模型路径，默认使用 bge-reranker-base
        """
        if model_path is None:
            # 默认使用 bge-reranker-base（需要提前下载）
            model_path = "/mnt/d/Tools/Models/bge-reranker-base"

        self.model_path = model_path
        self.model = None
        self.tokenizer = None

        # 检查模型是否存在
        if not os.path.exists(model_path):
            print(f"[警告] Reranker模型不存在：{model_path}")
            print("[警告] 将使用简单的分数归一化作为替代方案")
            self.use_fallback = True
        else:
            self.use_fallback = False
            self._load_model()

    def _load_model(self):
        """加载Reranker模型"""
        try:
            from FlagEmbedding import FlagReranker
            print(f"[初始化] 加载Reranker模型：{self.model_path}")
            self.reranker = FlagReranker(
                self.model_path,
                use_fp16=torch.cuda.is_available()
            )
            print("[初始化] Reranker模型加载完成")
        except Exception as e:
            print(f"[错误] 加载Reranker失败：{e}")
            print("[警告] 将使用简单的分数归一化作为替代方案")
            self.use_fallback = True

    def rerank(self, query: str, results: List[RetrievalResult],
               top_k: int = 5) -> List[RetrievalResult]:
        """
        对检索结果重排序

        Args:
            query: 查询文本
            results: 检索结果列表
            top_k: 返回结果数
        """
        if self.use_fallback:
            # 降级方案：使用简单的TF-IDF重排序
            print("[Reranker] 使用降级方案：基于词重叠的简单重排序")
            return self._simple_rerank(query, results, top_k)

        # 构建 query-document pairs
        pairs = [[query, r.doc.page_content] for r in results]

        # 计算重排序分数
        scores = self.reranker.compute_score(pairs)

        # 如果只有一个结果，scores是单个值而不是列表
        if not isinstance(scores, list):
            scores = [scores]

        # 更新分数并排序
        for i, score in enumerate(scores):
            results[i].score = float(score)
            results[i].source = 'rerank'

        results.sort(key=lambda x: x.score, reverse=True)

        # 更新排名
        for i, r in enumerate(results[:top_k]):
            r.rank = i + 1

        return results[:top_k]

    def _simple_rerank(self, query: str, results: List[RetrievalResult],
                      top_k: int = 5) -> List[RetrievalResult]:
        """
        简单的重排序方案：基于词重叠度

        计算query和document的词重叠比例，作为重排序分数
        """
        import jieba

        # 分词
        query_words = set(jieba.cut(query))

        # 计算每个文档的词重叠分数
        for r in results:
            doc_words = set(jieba.cut(r.doc.page_content))

            # 计算Jaccard相似度
            intersection = len(query_words & doc_words)
            union = len(query_words | doc_words)

            if union > 0:
                jaccard = intersection / union
            else:
                jaccard = 0.0

            # 结合原始分数和词重叠分数
            # 70%原始分数 + 30%词重叠分数
            r.score = 0.7 * r.score + 0.3 * jaccard
            r.source = 'rerank'

        # 排序
        results.sort(key=lambda x: x.score, reverse=True)

        # 更新排名
        for i, r in enumerate(results[:top_k]):
            r.rank = i + 1

        return results[:top_k]


def compare_retrieval_methods(query: str, retriever: MultiRecallRetriever,
                              reranker: Reranker, top_k: int = 3) -> Dict:
    """
    对比不同检索方法的效果

    Returns:
        包含四种方法结果的字典
    """
    print(f"\n{'='*60}")
    print(f"查询：{query}")
    print(f"{'='*60}\n")

    # 1. 向量检索
    print("[方法1] 向量检索（FAISS）")
    vector_results = retriever.vector_search(query, top_k=top_k)

    # 2. BM25检索
    print("[方法2] BM25关键词检索")
    bm25_results = retriever.bm25_search(query, top_k=top_k)

    # 3. 混合检索
    print("[方法3] 混合检索（向量+BM25）")
    hybrid_results = retriever.hybrid_search(query, top_k=top_k, vector_weight=0.6)

    # 4. 重排序（基于混合检索结果）
    print("[方法4] 重排序（Reranker）")
    rerank_results = reranker.rerank(query, hybrid_results.copy(), top_k=top_k)

    return {
        'vector': vector_results,
        'bm25': bm25_results,
        'hybrid': hybrid_results,
        'rerank': rerank_results
    }


def print_results(results: Dict[str, List[RetrievalResult]]):
    """打印对比结果"""
    method_names = {
        'vector': '向量检索（FAISS）',
        'bm25': 'BM25关键词检索',
        'hybrid': '混合检索',
        'rerank': '重排序（Reranker）'
    }

    for method, method_results in results.items():
        print(f"\n{'='*60}")
        print(f"【{method_names[method]}】")
        print(f"{'='*60}")

        for r in method_results:
            print(f"\n排名 #{r.rank}  |  相关性分数: {r.score:.4f}")
            print(f"内容: {r.doc.page_content[:150]}...")
            print("-" * 60)


def main():
    """主函数：演示多路召回和重排序"""
    print("=" * 60)
    print("多路召回 + 重排序 演示")
    print("=" * 60)

    # 1. 加载文档
    print("\n[步骤1] 加载文档...")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_docs.txt')
    loader = TextLoader(data_path, encoding='utf-8')
    documents = loader.load()

    # 2. 分块
    print("[步骤2] 文档分块...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = splitter.split_documents(documents)
    print(f"文档分块完成，共 {len(texts)} 个块")

    # 3. 初始化Embedding
    print("\n[步骤3] 加载Embedding模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # 4. 初始化多路召回检索器
    print("\n[步骤4] 初始化多路召回检索器...")
    retriever = MultiRecallRetriever(
        embeddings=embeddings,
        vector_store_path=VECTOR_DB_PATH,
        documents=texts
    )

    # 5. 初始化Reranker
    print("\n[步骤5] 初始化Reranker...")
    reranker = Reranker()

    # 6. 测试查询
    test_queries = [
        "什么是RAG技术？",
        "向量数据库有哪些选择？",
        "LangChain支持哪些语言模型？"
    ]

    for query in test_queries:
        results = compare_retrieval_methods(query, retriever, reranker, top_k=3)
        print_results(results)
        print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
