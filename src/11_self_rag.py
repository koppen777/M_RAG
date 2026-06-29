"""
示例11：Self-RAG（自我反思RAG）

核心技术：
1. 检索必要性判断：判断是否需要检索外部知识
2. 检索结果相关性验证：过滤不相关的文档
3. 答案支持度评估：判断答案是否有文档支持
4. 自适应二次检索：如果答案质量不佳，触发二次检索

对比展示：
- 普通RAG：直接检索 → 生成答案
- Self-RAG：判断 → 检索 → 验证 → 生成 → 评估 → (可选)二次检索
"""
import sys
sys.path.append('..')

import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import re

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, VECTOR_DB_PATH, TEMPERATURE
)


class RetrievalNecessity(Enum):
    """检索必要性"""
    NECESSARY = "需要检索"      # 需要外部知识
    UNNECESSARY = "无需检索"    # 可以直接回答
    UNCERTAIN = "不确定"        # 不确定，保守起见检索


class RelevanceScore(Enum):
    """相关性评分"""
    HIGHLY_RELEVANT = "高度相关"
    RELEVANT = "相关"
    PARTIALLY_RELEVANT = "部分相关"
    IRRELEVANT = "不相关"


class SupportScore(Enum):
    """答案支持度"""
    FULLY_SUPPORTED = "完全支持"
    PARTIALLY_SUPPORTED = "部分支持"
    NOT_SUPPORTED = "不支持"


@dataclass
class SelfRAGResult:
    """Self-RAG结果"""
    query: str
    need_retrieval: RetrievalNecessity
    retrieved_docs: List[Document]
    relevant_docs: List[Tuple[Document, RelevanceScore]]
    answer: str
    support_score: SupportScore
    need_second_retrieval: bool
    second_retrieved_docs: Optional[List[Document]] = None
    final_answer: Optional[str] = None
    reasoning_steps: List[str] = None  # 推理步骤记录


class SelfRAGSystem:
    """Self-RAG系统"""

    def __init__(self, llm, embeddings, vector_store_path: str, documents: List[Document]):
        """
        初始化Self-RAG系统

        Args:
            llm: 语言模型
            embeddings: Embedding模型
            vector_store_path: 向量库路径
            documents: 文档列表
        """
        self.llm = llm
        self.embeddings = embeddings
        self.documents = documents

        # 加载或创建向量库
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

    def judge_retrieval_necessity(self, query: str) -> Tuple[RetrievalNecessity, str]:
        """
        判断是否需要检索外部知识

        Args:
            query: 用户查询

        Returns:
            (检索必要性, 判断理由)
        """
        # 使用简单的规则判断（实际应该用LLM判断）
        # 规则1：包含"什么是"、"如何"、"为什么"等疑问词 → 需要检索
        question_words = ["什么", "如何", "为什么", "怎么", "哪些", "介绍", "解释"]
        has_question = any(word in query for word in question_words)

        # 规则2：包含专业术语 → 需要检索
        technical_terms = ["RAG", "LangChain", "FAISS", "向量", "Embedding", "Agent"]
        has_technical = any(term in query for term in technical_terms)

        # 规则3：简单问候或闲聊 → 无需检索
        greetings = ["你好", "谢谢", "再见", "早上好"]
        is_greeting = any(word in query for word in greetings)

        if is_greeting:
            return RetrievalNecessity.UNNECESSARY, "简单问候，无需检索外部知识"
        elif has_question or has_technical:
            return RetrievalNecessity.NECESSARY, "查询涉及专业知识，需要检索文档"
        else:
            return RetrievalNecessity.UNCERTAIN, "不确定是否需要检索，保守起见进行检索"

    def retrieve_documents(self, query: str, top_k: int = 5) -> List[Document]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回文档数

        Returns:
            文档列表
        """
        results = self.vectorstore.similarity_search(query, k=top_k)
        return results

    def validate_relevance(self, query: str, doc: Document) -> Tuple[RelevanceScore, str]:
        """
        验证文档与查询的相关性

        Args:
            query: 查询文本
            doc: 文档

        Returns:
            (相关性评分, 判断理由)
        """
        # 使用简单的关键词匹配判断（实际应该用LLM判断）
        import jieba

        query_words = set(jieba.cut(query))
        doc_words = set(jieba.cut(doc.page_content))

        # 去除停用词（简单版本：去除单字和标点）
        stop_words = {'的', '是', '在', '了', '和', '与', '或', '等', '、', '，', '。', '？', '！'}
        query_words = {w for w in query_words if len(w) > 1 and w not in stop_words}
        doc_words = {w for w in doc_words if len(w) > 1 and w not in stop_words}

        # 计算词重叠率
        intersection = len(query_words & doc_words)

        # 使用查询词数作为分母（更宽松）
        if len(query_words) == 0:
            overlap_ratio = 0
        else:
            overlap_ratio = intersection / len(query_words)

        # 根据重叠率判断相关性（降低阈值）
        if overlap_ratio > 0.5:
            return RelevanceScore.HIGHLY_RELEVANT, f"查询词匹配率{overlap_ratio:.0%}，高度相关"
        elif overlap_ratio > 0.2:
            return RelevanceScore.RELEVANT, f"查询词匹配率{overlap_ratio:.0%}，相关"
        elif overlap_ratio > 0.1:
            return RelevanceScore.PARTIALLY_RELEVANT, f"查询词匹配率{overlap_ratio:.0%}，部分相关"
        else:
            return RelevanceScore.IRRELEVANT, f"查询词匹配率{overlap_ratio:.0%}，不相关"

    def generate_answer(self, query: str, relevant_docs: List[Document]) -> str:
        """
        基于相关文档生成答案

        Args:
            query: 查询文本
            relevant_docs: 相关文档列表

        Returns:
            生成的答案
        """
        if not relevant_docs:
            return "抱歉，没有找到相关信息。"

        # 构建上下文
        context = "\n\n".join([doc.page_content[:300] for doc in relevant_docs[:3]])

        # 构建提示
        prompt = f"""基于以下参考资料回答问题。

参考资料：
{context}

问题：{query}

请简洁回答（2-3句话）："""

        # 生成答案
        try:
            response = self.llm(prompt)
            # 提取答案（去除提示部分）
            answer = response.strip()
            # 简单清理
            if '\n\n' in answer:
                answer = answer.split('\n\n')[0]
            return answer[:500]  # 限制长度
        except Exception as e:
            return f"生成答案时出错：{str(e)}"

    def evaluate_support(self, answer: str, docs: List[Document]) -> Tuple[SupportScore, str]:
        """
        评估答案是否有文档支持

        Args:
            answer: 生成的答案
            docs: 参考文档

        Returns:
            (支持度评分, 判断理由)
        """
        # 使用简单的关键词匹配判断（实际应该用LLM判断）
        import jieba

        answer_words = set(jieba.cut(answer))
        doc_words = set()
        for doc in docs:
            doc_words.update(jieba.cut(doc.page_content))

        # 去除停用词
        stop_words = {'的', '是', '在', '了', '和', '与', '或', '等', '、', '，', '。', '？', '！'}
        answer_words = {w for w in answer_words if len(w) > 1 and w not in stop_words}
        doc_words = {w for w in doc_words if len(w) > 1 and w not in stop_words}

        # 计算答案中有多少词在文档中出现
        supported_words = answer_words & doc_words
        if len(answer_words) == 0:
            support_ratio = 0
        else:
            support_ratio = len(supported_words) / len(answer_words)

        # 根据支持率判断（降低阈值）
        if support_ratio > 0.5:
            return SupportScore.FULLY_SUPPORTED, f"答案中{support_ratio:.0%}的内容有文档支持"
        elif support_ratio > 0.3:
            return SupportScore.PARTIALLY_SUPPORTED, f"答案中{support_ratio:.0%}的内容有文档支持"
        else:
            return SupportScore.NOT_SUPPORTED, f"答案中仅{support_ratio:.0%}的内容有文档支持"

    def run(self, query: str, enable_second_retrieval: bool = True) -> SelfRAGResult:
        """
        运行Self-RAG流程

        Args:
            query: 用户查询
            enable_second_retrieval: 是否启用二次检索

        Returns:
            Self-RAG结果
        """
        reasoning_steps = []

        # 步骤1：判断是否需要检索
        need_retrieval, necessity_reason = self.judge_retrieval_necessity(query)
        reasoning_steps.append(f"[步骤1] 检索必要性判断: {need_retrieval.value} - {necessity_reason}")

        if need_retrieval == RetrievalNecessity.UNNECESSARY:
            # 直接回答，无需检索
            answer = self.llm(query)
            reasoning_steps.append(f"[步骤2] 直接回答，无需检索")
            return SelfRAGResult(
                query=query,
                need_retrieval=need_retrieval,
                retrieved_docs=[],
                relevant_docs=[],
                answer=answer,
                support_score=SupportScore.NOT_SUPPORTED,
                need_second_retrieval=False,
                reasoning_steps=reasoning_steps
            )

        # 步骤2：检索文档
        retrieved_docs = self.retrieve_documents(query, top_k=5)
        reasoning_steps.append(f"[步骤2] 检索文档: 召回{len(retrieved_docs)}个文档")

        # 步骤3：验证相关性，过滤不相关文档
        relevant_docs = []
        for doc in retrieved_docs:
            relevance, relevance_reason = self.validate_relevance(query, doc)
            # 接受高度相关、相关、部分相关的文档
            if relevance in [RelevanceScore.HIGHLY_RELEVANT, RelevanceScore.RELEVANT,
                           RelevanceScore.PARTIALLY_RELEVANT]:
                relevant_docs.append((doc, relevance))

        reasoning_steps.append(
            f"[步骤3] 相关性验证: {len(relevant_docs)}/{len(retrieved_docs)}个文档相关或部分相关"
        )

        # 如果没有相关文档，返回
        if not relevant_docs:
            reasoning_steps.append(f"[步骤4] 未找到相关文档，无法生成答案")
            return SelfRAGResult(
                query=query,
                need_retrieval=need_retrieval,
                retrieved_docs=retrieved_docs,
                relevant_docs=relevant_docs,
                answer="抱歉，未找到相关信息。",
                support_score=SupportScore.NOT_SUPPORTED,
                need_second_retrieval=False,
                reasoning_steps=reasoning_steps
            )

        # 步骤4：生成答案
        relevant_doc_list = [doc for doc, _ in relevant_docs]
        answer = self.generate_answer(query, relevant_doc_list)
        reasoning_steps.append(f"[步骤4] 生成答案: {answer[:50]}...")

        # 步骤5：评估答案支持度
        support_score, support_reason = self.evaluate_support(answer, relevant_doc_list)
        reasoning_steps.append(f"[步骤5] 答案支持度: {support_score.value} - {support_reason}")

        # 步骤6：判断是否需要二次检索
        need_second = (
            enable_second_retrieval and
            support_score == SupportScore.NOT_SUPPORTED and
            len(relevant_docs) < 3
        )

        if need_second:
            reasoning_steps.append(f"[步骤6] 答案支持度不足，触发二次检索")

            # 二次检索：使用答案中的关键词扩展查询
            second_query = f"{query} {answer[:50]}"
            second_docs = self.retrieve_documents(second_query, top_k=3)

            # 重新生成答案
            all_docs = relevant_doc_list + second_docs
            final_answer = self.generate_answer(query, all_docs)
            reasoning_steps.append(f"[步骤7] 基于二次检索重新生成答案")

            return SelfRAGResult(
                query=query,
                need_retrieval=need_retrieval,
                retrieved_docs=retrieved_docs,
                relevant_docs=relevant_docs,
                answer=answer,
                support_score=support_score,
                need_second_retrieval=True,
                second_retrieved_docs=second_docs,
                final_answer=final_answer,
                reasoning_steps=reasoning_steps
            )
        else:
            reasoning_steps.append(f"[步骤6] 答案质量满足要求，无需二次检索")
            return SelfRAGResult(
                query=query,
                need_retrieval=need_retrieval,
                retrieved_docs=retrieved_docs,
                relevant_docs=relevant_docs,
                answer=answer,
                support_score=support_score,
                need_second_retrieval=False,
                reasoning_steps=reasoning_steps
            )


def compare_rag_methods(query: str, self_rag: SelfRAGSystem,
                       vectorstore: FAISS, llm) -> Dict:
    """
    对比普通RAG和Self-RAG

    Returns:
        包含两种方法结果的字典
    """
    print(f"\n{'='*60}")
    print(f"查询：{query}")
    print(f"{'='*60}\n")

    # 1. 普通RAG
    print("[方法1] 普通RAG")
    normal_docs = vectorstore.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content[:200] for doc in normal_docs])
    prompt = f"基于以下内容回答：{context}\n\n问题：{query}\n答案："
    normal_answer = llm(prompt)

    # 2. Self-RAG
    print("\n[方法2] Self-RAG")
    self_rag_result = self_rag.run(query, enable_second_retrieval=True)

    return {
        'normal': {
            'docs': normal_docs,
            'answer': normal_answer,
            'steps': ['检索文档', '生成答案']
        },
        'self_rag': self_rag_result
    }


def print_comparison(results: Dict):
    """打印对比结果"""
    print(f"\n{'='*60}")
    print("【普通RAG】")
    print(f"{'='*60}")
    print(f"检索文档数: {len(results['normal']['docs'])}")
    print(f"答案: {results['normal']['answer'][:200]}...")

    print(f"\n{'='*60}")
    print("【Self-RAG】")
    print(f"{'='*60}")
    sr = results['self_rag']
    print(f"检索必要性: {sr.need_retrieval.value}")
    print(f"召回文档数: {len(sr.retrieved_docs)}")
    print(f"相关文档数: {len(sr.relevant_docs)}")
    print(f"答案支持度: {sr.support_score.value}")
    print(f"二次检索: {'是' if sr.need_second_retrieval else '否'}")
    print(f"最终答案: {sr.final_answer if sr.final_answer else sr.answer}")

    print(f"\n{'='*60}")
    print("【推理步骤】")
    print(f"{'='*60}")
    for step in sr.reasoning_steps:
        print(step)


def main():
    """主函数：演示Self-RAG"""
    print("=" * 60)
    print("Self-RAG 演示")
    print("=" * 60)

    # 1. 加载文档
    print("\n[初始化] 加载文档...")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_docs.txt')
    loader = TextLoader(data_path, encoding='utf-8')
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = splitter.split_documents(documents)
    print(f"文档分块完成，共 {len(texts)} 个块")

    # 2. 加载模型
    print("\n[初始化] 加载模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH, torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True
    )
    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=200, temperature=TEMPERATURE,
        do_sample=True, top_p=0.9,
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    # 3. 创建向量库
    vectorstore = FAISS.from_documents(texts, embeddings)

    # 4. 初始化Self-RAG系统
    print("\n[初始化] 创建Self-RAG系统...")
    self_rag = SelfRAGSystem(
        llm=llm,
        embeddings=embeddings,
        vector_store_path=VECTOR_DB_PATH,
        documents=texts
    )

    # 5. 测试查询
    test_queries = [
        "什么是RAG技术？",
        "LangChain支持哪些语言模型？",
    ]

    for query in test_queries:
        results = compare_rag_methods(query, self_rag, vectorstore, llm)
        print_comparison(results)
        print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
