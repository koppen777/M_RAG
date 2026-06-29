"""
示例8：StepDecompose 多步查询分解RAG演示

核心思想：
  标准RAG：复杂多跳问题 → 一次检索 → 可能找不到完整答案
  StepDecompose：复杂问题 → 分解为子问题序列 → 逐步检索，每步携带上文 → 完整答案

适用场景：需要跨文档推理的多跳问题
  例："提出Transformer的团队开发的预训练模型，其输出向量用于哪种下游任务？"
  需要：文档1(Transformer→Google) → 文档2(Google→BERT) → 文档2(BERT→文本分类)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
import re
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS, TEMPERATURE
)

# ============================================================
# 模型加载（复用通用逻辑）
# ============================================================

def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

def load_llm():
    print(f"加载LLM: {LLM_MODEL_PATH.split('/')[-1]}")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=512, temperature=0, do_sample=False, top_p=0.9
    )
    return HuggingFacePipeline(pipeline=pipe)

def build_vectorstore(embeddings, data_path=None):
    if data_path is None:
        data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "complex_corpus.txt")
    loader = TextLoader(data_path, encoding='utf-8')
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    texts = splitter.split_documents(documents)
    print(f"文档分块数量: {len(texts)}")
    return FAISS.from_documents(texts, embeddings)

# ============================================================
# StepDecompose 核心实现
# ============================================================

DECOMPOSE_PROMPT = """你是一个问题分析专家。请将以下复杂问题分解为2-3个简单的子问题。
子问题应该按照推理顺序排列，前一个子问题的答案会帮助回答后一个子问题。

复杂问题：{question}

请用以下格式输出，每行一个子问题：
子问题1：
子问题2：
子问题3：（如果需要）

只输出子问题，不要其他内容。"""

STEP_ANSWER_PROMPT = """请根据以下文档内容回答问题。

{context}

已知信息：{known_info}

当前问题：{question}

简要回答（一两句话即可）："""

FINAL_ANSWER_PROMPT = """请根据以下逐步收集的信息，回答最终问题。

逐步推理过程：
{step_results}

最终问题：{original_question}

综合以上信息，给出完整答案："""


class StepDecomposeRAG:
    """
    多步查询分解RAG：
    1. 将复杂问题分解为有序子问题
    2. 逐步检索，每步携带上一步结论
    3. 汇总所有步骤结论，生成最终答案
    """
    def __init__(self, llm, vectorstore, k=TOP_K_RESULTS):
        self.llm = llm
        self.vectorstore = vectorstore
        self.k = k

        self.decompose_chain = LLMChain(
            llm=llm,
            prompt=PromptTemplate(
                input_variables=["question"],
                template=DECOMPOSE_PROMPT
            )
        )
        self.step_chain = LLMChain(
            llm=llm,
            prompt=PromptTemplate(
                input_variables=["context", "known_info", "question"],
                template=STEP_ANSWER_PROMPT
            )
        )
        self.final_chain = LLMChain(
            llm=llm,
            prompt=PromptTemplate(
                input_variables=["step_results", "original_question"],
                template=FINAL_ANSWER_PROMPT
            )
        )

    def _parse_subquestions(self, raw: str) -> list:
        """从LLM输出中解析子问题列表"""
        lines = [l.strip() for l in raw.strip().split('\n') if l.strip()]
        subqs = []
        for line in lines:
            # 去掉"子问题N："前缀
            cleaned = re.sub(r'^子问题\d+[：:]\s*', '', line)
            if cleaned:
                subqs.append(cleaned)
        return subqs[:3]  # 最多3个子问题

    def run(self, question: str, verbose: bool = True) -> str:
        """执行多步分解检索"""
        if verbose:
            print(f"\n原始问题: {question}")
            print("-" * 50)

        # Step1: 分解问题
        raw_decompose = self.decompose_chain.run(question=question)
        subquestions = self._parse_subquestions(raw_decompose)

        if verbose:
            print(f"分解为 {len(subquestions)} 个子问题:")
            for i, sq in enumerate(subquestions, 1):
                print(f"  [{i}] {sq}")

        # Step2: 逐步检索并回答
        step_results = []
        known_info = "（暂无）"

        for i, subq in enumerate(subquestions, 1):
            # 用子问题（+已知信息）检索
            search_query = subq if i == 1 else f"{subq} （背景：{known_info}）"
            docs = self.vectorstore.similarity_search(search_query, k=self.k)
            context = "\n".join(d.page_content[:200] for d in docs)

            # 回答当前子问题
            step_answer = self.step_chain.run(
                context=context,
                known_info=known_info,
                question=subq
            ).strip().split('\n')[0]  # 只取第一行

            step_results.append(f"子问题{i}：{subq}\n答案：{step_answer}")
            known_info = step_answer  # 当前答案作为下一步的已知信息

            if verbose:
                print(f"\n  [步骤{i}] 检索到 {len(docs)} 个文档块")
                print(f"  [步骤{i}] 子答案: {step_answer[:100]}")

        # Step3: 综合得出最终答案
        step_summary = "\n\n".join(step_results)
        final_answer = self.final_chain.run(
            step_results=step_summary,
            original_question=question
        ).strip()

        return final_answer


# ============================================================
# 对比演示：标准RAG vs StepDecompose RAG
# ============================================================

def standard_rag_answer(question, vectorstore, llm):
    """标准RAG：一次检索直接回答"""
    docs = vectorstore.similarity_search(question, k=TOP_K_RESULTS)
    context = "\n".join(d.page_content[:200] for d in docs)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="根据以下文档回答问题。\n\n{context}\n\n问题：{question}\n\n答案："
    )
    chain = LLMChain(llm=llm, prompt=prompt)
    return chain.run(context=context, question=question).strip().split('\n')[0]


def main():
    print("="*60)
    print("StepDecompose 演示：标准RAG vs 多步分解RAG")
    print("="*60 + "\n")

    print("[1/3] 加载Embedding模型...")
    embeddings = load_embeddings()

    print("[2/3] 构建向量库...")
    vectorstore = build_vectorstore(embeddings)

    print("[3/3] 加载LLM...")
    llm = load_llm()
    step_rag = StepDecomposeRAG(llm=llm, vectorstore=vectorstore)

    # 多跳推理测试问题
    multihop_questions = [
        "BERT用到了哪种架构，这种架构的核心创新是什么？",
        "RAG系统的检索阶段依赖什么技术原理，这个原理最早用在什么模型上？",
        "提出Transformer的团队后来开发的预训练模型，其输出向量被用于哪种下游任务？",
    ]

    for question in multihop_questions:
        print("\n" + "="*60)
        print(f"多跳问题: {question}")
        print("="*60)

        print("\n【标准RAG】一次检索直接回答:")
        std_answer = standard_rag_answer(question, vectorstore, llm)
        print(f"  {std_answer[:200]}")

        print("\n【StepDecompose RAG】逐步分解检索:")
        step_answer = step_rag.run(question, verbose=True)
        print(f"\n  最终答案: {step_answer[:200]}")

        print("-"*60)

    print("\n演示完成")


if __name__ == "__main__":
    main()

