"""
示例7：HyDE（Hypothetical Document Embeddings）演示

核心思想：
  标准RAG：用户查询(疑问句) → 向量检索 → 文档(陈述句)  ← 语义空间有偏移
  HyDE RAG：查询 → LLM生成假设文档(陈述句) → 向量检索 → 真实文档  ← 空间对齐

对比演示：相同问题下，标准检索 vs HyDE检索的结果差异
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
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
# 模型加载
# ============================================================

def load_embeddings():
    """加载基础Embedding模型"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

def load_llm():
    """加载本地LLM"""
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
        max_new_tokens=256, temperature=0, do_sample=False, top_p=0.9
    )
    return HuggingFacePipeline(pipeline=pipe)

# ============================================================
# 构建向量库
# ============================================================

def build_vectorstore(embeddings, data_path=None):
    if data_path is None:
        data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "complex_corpus.txt")
    """从复杂语料库构建向量数据库"""
    loader = TextLoader(data_path, encoding='utf-8')
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    texts = splitter.split_documents(documents)
    print(f"文档分块数量: {len(texts)}")
    return FAISS.from_documents(texts, embeddings)

# ============================================================
# HyDE 核心实现
# ============================================================

HYDE_PROMPT_TEMPLATE = """请根据以下问题，写一段简短的陈述性文档片段来回答它。
即使你不完全确定，也请尽量写出合理的内容，用陈述句风格。

问题：{question}

文档片段："""

class HyDERetriever:
    """
    HyDE检索器：
    1. 用LLM生成假设文档
    2. 对假设文档向量化
    3. 用假设文档向量检索真实文档库
    """
    def __init__(self, llm, vectorstore, k=TOP_K_RESULTS):
        self.k = k
        self.vectorstore = vectorstore
        hyde_prompt = PromptTemplate(
            input_variables=["question"],
            template=HYDE_PROMPT_TEMPLATE
        )
        self.hyde_chain = LLMChain(llm=llm, prompt=hyde_prompt)

    def retrieve(self, query: str):
        """执行HyDE检索，返回(假设文档, 检索到的真实文档列表)"""
        # Step1: 生成假设文档
        hypothetical_doc = self.hyde_chain.run(question=query).strip()
        # 截取第一段，避免LLM输出过长
        hypothetical_doc = hypothetical_doc.split('\n\n')[0]
        print(f"  [HyDE] 假设文档: {hypothetical_doc[:100]}...")

        # Step2: 用假设文档的向量去检索真实文档
        docs = self.vectorstore.similarity_search(hypothetical_doc, k=self.k)
        return hypothetical_doc, docs

# ============================================================
# 对比演示
# ============================================================

def compare_retrieval(query, vectorstore, hyde_retriever):
    """对比标准检索 vs HyDE检索"""
    print(f"\n{'='*60}")
    print(f"查询: {query}")
    print('='*60)

    # 标准检索
    print("\n【标准检索】直接用query向量检索:")
    standard_docs = vectorstore.similarity_search(query, k=TOP_K_RESULTS)
    for i, doc in enumerate(standard_docs, 1):
        snippet = doc.page_content[:80].replace('\n', ' ')
        print(f"  [{i}] {snippet}...")

    # HyDE检索
    print("\n【HyDE检索】先生成假设文档再检索:")
    hypo_doc, hyde_docs = hyde_retriever.retrieve(query)
    for i, doc in enumerate(hyde_docs, 1):
        snippet = doc.page_content[:80].replace('\n', ' ')
        print(f"  [{i}] {snippet}...")

    # 对比差异
    standard_set = set(d.page_content[:50] for d in standard_docs)
    hyde_set = set(d.page_content[:50] for d in hyde_docs)
    overlap = len(standard_set & hyde_set)
    print(f"\n  结果重叠: {overlap}/{TOP_K_RESULTS} 条")
    if overlap < TOP_K_RESULTS:
        print("  → HyDE找到了标准检索未召回的文档（语义空间对齐效果）")
    else:
        print("  → 两种方式结果一致")


def main():
    print("="*60)
    print("HyDE 演示：标准检索 vs 假设文档嵌入检索")
    print("="*60 + "\n")

    # 初始化
    print("[1/3] 加载Embedding模型...")
    embeddings = load_embeddings()

    print("[2/3] 构建向量库...")
    vectorstore = build_vectorstore(embeddings)

    print("[3/3] 加载LLM...")
    llm = load_llm()
    hyde_retriever = HyDERetriever(llm=llm, vectorstore=vectorstore)

    # 测试用例：口语化查询（HyDE最能体现优势的场景）
    test_queries = [
        "那个谷歌出的双向预训练模型叫啥来着",        # 口语化 → 文档2(BERT)
        "向量库哪个最快",                            # 口语化 → 文档4(FAISS)
        "大模型老是瞎说话怎么解决",                  # 口语化 → 文档6(幻觉)
        "RAG系统的检索阶段依赖什么数学原理",        # 书面化，两跳
    ]

    for query in test_queries:
        compare_retrieval(query, vectorstore, hyde_retriever)

    print("\n" + "="*60)
    print("演示完成")
    print("="*60)


if __name__ == "__main__":
    main()

