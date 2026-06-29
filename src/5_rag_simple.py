"""
简化版RAG演示 - 适合快速演示
"""
import sys
sys.path.append('..')

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from config.config import (
    LLM_MODEL_PATH, EMBEDDING_MODEL_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS,
    TEMPERATURE, VECTOR_DB_PATH
)
import os

def load_embeddings():
    """加载本地Embedding模型"""
    print(f"加载Embedding模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )
    return embeddings

def load_local_llm():
    """加载本地LLM模型"""
    print(f"加载LLM模型: {LLM_MODEL_PATH.split('/')[-1]}")

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_PATH,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,  # 限制生成长度
        temperature=TEMPERATURE,
        do_sample=True,
        top_p=0.9,
    )

    return HuggingFacePipeline(pipeline=pipe)

def build_vector_store():
    """构建向量数据库"""
    print("构建向量数据库...")

    loader = TextLoader("../data/sample_docs.txt", encoding='utf-8')
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = text_splitter.split_documents(documents)
    print(f"文档分割成 {len(texts)} 个块")

    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(texts, embeddings)
    vectorstore.save_local(VECTOR_DB_PATH)
    print(f"向量库已保存\n")

    return vectorstore

def main():
    print("="*60)
    print("RAG检索增强生成系统 - 简化演示版")
    print("="*60 + "\n")

    # 加载或构建向量数据库
    embeddings = load_embeddings()

    if os.path.exists(VECTOR_DB_PATH):
        print(f"加载已有向量库...\n")
        try:
            vectorstore = FAISS.load_local(
                VECTOR_DB_PATH,
                embeddings,
                allow_dangerous_deserialization=True
            )
        except TypeError:
            # 兼容旧版本LangChain
            vectorstore = FAISS.load_local(VECTOR_DB_PATH, embeddings)
    else:
        vectorstore = build_vector_store()

    # 加载LLM
    llm = load_local_llm()
    print("模型加载完成！\n")

    # 创建检索器
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})

    # 创建RAG链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # 测试问题
    questions = [
        "什么是RAG技术？请简要说明",
        "向量数据库有哪些？"
    ]

    print("="*60)
    print("开始问答演示")
    print("="*60 + "\n")

    for i, question in enumerate(questions, 1):
        print(f"[问题 {i}] {question}")
        result = qa_chain({"query": question})
        answer = result['result'].strip()

        # 只显示第一段回答，避免重复
        if '\n\n' in answer:
            answer = answer.split('\n\n')[0]

        print(f"[回答] {answer}\n")
        print("-"*60 + "\n")

if __name__ == "__main__":
    main()
