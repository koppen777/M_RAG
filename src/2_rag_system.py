"""
示例2：RAG检索增强生成系统
演示文档加载、向量化、检索和问答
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
    TEMPERATURE, MAX_LENGTH, VECTOR_DB_PATH
)
import os

def load_local_llm():
    """加载本地LLM模型"""
    print(f"正在加载LLM模型: {LLM_MODEL_PATH}")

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
        max_length=MAX_LENGTH,
        temperature=TEMPERATURE,
    )

    return HuggingFacePipeline(pipeline=pipe)

def load_embeddings():
    """加载本地Embedding模型"""
    print(f"正在加载Embedding模型: {EMBEDDING_MODEL_PATH}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )
    return embeddings

def build_vector_store():
    """构建向量数据库"""
    print("\n构建向量数据库...")

    # 加载文档
    loader = TextLoader("../data/sample_docs.txt", encoding='utf-8')
    documents = loader.load()
    print(f"加载了 {len(documents)} 个文档")

    # 分割文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    texts = text_splitter.split_documents(documents)
    print(f"分割成 {len(texts)} 个文本块")

    # 创建向量数据库
    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(texts, embeddings)

    # 保存向量数据库
    vectorstore.save_local(VECTOR_DB_PATH)
    print(f"向量数据库已保存到: {VECTOR_DB_PATH}")

    return vectorstore

def main():
    print("="*50)
    print("RAG检索增强生成系统演示")
    print("="*50 + "\n")

    # 构建或加载向量数据库
    embeddings = load_embeddings()

    if os.path.exists(VECTOR_DB_PATH):
        print(f"从 {VECTOR_DB_PATH} 加载向量数据库...")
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

    # 创建检索器
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K_RESULTS}
    )

    # 创建RAG链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # 测试问题
    questions = [
        "什么是RAG技术？",
        "LangChain支持哪些语言模型？",
        "向量数据库有哪些？"
    ]

    print("\n" + "="*50)
    print("开始问答")
    print("="*50 + "\n")

    for question in questions:
        print(f"问题：{question}")
        result = qa_chain({"query": question})
        print(f"回答：{result['result']}")
        print(f"\n相关文档数量：{len(result['source_documents'])}")
        print("-"*50 + "\n")

if __name__ == "__main__":
    main()
