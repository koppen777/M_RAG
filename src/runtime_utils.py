"""
运行时公共工具。

用于复用本地模型、Embedding、向量库与 RAG 链的初始化逻辑，
避免多个演示脚本重复维护同一套加载代码。
"""
from __future__ import annotations

from pathlib import Path

from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS

from config.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_PATH,
    LLM_MODEL_PATH,
    MAX_LENGTH,
    TEMPERATURE,
    TOP_K_RESULTS,
    VECTOR_DB_PATH,
)


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
SAMPLE_DOC_PATH = PROJECT_ROOT / "data" / "sample_docs.txt"


def _import_torch():
    """延迟导入 torch，缺失时给出明确提示。"""
    try:
        import torch  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "缺少依赖 `torch`。请先激活项目环境，例如 `conda activate llama_factory`，"
            "然后安装 requirements.txt。"
        ) from exc
    return torch


def _import_transformers():
    """延迟导入 transformers，缺失时给出明确提示。"""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "缺少依赖 `transformers`。请先激活项目环境并安装 requirements.txt。"
        ) from exc
    return AutoModelForCausalLM, AutoTokenizer, pipeline


def load_local_llm(max_new_tokens: int = 300) -> HuggingFacePipeline:
    """加载本地 LLM。"""
    torch = _import_torch()
    AutoModelForCausalLM, AutoTokenizer, pipeline = _import_transformers()
    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_PATH,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    text_generation_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        max_length=MAX_LENGTH,
        temperature=TEMPERATURE,
        do_sample=True,
        top_p=0.9,
    )

    return HuggingFacePipeline(pipeline=text_generation_pipeline)


def load_embeddings() -> HuggingFaceEmbeddings:
    """加载本地 Embedding 模型。"""
    torch = _import_torch()
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )


def split_documents(documents: list[Document]) -> list[Document]:
    """按项目统一配置对文档分块。"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return text_splitter.split_documents(documents)


def build_vector_store_from_documents(
    documents: list[Document],
    persist_path: str = VECTOR_DB_PATH,
) -> FAISS:
    """使用给定文档列表构建并持久化向量库。"""
    texts = split_documents(documents)
    vectorstore = FAISS.from_documents(texts, load_embeddings())
    vectorstore.save_local(persist_path)
    return vectorstore


def build_vector_store(
    sample_doc_path: Path = SAMPLE_DOC_PATH,
    persist_path: str = VECTOR_DB_PATH,
) -> FAISS:
    """使用示例文档构建向量库。"""
    loader = TextLoader(str(sample_doc_path), encoding="utf-8")
    documents = loader.load()
    return build_vector_store_from_documents(documents, persist_path=persist_path)


def load_vector_store(auto_build: bool = True) -> FAISS:
    """加载向量库，不存在时可自动构建。"""
    embeddings = load_embeddings()

    if not Path(VECTOR_DB_PATH).exists():
        if not auto_build:
            raise FileNotFoundError(f"向量库不存在: {VECTOR_DB_PATH}")
        return build_vector_store()

    try:
        return FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except TypeError:
        return FAISS.load_local(VECTOR_DB_PATH, embeddings)


def build_retrieval_qa_chain(llm: HuggingFacePipeline, vectorstore: FAISS) -> RetrievalQA:
    """创建标准 RAG 链。"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
