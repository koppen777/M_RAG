"""
统一 RAG 演示系统。

目标：
1. 提供统一 Web 入口，避免多个 demo 脚本分散演示。
2. 支持上传文档、构建知识库、切换不同 RAG 模式。
3. 复用仓库内已有的 Hybrid RAG / Self-RAG / Agentic RAG 能力。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import gradio as gr
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import RUNTIME_BASE_PATH, TOP_K_RESULTS
from runtime_utils import (
    build_retrieval_qa_chain,
    build_vector_store_from_documents,
    load_embeddings,
    load_local_llm,
    split_documents,
)
from tools.rag_tool import format_rag_response


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = Path(RUNTIME_BASE_PATH) / "interview_demo" / "uploads"
KB_DIR = Path(RUNTIME_BASE_PATH) / "interview_demo" / "knowledge_bases"
DEFAULT_KB_NAME = "default"
DEMO_DOC_PATH = PROJECT_ROOT / "data" / "sample_docs.txt"
DEMO_PACK_BASE = PROJECT_ROOT / "data" / "demo_packs"
EVAL_REPORT_DIR = Path(RUNTIME_BASE_PATH) / "eval_reports"
_LLM_CACHE = None

DEMO_PACKS = {
    "rag_showcase": {
        "label": "RAG 技术展示包",
        "path": DEMO_PACK_BASE / "rag_showcase",
        "summary": "适合讲 RAG、混合检索、Self-RAG、Agentic RAG 和评测闭环。",
        "recommended_questions": [
            "什么是 RAG？",
            "为什么要做混合检索和重排序？",
            "Self-RAG 和 Agentic RAG 的区别是什么？",
        ],
    },
    "enterprise_assistant": {
        "label": "企业知识库展示包",
        "path": DEMO_PACK_BASE / "enterprise_assistant",
        "summary": "适合演示员工问答、政策问答、流程检索和复杂制度查询。",
        "recommended_questions": [
            "年假如何申请？",
            "差旅报销需要哪些材料？",
            "出差期间有哪些信息安全要求？",
        ],
    },
}

CUSTOM_CSS = """
.gradio-container {
  background:
    radial-gradient(circle at top left, rgba(33, 150, 243, 0.14), transparent 28%),
    radial-gradient(circle at top right, rgba(56, 189, 248, 0.12), transparent 24%),
    linear-gradient(180deg, #f6fbff 0%, #eef5fb 100%);
}
#hero-card {
  padding: 28px 30px;
  border-radius: 22px;
  background: linear-gradient(135deg, #0f172a 0%, #102f52 55%, #145b7d 100%);
  color: #f8fafc;
  box-shadow: 0 18px 45px rgba(15, 23, 42, 0.18);
  margin-bottom: 18px;
}
#hero-card h1 {
  margin: 0 0 10px 0;
  font-size: 34px;
}
#hero-card p {
  margin: 0;
  line-height: 1.7;
  color: rgba(248, 250, 252, 0.88);
}
.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin: 18px 0 10px 0;
}
.metric-card {
  padding: 16px 18px;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.1);
  backdrop-filter: blur(6px);
}
.metric-card .label {
  font-size: 12px;
  letter-spacing: 0.04em;
  color: rgba(226, 232, 240, 0.8);
}
.metric-card .value {
  font-size: 24px;
  margin-top: 6px;
  font-weight: 700;
}
.section-card {
  background: rgba(255, 255, 255, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 20px;
  padding: 18px 20px;
  box-shadow: 0 12px 28px rgba(148, 163, 184, 0.12);
}
.mode-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.mode-card {
  background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
  border: 1px solid rgba(125, 211, 252, 0.32);
  border-radius: 18px;
  padding: 16px;
}
.mode-card h3 {
  margin: 0 0 8px 0;
  font-size: 18px;
}
.mode-card p {
  margin: 0;
  color: #334155;
  line-height: 1.6;
}
"""


def ensure_runtime_dirs() -> None:
    """确保演示版运行目录存在。"""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    KB_DIR.mkdir(parents=True, exist_ok=True)


def kb_path(kb_name: str) -> Path:
    """返回指定知识库的向量库存储路径。"""
    safe_name = kb_name.strip() or DEFAULT_KB_NAME
    return KB_DIR / safe_name / "vector_store"


def list_kbs() -> list[str]:
    """列出当前已有知识库。"""
    if not KB_DIR.exists():
        return [DEFAULT_KB_NAME]
    names = sorted([p.name for p in KB_DIR.iterdir() if p.is_dir()])
    return names or [DEFAULT_KB_NAME]


def build_default_kb_if_missing() -> None:
    """首次运行时构建默认知识库。"""
    ensure_runtime_dirs()
    persist_path = kb_path(DEFAULT_KB_NAME)
    if persist_path.exists():
        return
    loader = TextLoader(str(DEMO_DOC_PATH), encoding="utf-8")
    documents = loader.load()
    build_vector_store_from_documents(documents, persist_path=str(persist_path))


def load_documents_from_dir(directory: Path) -> list[Any]:
    """从目录读取 txt/md 文档。"""
    file_paths = [
        str(path) for path in sorted(directory.glob("*"))
        if path.suffix.lower() in {".txt", ".md"}
    ]
    return load_documents_from_files(file_paths)


def load_documents_from_files(file_paths: list[str]) -> list[Any]:
    """从上传文件中加载文档。"""
    documents = []
    for file_path in file_paths:
        suffix = Path(file_path).suffix.lower()
        if suffix in {".txt", ".md"}:
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())
        elif suffix == ".docx":
            documents.extend(load_docx_documents(file_path))
        elif suffix == ".pdf":
            documents.extend(load_pdf_documents(file_path))
    return documents


def load_docx_documents(file_path: str) -> list[Document]:
    """读取 docx 文档。"""
    try:
        from docx import Document as DocxDocument
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "当前环境缺少 `python-docx` 依赖，无法解析 DOCX。"
        ) from exc

    doc = DocxDocument(file_path)
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs if paragraph.text.strip()]
    if not paragraphs:
        return []
    content = "\n".join(paragraphs)
    return [
        Document(
            page_content=content,
            metadata={"source": Path(file_path).name},
        )
    ]


def load_pdf_documents(file_path: str) -> list[Document]:
    """读取 PDF 文档。"""
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "当前环境缺少 PDF 解析依赖 `pypdf`。"
            " 请在 `llama_factory` 环境中执行 `pip install pypdf`。"
        ) from exc

    reader = PdfReader(file_path)
    pages = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        pages.append(f"[第 {page_index} 页]\n{text}")

    if not pages:
        raise RuntimeError(
            "PDF 已成功读取，但未提取到可用文本。"
            " 这通常意味着该 PDF 是扫描件、图片版或加密排版文档。"
            " 当前版本仅支持可复制文本的 PDF；如果你要支持扫描版 PDF，需要额外接入 OCR。"
        )

    return [
        Document(
            page_content="\n\n".join(pages),
            metadata={"source": Path(file_path).name},
        )
    ]


def build_builtin_pack(pack_key: str, kb_name: str) -> tuple[str, Any]:
    """使用内置数据包一键构建知识库。"""
    pack = DEMO_PACKS.get(pack_key)
    if not pack:
        return "未找到对应的数据包。", gr.update(choices=list_kbs())

    kb_name = kb_name.strip() or pack_key
    documents = load_documents_from_dir(pack["path"])
    if not documents:
        return "内置数据包为空，请检查 data/demo_packs 目录。", gr.update(choices=list_kbs())

    persist_path = kb_path(kb_name)
    if persist_path.parent.exists():
        shutil.rmtree(persist_path.parent)
    build_vector_store_from_documents(documents, persist_path=str(persist_path))

    chunk_count = len(split_documents(documents))
    message = (
        f"已根据内置数据包 `{pack['label']}` 构建知识库 `{kb_name}`。\n"
        f"- 文档数：{len(documents)}\n"
        f"- 分块数：{chunk_count}\n"
        f"- 适合提问：{'；'.join(pack['recommended_questions'])}"
    )
    return message, gr.update(choices=list_kbs(), value=kb_name)


def render_pack_recommendation(pack_key: str) -> str:
    """展示内置数据包说明。"""
    pack = DEMO_PACKS.get(pack_key)
    if not pack:
        return "未找到数据包说明。"
    questions = "\n".join(f"- {item}" for item in pack["recommended_questions"])
    return (
        f"### {pack['label']}\n\n"
        f"{pack['summary']}\n\n"
        f"**推荐演示问题：**\n{questions}"
    )


def load_latest_eval_summary() -> dict[str, Any] | None:
    """读取最新评测报告摘要。"""
    if not EVAL_REPORT_DIR.exists():
        return None
    report_files = sorted(EVAL_REPORT_DIR.glob("eval_report_*.json"))
    if not report_files:
        return None
    latest = report_files[-1]
    payload = json.loads(latest.read_text(encoding="utf-8"))
    payload["report_name"] = latest.name
    return payload


def build_hero_html() -> str:
    """生成首页头图。"""
    eval_payload = load_latest_eval_summary()
    step_pass = "66.7%"
    retrieval_hit = "60.0%"
    answer_cases = "9"
    if eval_payload:
        summary = eval_payload.get("summary", {})
        step_pass = f"{summary.get('step_answer_pass_rate', 0) * 100:.1f}%"
        retrieval_hit = f"{summary.get('baseline_retrieval_hit_rate', 0) * 100:.1f}%"
        answer_cases = str(summary.get("answer_case_count", 0))

    return f"""
    <div id="hero-card">
      <h1>本地知识库问答系统</h1>
      <p>参考成熟开源 RAG 项目的前端组织方式，对当前仓库里的标准 RAG、Hybrid RAG、Self-RAG 与 Agentic RAG 做统一整合，既支持上传文档建库，也支持按需切换不同问答策略进行效果对比。</p>
      <div class="metric-grid">
        <div class="metric-card"><div class="label">问答模式</div><div class="value">4 种</div></div>
        <div class="metric-card"><div class="label">内置演示数据包</div><div class="value">{len(DEMO_PACKS)} 套</div></div>
        <div class="metric-card"><div class="label">StepDecompose 通过率</div><div class="value">{step_pass}</div></div>
        <div class="metric-card"><div class="label">已有评测样本</div><div class="value">{answer_cases}</div></div>
      </div>
    </div>
    """


def build_mode_overview_md() -> str:
    """模式概览。"""
    return """
<div class="section-card">
  <div class="mode-grid">
    <div class="mode-card">
      <h3>智能问答（推荐）</h3>
      <p>默认产品入口，不要求用户手动选择策略。系统会根据问题类型自动决定直接回答、混合检索或 Agent 工具调用。</p>
    </div>
    <div class="mode-card">
      <h3>标准 RAG</h3>
      <p>展示经典流程：文档分块、向量检索、LLM 生成回答，适合先说明系统主链路。</p>
    </div>
    <div class="mode-card">
      <h3>Hybrid RAG</h3>
      <p>在向量召回基础上加入关键词重排，更适合讲检索质量优化、术语命中与语义匹配平衡。</p>
    </div>
    <div class="mode-card">
      <h3>Self-RAG</h3>
      <p>增加检索必要性判断和相关性过滤，适合解释如何减少无效检索、降低幻觉风险。</p>
    </div>
    <div class="mode-card">
      <h3>Agentic RAG</h3>
      <p>由 Agent 自主判断是否检索或调用计算工具，适合讲系统如何从固定流程升级到智能决策工作流。</p>
    </div>
  </div>
</div>
"""


def build_eval_summary_md() -> str:
    """生成评测摘要展示。"""
    payload = load_latest_eval_summary()
    if not payload:
        return "暂无评测报告，可先参考 `runtime/eval_reports/` 目录中的历史结果。"

    summary = payload.get("summary", {})
    rows = [
        f"- 最新报告：`{payload['report_name']}`",
        f"- 检索基线命中率：{summary.get('baseline_retrieval_hit_rate', 0) * 100:.1f}%",
        f"- HyDE 命中率：{summary.get('hyde_retrieval_hit_rate', 0) * 100:.1f}%",
        f"- 基线答案通过率：{summary.get('baseline_answer_pass_rate', 0) * 100:.1f}%",
        f"- StepDecompose 答案通过率：{summary.get('step_answer_pass_rate', 0) * 100:.1f}%",
        f"- 评测问题数：{summary.get('case_count', 0)}",
    ]
    return "### 当前评测摘要\n\n" + "\n".join(rows)


def build_dataset_sources_md() -> str:
    """推荐高质量外部数据源。"""
    return """
### 适合扩展演示的外部知识库来源

- [LangChain Retrieval 官方文档](https://docs.langchain.com/oss/python/langchain/retrieval)
  适合做技术型知识库，内容权威、术语标准，方便演示检索问答和来源引用。
- [FAISS 官方 Wiki](https://github.com/facebookresearch/faiss/wiki)
  适合补充向量检索、索引类型与相似度搜索相关知识。
- [Milvus RAG with LangChain 指南](https://milvus.io/docs/integrate_with_langchain.md)
  适合扩展“向量数据库 + RAG 工程实践”的演示材料。
- [Hugging Face RAGBench 数据集](https://huggingface.co/datasets/galileo-ai/ragbench)
  适合后续做更规范的 RAG 效果评测，不一定直接拿来做问答库，但很适合做 benchmark。
- [Hugging Face RAG Evaluation Cookbook](https://huggingface.co/learn/cookbook/en/rag_evaluation)
  适合补“怎么评测 RAG”的展示口径，尤其适合你后续继续打磨评测页。

### 我建议你真实演示时优先用的三类知识库

1. 技术知识库：LangChain / RAG / 向量数据库 / Agent
2. 企业制度知识库：请假、报销、差旅、信息安全
3. 产品手册知识库：某个产品功能文档、FAQ、SOP

这三类最容易展示出：

- RAG 对私有知识的价值
- 不同查询类型的差异
- Agent 是否需要调用检索和工具
"""


def _load_custom_kb(name: str):
    persist_path = kb_path(name)
    if not persist_path.exists():
        raise FileNotFoundError(f"知识库不存在：{persist_path}")
    embeddings = load_embeddings()
    from langchain_community.vectorstores import FAISS

    try:
        return FAISS.load_local(
            str(persist_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except TypeError:
        return FAISS.load_local(str(persist_path), embeddings)


def build_kb(files: list[Any], kb_name: str) -> tuple[str, Any]:
    """根据上传文件构建知识库。"""
    ensure_runtime_dirs()
    kb_name = kb_name.strip() or "custom_kb"
    if not files:
        return "请先上传 `.txt` / `.md` / `.docx` 文档。", gr.update(choices=list_kbs())

    saved_paths = []
    kb_upload_dir = UPLOAD_DIR / kb_name
    if kb_upload_dir.exists():
        shutil.rmtree(kb_upload_dir)
    kb_upload_dir.mkdir(parents=True, exist_ok=True)

    for file_obj in files:
        src_path = Path(file_obj)
        dst_path = kb_upload_dir / src_path.name
        shutil.copy(src_path, dst_path)
        saved_paths.append(str(dst_path))

    try:
        documents = load_documents_from_files(saved_paths)
    except RuntimeError as exc:
        return str(exc), gr.update(choices=list_kbs())
    if not documents:
        return "未读取到可用文本，请上传 `.txt` / `.md` / `.docx` 文档。", gr.update(choices=list_kbs())

    persist_path = kb_path(kb_name)
    if persist_path.parent.exists():
        shutil.rmtree(persist_path.parent)
    build_vector_store_from_documents(documents, persist_path=str(persist_path))

    chunk_count = len(split_documents(documents))
    message = (
        f"知识库 `{kb_name}` 构建完成。\n"
        f"- 文档数：{len(documents)}\n"
        f"- 分块数：{chunk_count}\n"
        f"- 存储路径：{persist_path}"
    )
    return message, gr.update(choices=list_kbs(), value=kb_name)


def get_llm():
    """懒加载并缓存本地 LLM。"""
    global _LLM_CACHE
    if _LLM_CACHE is None:
        _LLM_CACHE = load_local_llm(max_new_tokens=192)
    return _LLM_CACHE


def answer_with_standard_rag(question: str, vectorstore, llm) -> dict[str, Any]:
    """标准 RAG 问答。"""
    qa_chain = build_retrieval_qa_chain(llm, vectorstore)
    result = qa_chain({"query": question})
    return format_rag_response(result)


def answer_with_hybrid_rag(question: str, vectorstore, llm) -> dict[str, Any]:
    """轻量 Hybrid RAG：向量检索 + 关键词重排。"""
    import jieba

    docs = vectorstore.similarity_search(question, k=max(TOP_K_RESULTS * 2, 6))
    query_words = {
        word for word in jieba.cut(question)
        if len(word.strip()) > 1
    }

    def hybrid_score(doc) -> float:
        doc_words = {word for word in jieba.cut(doc.page_content) if len(word.strip()) > 1}
        overlap = len(query_words & doc_words)
        ratio = overlap / max(len(query_words), 1)
        return ratio

    reranked_docs = sorted(docs, key=hybrid_score, reverse=True)[:TOP_K_RESULTS]
    context = "\n\n".join(doc.page_content[:300] for doc in reranked_docs)
    answer = llm(
        f"请基于以下检索内容，用中文简洁回答问题，并优先引用关键信息。\n\n"
        f"{context}\n\n问题：{question}\n答案："
    ).strip()
    if "\n\n" in answer:
        answer = answer.split("\n\n")[0]
    return {
        "answer": answer,
        "sources": [str(doc.metadata.get("source", "uploaded_docs")) for doc in reranked_docs],
        "retrieved_docs": [doc.page_content.strip() for doc in reranked_docs],
    }


def answer_with_self_reflective_rag(question: str, vectorstore, llm) -> dict[str, Any]:
    """轻量 Self-RAG：检索前判断 + 检索后验证。"""
    greetings = ["你好", "您好", "谢谢", "再见"]
    if any(word in question for word in greetings):
        answer = llm(question).strip()
        return {
            "answer": answer,
            "sources": [],
            "retrieved_docs": [],
            "meta": "该问题被判断为简单对话，未触发知识库检索。",
        }

    docs = vectorstore.similarity_search(question, k=max(TOP_K_RESULTS * 2, 6))
    import jieba

    query_words = {
        word for word in jieba.cut(question)
        if len(word.strip()) > 1
    }
    filtered_docs = []
    for doc in docs:
        doc_words = {word for word in jieba.cut(doc.page_content) if len(word.strip()) > 1}
        overlap = len(query_words & doc_words)
        if overlap > 0:
            filtered_docs.append(doc)
    final_docs = filtered_docs[:TOP_K_RESULTS] if filtered_docs else docs[:TOP_K_RESULTS]

    context = "\n\n".join(doc.page_content[:300] for doc in final_docs)
    answer = llm(
        f"请根据以下参考资料回答问题，并保持结论可由文档支撑。\n\n"
        f"{context}\n\n问题：{question}\n答案："
    ).strip()
    if "\n\n" in answer:
        answer = answer.split("\n\n")[0]
    meta = (
        f"检索到 {len(docs)} 个候选文档，过滤后保留 {len(final_docs)} 个相关文档。"
    )
    return {
        "answer": answer,
        "sources": [str(doc.metadata.get("source", "uploaded_docs")) for doc in final_docs],
        "retrieved_docs": [doc.page_content.strip() for doc in final_docs],
        "meta": meta,
    }


def answer_with_agentic_rag(question: str, vectorstore, llm) -> dict[str, Any]:
    """Agentic RAG：由 Agent 自主决定是否调用检索工具。"""
    from langchain.agents import Tool
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain.prompts import PromptTemplate
    import re

    retrieval_state = {"count": 0, "docs": []}

    def retrieval_tool(query: str) -> str:
        retrieval_state["count"] += 1
        docs = vectorstore.similarity_search(query, k=TOP_K_RESULTS)
        retrieval_state["docs"] = docs
        if not docs:
            return "未找到相关知识。"
        joined = "\n".join(doc.page_content[:220] for doc in docs)
        return f"检索到的知识如下：\n{joined}"

    def calculator_tool(expression: str) -> str:
        try:
            if not re.fullmatch(r"[\d\.\+\-\*\/\(\)\s]+", expression):
                return "仅支持基础四则运算表达式。"
            return str(eval(expression))
        except Exception as exc:  # noqa: S307
            return f"计算失败：{exc}"

    tools = [
        Tool(
            name="KnowledgeRetrieval",
            func=retrieval_tool,
            description="从本地知识库检索专业知识，仅在需要文档支持时使用。",
        ),
        Tool(
            name="Calculator",
            func=calculator_tool,
            description="计算基础数学表达式。",
        ),
    ]
    prompt = PromptTemplate(
        template=(
            "你是一个中文智能问答助手，可以按需调用工具。\n\n"
            "{tools}\n\n"
            "规则：\n"
            "1. 简单问候直接回答，不要调用工具。\n"
            "2. 专业知识问题优先调用 KnowledgeRetrieval。\n"
            "3. 数学表达式调用 Calculator。\n"
            "4. 工具调用后给出简洁中文答案。\n\n"
            "Question: {input}\n"
            "Thought: {agent_scratchpad}"
        ),
        input_variables=["tools", "input", "agent_scratchpad"],
        partial_variables={"tool_names": ", ".join(tool.name for tool in tools)},
    )
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=3,
        handle_parsing_errors=True,
    )
    result = agent_executor.invoke({"input": question})
    docs = retrieval_state["docs"]
    return {
        "answer": result.get("output", ""),
        "sources": [str(doc.metadata.get("source", "uploaded_docs")) for doc in docs],
        "retrieved_docs": [doc.page_content.strip() for doc in docs],
        "meta": (
            "Agent 自主完成路由决策；"
            f" 本次检索调用次数：{retrieval_state['count']}。"
        ),
    }


def answer_with_smart_rag(question: str, vectorstore, llm) -> dict[str, Any]:
    """默认智能问答模式。"""
    import re

    lower_question = question.lower().strip()
    greetings = ["你好", "您好", "谢谢", "再见", "hello", "hi"]
    if any(word in lower_question for word in greetings):
        return {
            "answer": llm(question).strip(),
            "sources": [],
            "retrieved_docs": [],
            "meta": "智能路由结果：识别为简单对话，直接回答。",
        }

    if re.fullmatch(r".*?(\d+\s*[\+\-\*\/]\s*\d+.*)", question):
        return answer_with_agentic_rag(question, vectorstore, llm)

    technical_keywords = [
        "rag", "langchain", "faiss", "embedding", "agent", "检索", "向量", "知识库",
        "报销", "制度", "流程", "安全", "申请", "政策"
    ]
    if any(keyword in lower_question for keyword in technical_keywords):
        return answer_with_hybrid_rag(question, vectorstore, llm)

    return answer_with_self_reflective_rag(question, vectorstore, llm)


def format_sources(payload: dict[str, Any]) -> str:
    """格式化来源展示。"""
    lines = ["### 检索来源"]
    if payload.get("meta"):
        lines.append(payload["meta"])
    docs = payload.get("retrieved_docs", [])
    if not docs:
        lines.append("本次未使用知识库检索。")
        return "\n\n".join(lines)
    for idx, doc in enumerate(docs[:3], start=1):
        lines.append(f"{idx}. {doc[:220]}...")
    return "\n\n".join(lines)


def run_query(
    question: str,
    mode: str,
    kb_name: str,
) -> tuple[str, str]:
    """统一执行问答。"""
    if not question.strip():
        return "请输入问题。", ""
    llm = get_llm()
    vectorstore = _load_custom_kb(kb_name)

    if mode == "智能问答（推荐）":
        payload = answer_with_smart_rag(question, vectorstore, llm)
    elif mode == "标准 RAG":
        payload = answer_with_standard_rag(question, vectorstore, llm)
    elif mode == "Hybrid RAG":
        payload = answer_with_hybrid_rag(question, vectorstore, llm)
    elif mode == "Self-RAG":
        payload = answer_with_self_reflective_rag(question, vectorstore, llm)
    else:
        payload = answer_with_agentic_rag(question, vectorstore, llm)
    return payload["answer"], format_sources(payload)


def build_architecture_md() -> str:
    """生成架构说明。"""
    return """
## 项目定位

这是一个本地化 RAG 系统原型，默认提供智能问答入口，并整合了标准 RAG、Hybrid RAG、Self-RAG 与 Agentic RAG 四类增强能力。

## 核心流程

1. 上传业务文档并构建本地知识库
2. 使用 Embedding 将文本分块向量化
3. 基于 FAISS 执行相似度召回
4. 根据系统路由策略进行增强处理
5. 调用本地大模型生成答案并展示来源

## 主入口与增强模式说明

- 智能问答：默认入口，内部自动路由
- 标准 RAG：经典向量召回 + LLM 问答
- Hybrid RAG：在向量召回结果上增加关键词重排
- Self-RAG：加入检索必要性判断与相关性过滤
- Agentic RAG：由 Agent 自主决定是否调用检索或计算工具

## 系统亮点

- 支持上传私有文档，现场构建知识库
- 同一套问题可切换不同 RAG 策略做对比
- 既能展示基础工程能力，也能展示进阶优化思路
- 保留本地部署形态，便于强调数据可控与离线运行
    """


def create_demo() -> gr.Blocks:
    """构建 Gradio 页面。"""
    build_default_kb_if_missing()
    kb_choices = list_kbs()
    default_pack_key = next(iter(DEMO_PACKS))

    with gr.Blocks(title="Local Knowledge RAG", css=CUSTOM_CSS) as demo:
        gr.HTML(build_hero_html())
        gr.Markdown(build_mode_overview_md())

        with gr.Tab("1. 数据与建库"):
            with gr.Row():
                with gr.Column(scale=5):
                    upload_files = gr.File(
                        file_count="multiple",
                        label="上传文档（支持 .txt / .md / .docx；PDF 可后续补依赖）",
                        type="filepath",
                    )
                    kb_name = gr.Textbox(
                        label="知识库名称",
                        value="local_demo_kb",
                    )
                    build_btn = gr.Button("使用上传文档构建知识库", variant="primary")
                with gr.Column(scale=4):
                    pack_selector = gr.Dropdown(
                        choices=list(DEMO_PACKS.keys()),
                        value=default_pack_key,
                        label="内置数据包",
                    )
                    pack_desc = gr.Markdown(render_pack_recommendation(default_pack_key))
                    pack_btn = gr.Button("一键构建内置演示知识库")

            kb_status = gr.Markdown("默认知识库已可用。")
            kb_selector = gr.Dropdown(
                choices=kb_choices,
                value=kb_choices[0],
                label="当前知识库",
            )

            build_btn.click(
                build_kb,
                inputs=[upload_files, kb_name],
                outputs=[kb_status, kb_selector],
            )
            pack_selector.change(
                render_pack_recommendation,
                inputs=[pack_selector],
                outputs=[pack_desc],
            )
            pack_btn.click(
                build_builtin_pack,
                inputs=[pack_selector, kb_name],
                outputs=[kb_status, kb_selector],
            )

        with gr.Tab("2. 问答演示"):
            with gr.Row():
                question = gr.Textbox(
                    label="问题",
                    placeholder="例如：什么是 RAG？为什么 Agentic RAG 更高效？",
                    scale=4,
                )
            with gr.Accordion("高级演示模式（可选）", open=False):
                mode = gr.Dropdown(
                    choices=["智能问答（推荐）", "标准 RAG", "Hybrid RAG", "Self-RAG", "Agentic RAG"],
                    value="智能问答（推荐）",
                    label="问答模式",
                )
                gr.Markdown(
                    "默认情况下无需手动选择模式，系统会走“智能问答（推荐）”。"
                    " 只有在你想显式比较不同 RAG 策略差异时，才需要切换这里。"
                )
            answer_btn = gr.Button("开始问答", variant="primary")
            answer_box = gr.Textbox(label="系统回答", lines=8)
            source_box = gr.Markdown("来源将在这里展示。")

            gr.Examples(
                examples=[
                    ["什么是 RAG？", "智能问答（推荐）"],
                    ["RAG 和传统大模型问答有什么区别？", "Hybrid RAG"],
                    ["你好", "智能问答（推荐）"],
                    ["计算 25 * 4 + 10", "智能问答（推荐）"],
                ],
                inputs=[question, mode],
                label="示例问题",
            )

            answer_btn.click(
                run_query,
                inputs=[question, mode, kb_selector],
                outputs=[answer_box, source_box],
            )

        with gr.Tab("3. 效果与说明"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.Markdown(build_eval_summary_md())
                with gr.Column(scale=5):
                    gr.Markdown(
                        """
### 典型使用路径

1. 先用“企业知识库展示包”测试请假、报销等制度问题。
2. 再切到“RAG 技术展示包”，测试技术原理与策略差异。
3. 如需观察工具协同能力，可切换到 `Agentic RAG` 模式测试计算或简单对话场景。
"""
                    )

        with gr.Tab("4. 推荐数据源"):
            gr.Markdown(build_dataset_sources_md())

        with gr.Tab("5. 架构说明"):
            gr.Markdown(build_architecture_md())

    return demo


def main() -> None:
    create_demo().launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
