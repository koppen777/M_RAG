"""
示例6：Gradio Web交互演示界面

功能：
- Tab1：RAG知识库问答（带来源展示）
- Tab2：Skills可插拔演示（核心：动态启用/禁用技能，Agent自动适应）
- Tab3：多路召回+重排序对比（展示检索优化效果）
- Tab4：Self-RAG自我反思（展示智能化RAG）
- Tab5：系统架构说明
"""
import sys
sys.path.append('..')

import os
import math
import datetime
import gradio as gr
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
    TEMPERATURE, VECTOR_DB_PATH, RERANKER_MODEL_PATH
)

# 导入Skills架构（文件名含数字前缀，用importlib加载）
import importlib.util, pathlib
_skill_path = pathlib.Path(__file__).parent / "5_skills_agent.py"
_spec = importlib.util.spec_from_file_location("skills_agent", _skill_path)
_skills_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_skills_mod)
SkillRegistry = _skills_mod.SkillRegistry
SkillsAgent   = _skills_mod.SkillsAgent
RAGSkill      = _skills_mod.RAGSkill
CalculatorSkill    = _skills_mod.CalculatorSkill
TextAnalysisSkill  = _skills_mod.TextAnalysisSkill
DateTimeSkill      = _skills_mod.DateTimeSkill

# 导入多路召回+重排序模块
_recall_path = pathlib.Path(__file__).parent / "10_multi_recall_rerank.py"
_recall_spec = importlib.util.spec_from_file_location("multi_recall", _recall_path)
_recall_mod = importlib.util.module_from_spec(_recall_spec)
_recall_spec.loader.exec_module(_recall_mod)
MultiRecallRetriever = _recall_mod.MultiRecallRetriever
Reranker = _recall_mod.Reranker
RetrievalResult = _recall_mod.RetrievalResult

# 导入Self-RAG模块
_self_rag_path = pathlib.Path(__file__).parent / "11_self_rag.py"
_self_rag_spec = importlib.util.spec_from_file_location("self_rag", _self_rag_path)
_self_rag_mod = importlib.util.module_from_spec(_self_rag_spec)
_self_rag_spec.loader.exec_module(_self_rag_mod)
SelfRAGSystem = _self_rag_mod.SelfRAGSystem
SelfRAGResult = _self_rag_mod.SelfRAGResult

# ============================================================
# 全局状态
# ============================================================
_llm = None
_embeddings = None
_vectorstore = None
_qa_chain = None
_registry = None
_agent = None
_multi_retriever = None
_reranker = None
_documents = None
_self_rag = None


def init_models():
    """初始化所有模型（只执行一次）"""
    global _llm, _embeddings, _vectorstore, _qa_chain, _registry, _agent
    global _multi_retriever, _reranker, _documents, _self_rag

    print("[初始化] 加载Embedding模型...")
    _embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # 加载文档（用于多路召回）
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_docs.txt')
    loader = TextLoader(data_path, encoding='utf-8')
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    _documents = splitter.split_documents(documents)

    if os.path.exists(VECTOR_DB_PATH):
        print("[初始化] 加载向量库...")
        try:
            _vectorstore = FAISS.load_local(
                VECTOR_DB_PATH, _embeddings,
                allow_dangerous_deserialization=True
            )
        except TypeError:
            _vectorstore = FAISS.load_local(VECTOR_DB_PATH, _embeddings)
    else:
        print("[初始化] 构建向量库...")
        _vectorstore = FAISS.from_documents(_documents, _embeddings)
        _vectorstore.save_local(VECTOR_DB_PATH)

    print("[初始化] 加载LLM模型...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH, torch_dtype=torch.float16,
        device_map="auto", trust_remote_code=True
    )
    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=300, temperature=TEMPERATURE,
        do_sample=True, top_p=0.9,
    )
    _llm = HuggingFacePipeline(pipeline=pipe)

    # RAG问答链
    retriever = _vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})
    _qa_chain = RetrievalQA.from_chain_type(
        llm=_llm, chain_type="stuff",
        retriever=retriever, return_source_documents=True
    )

    # Skills Registry
    print("[初始化] 构建Skills Registry...")
    _registry = SkillRegistry()
    _registry.register(RAGSkill(EMBEDDING_MODEL_PATH, VECTOR_DB_PATH))
    _registry.register(CalculatorSkill())
    _registry.register(TextAnalysisSkill())
    _registry.register(DateTimeSkill())
    _agent = SkillsAgent(llm=_llm, registry=_registry)

    # 多路召回检索器
    print("[初始化] 构建多路召回检索器...")
    _multi_retriever = MultiRecallRetriever(
        embeddings=_embeddings,
        vector_store_path=VECTOR_DB_PATH,
        documents=_documents
    )

    # Reranker
    print("[初始化] 加载Reranker...")
    _reranker = Reranker(model_path=RERANKER_MODEL_PATH)

    # Self-RAG系统
    print("[初始化] 构建Self-RAG系统...")
    _self_rag = SelfRAGSystem(
        llm=_llm,
        embeddings=_embeddings,
        vector_store_path=VECTOR_DB_PATH,
        documents=_documents
    )

    print("[初始化] 完成！")


# ============================================================
# Tab1：RAG问答
# ============================================================
def rag_query(question: str, history: list):
    if not question.strip():
        return history, "", ""
    if _qa_chain is None:
        return history, "", "模型未初始化"

    result = _qa_chain({"query": question})
    answer = result['result'].strip()
    if '\n\n' in answer:
        answer = answer.split('\n\n')[0]

    sources = result.get('source_documents', [])
    source_md = "**检索到的相关文档片段：**\n"
    for i, doc in enumerate(sources[:2], 1):
        content = doc.page_content.strip()[:200]
        source_md += f"\n> **文档{i}：** {content}..."

    history.append((question, answer))
    return history, "", source_md


# ============================================================
# Tab2：Skills可插拔演示
# ============================================================
SKILL_META = {
    "📚 KnowledgeBase（知识检索）": "KnowledgeBase",
    "🔢 Calculator（数学计算）":     "Calculator",
    "📝 TextAnalysis（文本分析）":   "TextAnalysis",
    "🕐 DateTime（时间日期）":        "DateTime",
}


def update_registry(enabled_labels: list) -> str:
    """根据勾选框更新Registry，返回状态Markdown"""
    if _registry is None:
        return "模型未初始化"

    enabled_names = {SKILL_META[lbl] for lbl in enabled_labels if lbl in SKILL_META}

    for lbl, name in SKILL_META.items():
        if name in enabled_names:
            _registry.enable(name)
        else:
            _registry.disable(name)

    # 构建状态表格
    rows = []
    for info in _registry.list_all():
        status = "✅ 启用" if info['enabled'] else "⛔ 禁用"
        rows.append(f"| {info['emoji']} | **{info['name']}** | {status} |")

    active = [n for n, s in [(info['name'], info['enabled']) for info in _registry.list_all()] if s]
    md = "### SkillRegistry 当前状态\n\n"
    md += "| 图标 | 技能名称 | 状态 |\n|------|----------|------|\n"
    md += "\n".join(rows)
    md += f"\n\n**当前启用技能数：{len(active)} / {len(SKILL_META)}**"
    if active:
        md += f"  →  `{'`, `'.join(active)}`"
    else:
        md += "  →  ⚠️ 无可用技能，Agent将无法完成任务"
    return md


def run_skills_agent(question: str, enabled_labels: list) -> tuple:
    """更新Registry后运行Agent"""
    if not question.strip():
        return "请输入问题", update_registry(enabled_labels)
    if _agent is None:
        return "模型未初始化", ""

    # 先同步Registry状态
    registry_status = update_registry(enabled_labels)

    # 运行Agent
    answer = _agent.run(question)
    return answer, registry_status


# ============================================================
# Tab3：多路召回+重排序对比
# ============================================================
def compare_retrieval(query: str, top_k: int = 3) -> tuple:
    """对比不同检索方法"""
    if not query.strip():
        return "", "", "", ""
    if _multi_retriever is None or _reranker is None:
        return "模型未初始化", "", "", ""

    # 1. 向量检索
    vector_results = _multi_retriever.vector_search(query, top_k=top_k)

    # 2. BM25检索
    bm25_results = _multi_retriever.bm25_search(query, top_k=top_k)

    # 3. 混合检索
    hybrid_results = _multi_retriever.hybrid_search(query, top_k=top_k, vector_weight=0.6)

    # 4. 重排序
    rerank_results = _reranker.rerank(query, hybrid_results.copy(), top_k=top_k)

    # 格式化输出
    def format_results(results, method_name):
        md = f"### {method_name}\n\n"
        for r in results:
            md += f"**排名 #{r.rank}** | 相关性分数: `{r.score:.4f}`\n\n"
            md += f"> {r.doc.page_content[:200]}...\n\n"
            md += "---\n\n"
        return md

    vector_md = format_results(vector_results, "向量检索（FAISS）")
    bm25_md = format_results(bm25_results, "BM25关键词检索")
    hybrid_md = format_results(hybrid_results, "混合检索（向量+BM25）")
    rerank_md = format_results(rerank_results, "重排序（Reranker）")

    return vector_md, bm25_md, hybrid_md, rerank_md


def generate_comparison_chart(query: str, top_k: int = 3) -> str:
    """生成对比分析图表"""
    if not query.strip():
        return ""
    if _multi_retriever is None or _reranker is None:
        return "模型未初始化"

    # 获取各方法结果
    vector_results = _multi_retriever.vector_search(query, top_k=top_k)
    bm25_results = _multi_retriever.bm25_search(query, top_k=top_k)
    hybrid_results = _multi_retriever.hybrid_search(query, top_k=top_k, vector_weight=0.6)
    rerank_results = _reranker.rerank(query, hybrid_results.copy(), top_k=top_k)

    # 计算平均分数
    avg_scores = {
        "向量检索": sum(r.score for r in vector_results) / len(vector_results) if vector_results else 0,
        "BM25检索": sum(r.score for r in bm25_results) / len(bm25_results) if bm25_results else 0,
        "混合检索": sum(r.score for r in hybrid_results) / len(hybrid_results) if hybrid_results else 0,
        "重排序": sum(r.score for r in rerank_results) / len(rerank_results) if rerank_results else 0,
    }

    # 生成对比表格
    md = "## 📊 检索方法对比分析\n\n"
    md += "| 检索方法 | 平均相关性分数 | 技术特点 | 适用场景 |\n"
    md += "|---------|---------------|---------|----------|\n"
    md += f"| 向量检索 | {avg_scores['向量检索']:.4f} | 语义理解，捕捉深层含义 | 语义相似查询 |\n"
    md += f"| BM25检索 | {avg_scores['BM25检索']:.4f} | 关键词匹配，精确查找 | 专有名词、术语查询 |\n"
    md += f"| 混合检索 | {avg_scores['混合检索']:.4f} | 融合语义+关键词 | 综合查询场景 |\n"
    md += f"| 重排序 | {avg_scores['重排序']:.4f} | 精细化相关性判断 | 高精度要求场景 |\n\n"

    # 性能提升分析
    md += "### 🎯 性能提升分析\n\n"
    baseline = avg_scores['向量检索']
    if baseline > 0:
        hybrid_improvement = ((avg_scores['混合检索'] - baseline) / baseline) * 100
        rerank_improvement = ((avg_scores['重排序'] - baseline) / baseline) * 100

        md += f"- **混合检索 vs 向量检索**: {hybrid_improvement:+.2f}% 提升\n"
        md += f"- **重排序 vs 向量检索**: {rerank_improvement:+.2f}% 提升\n\n"

    md += "### 💡 技术说明\n\n"
    md += "1. **多路召回**：同时使用向量检索和BM25检索，提高召回率\n"
    md += "2. **混合检索**：融合两种检索结果，平衡语义理解和关键词匹配\n"
    md += "3. **重排序**：使用专门的Reranker模型对结果重新排序，提升精准度\n"

    return md


# ============================================================
# Tab4：Self-RAG对比
# ============================================================
def run_self_rag_comparison(query: str) -> tuple:
    """运行Self-RAG对比"""
    if not query.strip():
        return "", "", "", ""
    if _self_rag is None or _vectorstore is None or _llm is None:
        return "模型未初始化", "", "", ""

    # 1. 普通RAG
    normal_docs = _vectorstore.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content[:200] for doc in normal_docs])
    prompt = f"基于以下内容回答：{context}\n\n问题：{query}\n答案："
    try:
        normal_answer = _llm(prompt)
        if '\n\n' in normal_answer:
            normal_answer = normal_answer.split('\n\n')[0]
        normal_answer = normal_answer.strip()[:500]
    except:
        normal_answer = "生成答案时出错"

    # 2. Self-RAG
    self_rag_result = _self_rag.run(query, enable_second_retrieval=True)

    # 格式化普通RAG结果
    normal_md = "### 普通RAG流程\n\n"
    normal_md += "**步骤：**\n"
    normal_md += "1. 检索文档（无判断，直接检索）\n"
    normal_md += "2. 生成答案（无验证）\n\n"
    normal_md += f"**检索文档数：** {len(normal_docs)}\n\n"
    normal_md += f"**生成答案：**\n\n{normal_answer}\n\n"
    normal_md += "**问题：** 无法判断检索是否必要，无法验证文档相关性，无法评估答案质量"

    # 格式化Self-RAG结果
    sr = self_rag_result
    self_rag_md = "### Self-RAG流程\n\n"
    self_rag_md += "**推理步骤：**\n\n"
    for step in sr.reasoning_steps:
        self_rag_md += f"- {step}\n"
    self_rag_md += f"\n**检索必要性：** {sr.need_retrieval.value}\n"
    self_rag_md += f"**召回文档数：** {len(sr.retrieved_docs)}\n"
    self_rag_md += f"**相关文档数：** {len(sr.relevant_docs)}\n"
    self_rag_md += f"**答案支持度：** {sr.support_score.value}\n"
    self_rag_md += f"**二次检索：** {'是' if sr.need_second_retrieval else '否'}\n\n"
    self_rag_md += f"**最终答案：**\n\n{sr.final_answer if sr.final_answer else sr.answer}\n\n"
    self_rag_md += "**优势：** 智能判断、相关性验证、答案评估、自适应优化"

    # 对比分析
    comparison_md = "## 📊 技术对比\n\n"
    comparison_md += "| 维度 | 普通RAG | Self-RAG |\n"
    comparison_md += "|------|---------|----------|\n"
    comparison_md += "| 检索判断 | ❌ 无判断，总是检索 | ✅ 智能判断是否需要检索 |\n"
    comparison_md += "| 相关性验证 | ❌ 不验证 | ✅ 过滤不相关文档 |\n"
    comparison_md += "| 答案评估 | ❌ 不评估 | ✅ 评估答案支持度 |\n"
    comparison_md += "| 自适应优化 | ❌ 无优化 | ✅ 支持度不足时二次检索 |\n"
    comparison_md += f"| 检索文档数 | {len(normal_docs)} | {len(sr.retrieved_docs)} |\n"
    comparison_md += f"| 相关文档数 | {len(normal_docs)} (未验证) | {len(sr.relevant_docs)} (已验证) |\n\n"

    comparison_md += "### 🎯 Self-RAG的核心价值\n\n"
    comparison_md += "1. **减少不必要的检索**：简单问题直接回答，节省计算资源\n"
    comparison_md += "2. **提高答案质量**：过滤不相关文档，减少噪音\n"
    comparison_md += "3. **增强可信度**：评估答案支持度，用户知道答案可靠性\n"
    comparison_md += "4. **自我修正**：答案质量不佳时自动优化\n"

    # 检索文档详情
    docs_md = "### 检索文档详情\n\n"
    docs_md += "**普通RAG检索的文档：**\n\n"
    for i, doc in enumerate(normal_docs[:3], 1):
        docs_md += f"{i}. {doc.page_content[:150]}...\n\n"

    docs_md += "**Self-RAG相关文档：**\n\n"
    for i, (doc, relevance) in enumerate(sr.relevant_docs[:3], 1):
        docs_md += f"{i}. [{relevance.value}] {doc.page_content[:150]}...\n\n"

    return normal_md, self_rag_md, comparison_md, docs_md


# ============================================================
# Tab5：架构说明
# ============================================================
ARCHITECTURE_MD = """
## Skills架构 vs 普通Tool：核心区别

| 对比维度 | 普通 Tool | Skills架构 |
|----------|-----------|------------|
| 工具管理 | 列表写死，改代码才能增减 | SkillRegistry动态注册/注销 |
| 可插拔性 | ❌ 不支持运行时增减 | ✅ 运行时随时启用/禁用 |
| 接口规范 | 自定义函数，无统一约束 | BaseSkill抽象类，强制统一接口 |
| 可复用性 | 绑定特定Agent | 任意Agent注入相同Registry |
| 状态感知 | Agent不知道有哪些工具 | Registry统一查询，Agent自动适应 |

## Skills架构图

```
┌─────────────────────────────────────────┐
│            SkillRegistry                │
│  ┌──────────┐  ┌────────────┐          │
│  │ RAGSkill │  │Calculator  │  ... 更多 │
│  │  📚启用  │  │  🔢禁用   │          │
│  └──────────┘  └────────────┘          │
│         get_active_tools()              │
└───────────────┬─────────────────────────┘
                │ 只传入已启用的Tool
                ▼
┌───────────────────────────┐
│       SkillsAgent         │
│   (ReAct推理框架)         │
│  Thought → Action         │
│  → Observation → Answer   │
└───────────────────────────┘
```

## RAG流程

```
文档 → 分块 → Embedding → FAISS向量库
                                 │
用户问题 → Embedding → 相似度检索─┘
                         │
                   Top-K相关文档
                         │
                   LLM生成答案
```

## 多路召回+重排序流程

```
                    用户查询
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
   向量检索        BM25检索      (其他检索)
   (语义)         (关键词)
        │              │              │
        └──────────────┼──────────────┘
                       ▼
                  混合召回融合
              (加权合并多路结果)
                       │
                       ▼
                  Reranker重排序
              (精细化相关性判断)
                       │
                       ▼
                  Top-K最终结果
```

## 技术栈
- **框架**：LangChain 0.1.x
- **本地LLM**：Qwen2.5-7B-Instruct
- **Embedding**：text2vec-base-multilingual
- **向量库**：FAISS
- **关键词检索**：BM25 (rank-bm25)
- **重排序**：BGE-Reranker-Base
- **Self-RAG**：检索判断 + 相关性验证 + 答案评估
- **界面**：Gradio 4.x

## Self-RAG流程

```
用户查询
    │
    ▼
[判断] 是否需要检索？
    │
    ├─ 否 → 直接回答
    │
    └─ 是 → 检索文档
              │
              ▼
        [验证] 文档是否相关？
              │
              ├─ 过滤不相关文档
              │
              ▼
        生成答案
              │
              ▼
        [评估] 答案是否有支持？
              │
              ├─ 支持度高 → 返回答案
              │
              └─ 支持度低 → 二次检索 → 重新生成
```
"""


# ============================================================
# 构建Gradio界面
# ============================================================
def build_ui():
    all_skill_labels = list(SKILL_META.keys())

    with gr.Blocks(
        title="LangChain RAG + Skills 演示系统",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown("""
        # LangChain RAG + Skills Agent 演示系统
        **本地大模型 · 知识库检索 · 可插拔技能体系**
        """)

        with gr.Tabs():

            # ── Tab1：RAG问答 ───────────────────────────────
            with gr.Tab("📚 RAG 知识库问答"):
                gr.Markdown("### 基于本地知识库的检索增强生成（RAG）\n> 展示：文档检索 + LLM生成 + 来源溯源")
                chatbot = gr.Chatbot(height=380, label="对话记录")
                with gr.Row():
                    q_box = gr.Textbox(placeholder="输入问题，如：什么是RAG技术？", label="问题", scale=4)
                    send_btn = gr.Button("发送", variant="primary", scale=1)
                source_box = gr.Markdown(label="检索来源")
                gr.Examples(
                    examples=["什么是RAG技术？", "LangChain支持哪些语言模型？",
                               "向量数据库有哪些选择？", "Skills架构有什么优势？"],
                    inputs=q_box, label="示例问题"
                )
                send_btn.click(rag_query, [q_box, chatbot], [chatbot, q_box, source_box])
                q_box.submit(rag_query, [q_box, chatbot], [chatbot, q_box, source_box])

            # ── Tab2：Skills可插拔演示 ──────────────────────
            with gr.Tab("🔌 Skills 可插拔演示"):
                gr.Markdown("""
                ### Skills架构核心优势演示
                **操作步骤：** 勾选/取消技能 → 点击「更新技能」→ 提问 → 观察Agent能力变化
                > 关键点：禁用某技能后，Agent会主动说明自己没有对应能力——这就是可插拔的价值
                """)

                with gr.Row():
                    with gr.Column(scale=2):
                        skill_checkboxes = gr.CheckboxGroup(
                            choices=all_skill_labels,
                            value=all_skill_labels,  # 默认全部启用
                            label="🔧 技能开关（勾选=启用）",
                        )
                        update_btn = gr.Button("更新技能状态", variant="secondary")
                        registry_display = gr.Markdown(label="SkillRegistry状态")

                    with gr.Column(scale=3):
                        agent_q = gr.Textbox(
                            placeholder="向Agent提问...",
                            label="问题",
                            lines=2
                        )
                        agent_btn = gr.Button("运行 Skills Agent", variant="primary")
                        agent_output = gr.Textbox(label="Agent回答", lines=6, interactive=False)

                gr.Examples(
                    examples=[
                        [all_skill_labels, "今天是星期几？"],
                        [all_skill_labels, "计算 sqrt(1024) + 2**10"],
                        [["📚 KnowledgeBase（知识检索）"], "RAG技术的工作流程是什么？"],
                        [[], "帮我计算100乘以99"],  # 无技能时Agent说明无法完成
                    ],
                    inputs=[skill_checkboxes, agent_q],
                    label="演示示例（最后一条：禁用所有技能，看Agent如何响应）"
                )

                update_btn.click(update_registry, [skill_checkboxes], [registry_display])
                agent_btn.click(run_skills_agent, [agent_q, skill_checkboxes], [agent_output, registry_display])

            # ── Tab3：多路召回+重排序对比 ──────────────────────
            with gr.Tab("🔍 多路召回+重排序对比"):
                gr.Markdown("""
                ### 检索优化技术对比展示
                **核心技术：** 向量检索 → BM25检索 → 混合召回 → Reranker重排序
                > 展示不同检索方法的效果差异，量化提升效果
                """)

                with gr.Row():
                    compare_q = gr.Textbox(
                        placeholder="输入查询问题...",
                        label="查询问题",
                        scale=4
                    )
                    compare_btn = gr.Button("对比检索方法", variant="primary", scale=1)

                with gr.Row():
                    top_k_slider = gr.Slider(
                        minimum=1, maximum=5, value=3, step=1,
                        label="返回结果数量 (Top-K)"
                    )

                gr.Examples(
                    examples=[
                        "什么是RAG技术？",
                        "向量数据库有哪些选择？",
                        "LangChain的核心概念是什么？",
                        "如何使用FAISS进行相似度检索？"
                    ],
                    inputs=compare_q,
                    label="示例查询"
                )

                # 对比分析
                analysis_box = gr.Markdown(label="对比分析")

                # 四种方法的结果展示
                with gr.Row():
                    with gr.Column():
                        vector_box = gr.Markdown(label="方法1：向量检索")
                    with gr.Column():
                        bm25_box = gr.Markdown(label="方法2：BM25检索")

                with gr.Row():
                    with gr.Column():
                        hybrid_box = gr.Markdown(label="方法3：混合检索")
                    with gr.Column():
                        rerank_box = gr.Markdown(label="方法4：重排序")

                # 绑定事件
                compare_btn.click(
                    lambda q, k: (
                        generate_comparison_chart(q, int(k)),
                        *compare_retrieval(q, int(k))
                    ),
                    [compare_q, top_k_slider],
                    [analysis_box, vector_box, bm25_box, hybrid_box, rerank_box]
                )

            # ── Tab4：Self-RAG对比 ──────────────────────
            with gr.Tab("🧠 Self-RAG 自我反思"):
                gr.Markdown("""
                ### Self-RAG：让RAG系统学会自我反思
                **核心技术：** 检索必要性判断 → 相关性验证 → 答案支持度评估 → 自适应二次检索
                > 展示普通RAG vs Self-RAG的差异，体现智能化提升
                """)

                with gr.Row():
                    self_rag_q = gr.Textbox(
                        placeholder="输入查询问题...",
                        label="查询问题",
                        scale=4
                    )
                    self_rag_btn = gr.Button("运行对比", variant="primary", scale=1)

                gr.Examples(
                    examples=[
                        "什么是RAG技术？",
                        "LangChain支持哪些语言模型？",
                        "向量数据库有哪些选择？",
                        "你好"  # 测试无需检索的情况
                    ],
                    inputs=self_rag_q,
                    label="示例查询"
                )

                # 对比分析
                self_rag_comparison = gr.Markdown(label="对比分析")

                # 两种方法的结果展示
                with gr.Row():
                    with gr.Column():
                        normal_rag_result = gr.Markdown(label="普通RAG")
                    with gr.Column():
                        self_rag_result = gr.Markdown(label="Self-RAG")

                # 检索文档详情
                docs_detail = gr.Markdown(label="检索文档详情")

                # 绑定事件
                self_rag_btn.click(
                    run_self_rag_comparison,
                    [self_rag_q],
                    [normal_rag_result, self_rag_result, self_rag_comparison, docs_detail]
                )

            # ── Tab5：架构说明 ──────────────────────────────
            with gr.Tab("📖 系统架构说明"):
                gr.Markdown(ARCHITECTURE_MD)

    return demo


if __name__ == "__main__":
    print("=" * 60)
    print("LangChain RAG + Skills Web演示系统")
    print("=" * 60)

    init_models()

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )
