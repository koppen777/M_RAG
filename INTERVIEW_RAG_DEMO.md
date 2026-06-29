# 面试展示版 RAG 系统

## 项目定位

这是在当前仓库基础上整合出的统一演示版 RAG 项目，目标是用于：

- 面试展示
- 简历项目包装
- 导师汇报 / 课程演示

相比原来多个独立脚本分散演示，这个版本统一提供：

- 文档上传与知识库构建
- 默认智能问答入口
- 多种 RAG 模式切换
- 检索来源展示
- 架构说明页
- 内置演示数据包

## 支持的模式

### 0. 智能问答（推荐）

- 默认产品入口
- 用户无需手动选择策略
- 系统会自动决定直接回答、检索增强还是 Agent 工具调用

### 1. 标准 RAG

- 经典流程：文档分块 -> Embedding -> FAISS 检索 -> LLM 生成
- 适合讲基础能力和系统主链路

### 2. Hybrid RAG

- 在向量召回基础上增加关键词重排
- 适合讲“如何提升检索相关性”

### 3. Self-RAG

- 增加检索必要性判断和相关性过滤
- 适合讲“如何减少无效检索、降低幻觉”

### 4. Agentic RAG

- 由 Agent 自主判断是否调用检索工具或计算工具
- 适合讲“从固定流程 RAG 升级到智能决策工作流”

## 启动方式

这个演示版默认按 **WSL + conda** 环境运行，和项目原有约定保持一致。

### 推荐方式：在 WSL 中启动

```bash
cd /mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo
bash run_interview_demo.sh
```

默认会启动在：

```text
http://127.0.0.1:7861
```

### 如果你从 Windows PowerShell 发起

也建议直接转到 WSL 环境里执行：

```powershell
wsl bash -lc "cd /mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/src && source ~/.bashrc && conda activate llama_factory && python interview_rag_demo.py"
```

不建议把这个演示版当作纯 Windows Python 项目直接运行，因为当前仓库本身主要面向 WSL 环境，模型路径、缓存目录和运行习惯也都更贴近 WSL。

## 演示建议顺序

### 第一部分：先展示“这不是普通聊天”

1. 打开“构建知识库”
2. 上传你自己的 `.txt` / `.md` / `.docx` 文档，或者直接使用内置演示数据包
3. 构建新的知识库

建议准备：

- 一份课程笔记
- 一份技术总结
- 一份项目说明文档

### 第二部分：展示标准 RAG

提问示例：

- `什么是 RAG？`
- `这个知识库里提到了哪些核心技术？`

讲解重点：

- 系统会先检索，再生成答案
- 回答后会展示来源片段

### 第三部分：展示增强版 RAG

正常演示时建议先用 `智能问答（推荐）`

如果你想强调“我做过多种策略对比”，再切到 `Hybrid RAG` 或 `Self-RAG`

提问示例：

- `RAG 和传统问答有什么区别？`
- `你好`

讲解重点：

- Hybrid RAG 更强调检索质量优化
- Self-RAG 会判断简单问候是否需要检索

### 第四部分：展示 Agentic RAG

提问示例：

- `计算 25 * 4 + 10`
- `什么是 Agentic RAG？`

讲解重点：

- 专业知识问题触发检索
- 计算问题走工具
- 简单对话可直接回答

## 简历可用表述

可以将这个项目写成：

> 基于 LangChain 与本地大模型构建统一的 RAG 智能问答系统，支持文档上传建库、向量检索、混合重排、Self-RAG 反思机制与 Agent 工具路由，实现从标准 RAG 到 Agentic RAG 的完整演示闭环。

## 当前实现文件

- `src/interview_rag_demo.py`：统一演示入口
- `src/runtime_utils.py`：公共运行时能力
- `run_interview_demo.sh`：WSL 启动脚本
- `src/10_multi_recall_rerank.py`：多路召回 / 重排参考实现
- `src/11_self_rag.py`：Self-RAG 参考实现
- `src/12_agentic_rag.py`：Agentic RAG 参考实现
- `data/demo_packs/`：内置演示知识库

## 当前上传格式支持

- 已支持：`.txt`、`.md`、`.docx`、`.pdf`

## 后续可继续增强

如果你后面还想继续打磨到更像正式项目，可以再做：

1. 增加 PDF / DOCX 解析
2. 增加 FastAPI 后端接口
3. 增加登录、知识库管理页
4. 增加评测看板和问答日志
5. 将 Agent 工作流升级为 LangGraph
