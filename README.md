# LangChain RAG Demo

一个基于本地模型的 LangChain / RAG 演示项目，面向 WSL + Python + conda 环境，适合课程展示、导师汇报和后续扩展。

## Current Capabilities

- Basic chain demo
- Baseline RAG with FAISS
- Conversation memory demo
- ReAct agent demo
- Skills-based agent registry
- Gradio web demo
- HyDE retrieval demo
- StepDecompose multi-hop RAG demo

## WSL Storage Rule

本项目默认按下面的原则运行：

- 模型目录优先放在挂载盘，例如 `/mnt/d/Tools/Models`
- 运行期缓存、向量库、Hugging Face 缓存默认写入项目目录下的 `runtime/`
- 不默认写入 WSL 自带 home 目录，尽量避免额外占用 C 盘

详细说明见 [WSL_STORAGE_GUIDE.md](/D:/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/WSL_STORAGE_GUIDE.md)。

## Environment

### 1. Activate conda

```bash
conda activate llama_factory
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

如果你需要复现实验环境，也可以使用：

```bash
conda env update -n llama_factory -f environment.yml
```

### 3. Optional environment variables

如果你的模型和缓存不在默认路径，可以先设置：

```bash
export LANGCHAIN_MODEL_BASE=/mnt/d/Tools/Models
export LANGCHAIN_RUNTIME_BASE=/mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/runtime
export LANGCHAIN_CACHE_BASE=/mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/runtime/cache
```

## Quick Start

### Start from the menu

```bash
./run.sh
```

### Run a single script directly

```bash
cd src
python 2_rag_system.py
```

## Demo Entry Points

- `src/0_check_env.py`: environment check
- `src/1_basic_chain.py`: basic chain
- `src/2_rag_system.py`: baseline RAG
- `src/3_conversation_memory.py`: conversation memory
- `src/4_agent_demo.py`: basic ReAct agent
- `src/5_rag_simple.py`: compact RAG demo
- `src/5_skills_agent.py`: skills registry + agent
- `src/6_web_demo.py`: Gradio web demo
- `src/7_hyde_rag.py`: HyDE retrieval comparison
- `src/8_step_decompose_rag.py`: multi-hop decomposition RAG
- `src/9_eval_compare.py`: small benchmark and comparison report
- `src/apps/run_single_agent.py`: Week 1 单 Agent 统一入口
- `src/apps/compare_three_versions.py`: Week 1 三版本对比

评测说明见 [EVAL_GUIDE.md](/D:/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/EVAL_GUIDE.md)。

## Week 1 Agent Refactor

第一周先完成最小闭环，不推翻现有 RAG：

- `src/tools/`: 把 RAG、计算、本地文件读取沉淀为工具
- `src/workflows/single_agent.py`: 单 Agent 工作流
- `src/apps/run_single_agent.py`: 单 Agent 入口
- `src/apps/compare_three_versions.py`: 三版本对比入口

推荐先运行：

```bash
cd langchain_demo/src
python apps/compare_three_versions.py
```

如果本地推理较慢，建议先跑轻量模式：

```bash
cd langchain_demo/src
python apps/compare_three_versions.py --versions traditional rule --question "什么是RAG技术？"
python apps/compare_three_versions.py --versions agent --question "什么是RAG技术？" --fast-agent --max-new-tokens 48
```

## Week 1 演示建议

建议把第一周演示拆成三段，不要一次把所有问题都跑完：

### 1. 演示目标

- 传统 RAG：每次都检索
- 规则路由 RAG：先判断，再决定是否检索
- 单 Agent + Tools：把 RAG 变成工具，由 Agent 决策是否调用

### 2. 推荐演示问题

- `什么是RAG技术？`
- `你好`
- `计算 25 * 4 + 10`

### 3. 推荐演示命令

先演示前两个版本：

```bash
conda run -n llama_factory python langchain_demo/src/apps/compare_three_versions.py --versions traditional rule --question "什么是RAG技术？" --max-new-tokens 64
```

再单独演示 Agent：

```bash
conda run -n llama_factory python langchain_demo/src/apps/compare_three_versions.py --versions agent --question "什么是RAG技术？" --fast-agent --max-new-tokens 48
```

如果要展示“不需要检索”的能力：

```bash
conda run -n llama_factory python langchain_demo/src/apps/compare_three_versions.py --versions rule agent --question "你好" --fast-agent --max-new-tokens 32
```

### 4. 演示时怎么讲

可以按这个顺序说：

- 第一版是传统 RAG，特点是无论什么问题都先检索，优点是流程稳定，缺点是有很多无效检索。
- 第二版是规则路由 RAG，本质上是在 RAG 前面加一层判断，能减少无意义检索，但决策逻辑是人工写死的。
- 第三版是单 Agent + Tools，我把原来的 RAG 能力改造成了一个工具，Agent 自己决定什么时候调用检索、什么时候直接回答。
- 这说明项目方向已经从“检索增强”过渡到“决策增强”，RAG 不再是主流程，而是 Agent 的一个能力模块。

### 5. 演示重点

- 不要强调“我做了一个很聪明的 Agent”
- 要强调“我把已有 RAG 能力模块化，开始进入 Agent 工作流”
- 第一周核心不是复杂功能，而是完成架构转向

## Suggested Presentation Flow

1. Start with `2_rag_system.py` to explain the standard RAG pipeline.
2. Show `6_web_demo.py` for visual interaction.
3. Compare `7_hyde_rag.py` with baseline retrieval.
4. Use `8_step_decompose_rag.py` to explain multi-hop reasoning.
5. If needed, use `5_skills_agent.py` to discuss modular agent design.

## Next Technical Upgrades

最值得继续做的方向：

- 小型评测集与指标对比
- 混合检索与 reranker
- 更合理的 chunk 策略
- LangGraph 工作流化
- 引用和可解释性增强
- 环境复现与实验记录整理
