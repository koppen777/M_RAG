# Evaluation Guide

这份说明对应项目里的小型评测集与对比脚本，目标是让你能直接做一轮“可展示的实验对比”。

## What This Adds

对比三类能力：

- Baseline retrieval
- HyDE retrieval
- StepDecompose 多跳回答

输出两类结果：

- 检索对比表
- 回答通过率对比表

## Dataset

评测集文件：

- [eval_questions.json](/D:/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/data/eval_questions.json)

覆盖三类问题：

- 单跳问题
- 口语化查询
- 多跳问题

## Leakage Control

评测脚本构建向量库时会排除 `complex_corpus.txt` 里的 `文档12`。

原因：

- `文档12` 本身就是问题清单和提示说明
- 如果把它也放进向量库，检索会带入评测泄漏
- 这样做后，对比结果更适合给导师展示

## Run

在 WSL 中执行：

```bash
conda activate llama_factory
cd /mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo
python src/9_eval_compare.py
```

如果只想先试跑前几个样本：

```bash
python src/9_eval_compare.py --limit 3
```

## Output

输出文件会写到：

- `runtime/eval_reports/*.json`
- `runtime/eval_reports/*.md`

Markdown 报告很适合直接截图或整理到汇报材料里。

## Suggested Demo Framing

你可以这样讲：

1. 先说明 baseline RAG 作为对照组。
2. 再说明 HyDE 主要优化口语化查询和 query/document 分布偏移。
3. 最后说明 StepDecompose 主要优化多跳问题。
4. 用表格展示不同策略在不同问题类型上的表现差异。

## Current Metric Design

为了保持轻量和可解释，目前采用：

- 检索指标：是否召回预期文档、预期文档覆盖率
- 回答指标：关键术语命中数

这不是严格学术 benchmark，但非常适合课程项目和导师汇报。
