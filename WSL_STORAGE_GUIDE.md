# WSL Storage Guide

这份说明专门针对当前项目的 WSL 使用方式，目标是尽量不额外占用 C 盘空间。

## Core Principle

WSL 默认的 Linux 文件系统通常落在 Windows 的 C 盘。

因此下面这些内容不要默认放在 WSL home 目录里：

- conda env
- conda package cache
- Hugging Face cache
- sentence-transformers cache
- 项目运行时向量库
- 大模型目录

推荐统一放到挂载盘，例如 `/mnt/d/...`。

## Recommended Layout

```bash
/mnt/d/Tools/Models/
/mnt/d/Tools/Conda/envs/
/mnt/d/Tools/Conda/pkgs/
/mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/runtime/
```

## Conda Configuration

如果你想让 conda 环境和包缓存也尽量不占 C 盘，可以在 WSL 中配置：

```bash
conda config --add envs_dirs /mnt/d/Tools/Conda/envs
conda config --add pkgs_dirs /mnt/d/Tools/Conda/pkgs
```

检查结果：

```bash
conda config --show envs_dirs
conda config --show pkgs_dirs
```

## Project Runtime Variables

项目支持以下环境变量：

```bash
export LANGCHAIN_MODEL_BASE=/mnt/d/Tools/Models
export LANGCHAIN_RUNTIME_BASE=/mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/runtime
export LANGCHAIN_CACHE_BASE=/mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/runtime/cache
export LANGCHAIN_VECTOR_DB_PATH=/mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/runtime/vector_store
```

如果不设置，项目默认会把运行期内容写到仓库下的 `runtime/` 目录。

## Hugging Face Cache

项目会自动把这些变量定向到挂载盘路径：

- `HF_HOME`
- `TRANSFORMERS_CACHE`
- `SENTENCE_TRANSFORMERS_HOME`
- `XDG_CACHE_HOME`

这一步已经在 [config.py](/D:/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/config/config.py) 和 [run.sh](/D:/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo/run.sh) 里处理。

## Practical Notes

- 项目代码放在 `/mnt/d/...` 没问题，适合当前目标。
- 模型也继续放在 `/mnt/d/Tools/Models` 就可以。
- 如果后面数据集变大，优先把向量库和评测结果放到 `runtime/` 或单独的 D 盘目录。
- 不建议把大型模型缓存放在 `/home/<user>/.cache`。
- 不建议把 conda 新环境继续默认创建到 WSL 内部文件系统。

## Minimal Startup

```bash
conda activate llama_factory
cd /mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo
./run.sh
```
