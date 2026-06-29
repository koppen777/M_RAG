# 安装依赖指南

## 问题诊断

你遇到的错误是因为缺少 LangChain 相关依赖包。

## 解决方案

### 方法1：使用 conda 环境安装（推荐）

你已经激活了 `llama_factory` 环境，在该环境中安装依赖：

```bash
# 确保在 llama_factory 环境中
conda activate llama_factory

# 安装核心依赖
pip install langchain==0.1.0 langchain-community==0.0.13

# 或者安装所有依赖
pip install -r requirements.txt
```

### 方法2：分步安装

如果一次性安装失败，可以分步安装：

```bash
# 1. 核心包
pip install langchain==0.1.0
pip install langchain-community==0.0.13

# 2. 向量数据库
pip install faiss-cpu==1.7.4

# 3. 其他依赖（如果还没有）
pip install sentence-transformers
pip install accelerate
pip install tiktoken
```

### 方法3：最小化安装（快速测试）

如果只想快速测试 Agentic RAG，只需安装核心包：

```bash
pip install langchain==0.1.0 langchain-community==0.0.13 faiss-cpu==1.7.4
```

## 验证安装

安装完成后，验证是否成功：

```bash
python -c "import langchain; print(langchain.__version__)"
python -c "from langchain_community.llms import HuggingFacePipeline; print('OK')"
```

## 运行演示

安装成功后，运行对比演示：

```bash
cd /mnt/d/Tools/WSL_Tool/PyProject/Rag_LangChain_Learning/langchain_demo
python src/13_rag_comparison.py
```

或者运行完整的 Agentic RAG 演示：

```bash
python src/12_agentic_rag.py
```

## 常见问题

### Q1: pip 找不到或版本冲突
```bash
# 使用 python -m pip 代替 pip
python -m pip install langchain==0.1.0
```

### Q2: 网络问题导致安装失败
```bash
# 使用国内镜像源
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple langchain==0.1.0
```

### Q3: 依赖冲突
```bash
# 创建新的 conda 环境
conda create -n langchain_demo python=3.10
conda activate langchain_demo
pip install -r requirements.txt
```

## 检查当前环境

查看当前 Python 环境和已安装的包：

```bash
# 查看 Python 路径
which python

# 查看已安装的包
pip list | grep langchain

# 查看 conda 环境
conda env list
```

## 如果还有问题

1. 确认你在正确的 conda 环境中：`conda activate llama_factory`
2. 确认 pip 对应的是 conda 环境的 pip：`which pip`
3. 如果 pip 路径不对，使用：`python -m pip install ...`
