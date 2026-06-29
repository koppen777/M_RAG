#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"

export LANGCHAIN_RUNTIME_BASE="${LANGCHAIN_RUNTIME_BASE:-$PROJECT_ROOT/runtime}"
export LANGCHAIN_CACHE_BASE="${LANGCHAIN_CACHE_BASE:-$LANGCHAIN_RUNTIME_BASE/cache}"
export LANGCHAIN_MODEL_BASE="${LANGCHAIN_MODEL_BASE:-/mnt/d/Tools/Models}"
export HF_HOME="${HF_HOME:-$LANGCHAIN_CACHE_BASE/hf_home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$LANGCHAIN_CACHE_BASE/transformers}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-$LANGCHAIN_CACHE_BASE/sentence_transformers}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LANGCHAIN_CACHE_BASE/xdg}"

mkdir -p \
  "$LANGCHAIN_RUNTIME_BASE" \
  "$LANGCHAIN_CACHE_BASE" \
  "$HF_HOME" \
  "$TRANSFORMERS_CACHE" \
  "$SENTENCE_TRANSFORMERS_HOME" \
  "$XDG_CACHE_HOME"

echo "=========================================="
echo "LangChain RAG Demo"
echo "=========================================="
echo "Runtime dir: $LANGCHAIN_RUNTIME_BASE"
echo "Cache dir:   $LANGCHAIN_CACHE_BASE"
echo "Model base:  $LANGCHAIN_MODEL_BASE"
echo ""

if [[ "${CONDA_DEFAULT_ENV:-}" != "llama_factory" ]]; then
  echo "Please activate the conda environment first:"
  echo "  conda activate llama_factory"
  exit 1
fi

cd "$PROJECT_ROOT/src"
python 5_rag_simple.py
