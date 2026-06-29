#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"

# Keep runtime artifacts and caches on the mounted drive, not in the default
# WSL distro filesystem on C:.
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

echo "================================"
echo "LangChain Demo"
echo "================================"
echo ""
echo "Conda env: llama_factory"
echo "Runtime dir: $LANGCHAIN_RUNTIME_BASE"
echo "Cache dir:   $LANGCHAIN_CACHE_BASE"
echo "Model base:  $LANGCHAIN_MODEL_BASE"
echo ""

source ~/anaconda3/etc/profile.d/conda.sh
conda activate llama_factory

cd "$PROJECT_ROOT/src"

echo "Select a demo:"
echo "0. Environment check"
echo "1. Basic chain"
echo "2. RAG system"
echo "3. Conversation memory"
echo "4. Agent demo"
echo "5. Simple RAG demo"
echo "6. Gradio web demo"
echo "7. HyDE RAG demo"
echo "8. StepDecompose RAG demo"
echo ""

read -r -p "Choice (0-8): " choice

case "$choice" in
  0) python 0_check_env.py ;;
  1) python 1_basic_chain.py ;;
  2) python 2_rag_system.py ;;
  3) python 3_conversation_memory.py ;;
  4) python 4_agent_demo.py ;;
  5) python 5_rag_simple.py ;;
  6) python 6_web_demo.py ;;
  7) python 7_hyde_rag.py ;;
  8) python 8_step_decompose_rag.py ;;
  *) echo "Invalid choice" ;;
esac
