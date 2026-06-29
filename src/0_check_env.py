"""
Environment check script for the WSL-based local LangChain demo.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.config import (  # noqa: E402
    EMBEDDING_MODEL_PATH,
    LLM_MODEL_PATH,
    VECTOR_DB_PATH,
)


def _print_path_status(label: str, path_str: str) -> None:
    path = Path(path_str)
    print(f"{label}: {path}")
    print(f"  exists: {path.exists()}")


def check_environment() -> None:
    print("=" * 60)
    print("LangChain Demo Environment Check")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print(f"Executable: {sys.executable}")
    print(f"Current working directory: {Path.cwd()}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Platform: {sys.platform}")
    if os.name == "nt":
        print("Warning: current interpreter is Windows Python, not WSL Python.")
        print("         Use this script inside WSL after `conda activate llama_factory`.")
    print("")

    libraries = [
        "torch",
        "transformers",
        "langchain",
        "langchain_community",
        "sentence_transformers",
        "faiss",
    ]

    print("Libraries:")
    for lib in libraries:
        try:
            module = __import__(lib)
            version = getattr(module, "__version__", "unknown")
            print(f"  OK  {lib}: {version}")
        except ImportError:
            print(f"  MISSING  {lib}")

    try:
        import torch

        print("")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU count: {torch.cuda.device_count()}")
            print(f"GPU[0]: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"CUDA check failed: {exc}")

    print("")
    print("Model and runtime paths:")
    _print_path_status("LLM model path", LLM_MODEL_PATH)
    _print_path_status("Embedding model path", EMBEDDING_MODEL_PATH)
    _print_path_status("Vector DB path", VECTOR_DB_PATH)

    print("")
    print("Cache environment variables:")
    for key in [
        "LANGCHAIN_MODEL_BASE",
        "LANGCHAIN_RUNTIME_BASE",
        "LANGCHAIN_CACHE_BASE",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
        "SENTENCE_TRANSFORMERS_HOME",
        "XDG_CACHE_HOME",
    ]:
        print(f"  {key}={os.getenv(key, '<unset>')}")

    print("")
    print("=" * 60)
    print("Check complete")
    print("=" * 60)


if __name__ == "__main__":
    check_environment()
