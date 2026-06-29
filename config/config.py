"""
WSL-friendly project configuration.

Default behavior:
- Keep runtime files under the project directory on the mounted drive.
- Keep model/cache paths configurable through environment variables.
- Avoid writing large caches into the default WSL filesystem on C drive.
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Prefer an explicit mounted-drive location. Fall back to the project directory,
# which is already located on D: in the current workspace.
DEFAULT_MODEL_BASE = "/mnt/d/Tools/Models"
MODEL_BASE_PATH = os.getenv("LANGCHAIN_MODEL_BASE", DEFAULT_MODEL_BASE)

# Runtime artifacts should stay on the mounted drive instead of the default WSL
# home directory, because the distro filesystem usually consumes C: space.
RUNTIME_BASE_PATH = Path(
    os.getenv("LANGCHAIN_RUNTIME_BASE", str(PROJECT_ROOT / "runtime"))
).resolve()
CACHE_BASE_PATH = Path(
    os.getenv("LANGCHAIN_CACHE_BASE", str(RUNTIME_BASE_PATH / "cache"))
).resolve()

# Put Hugging Face and sentence-transformers caches on the mounted drive.
os.environ.setdefault("HF_HOME", str(CACHE_BASE_PATH / "hf_home"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(CACHE_BASE_PATH / "transformers"))
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME",
    str(CACHE_BASE_PATH / "sentence_transformers"),
)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_BASE_PATH / "xdg"))

# Ensure runtime directories exist before the application starts writing files.
for path in [
    RUNTIME_BASE_PATH,
    CACHE_BASE_PATH,
    Path(os.environ["HF_HOME"]),
    Path(os.environ["TRANSFORMERS_CACHE"]),
    Path(os.environ["SENTENCE_TRANSFORMERS_HOME"]),
    Path(os.environ["XDG_CACHE_HOME"]),
]:
    path.mkdir(parents=True, exist_ok=True)


# LLM model configuration
LLM_MODEL_PATH = os.getenv(
    "LANGCHAIN_LLM_MODEL_PATH",
    os.path.join(MODEL_BASE_PATH, "Qwen/Qwen2.5-7B-Instruct"),
)
# Alternative example:
# os.environ["LANGCHAIN_LLM_MODEL_PATH"] = os.path.join(
#     MODEL_BASE_PATH, "zai-org_chatglm3-6b"
# )


# Embedding model configuration
EMBEDDING_MODEL_PATH = os.getenv(
    "LANGCHAIN_EMBEDDING_MODEL_PATH",
    os.path.join(MODEL_BASE_PATH, "text2vec-base-multilingual"),
)
# Alternative example:
# os.environ["LANGCHAIN_EMBEDDING_MODEL_PATH"] = os.path.join(
#     MODEL_BASE_PATH, "intfloat-e5-base-v2"
# )


# Vector store configuration
VECTOR_DB_PATH = os.getenv(
    "LANGCHAIN_VECTOR_DB_PATH",
    str(RUNTIME_BASE_PATH / "vector_store"),
)
CHUNK_SIZE = int(os.getenv("LANGCHAIN_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("LANGCHAIN_CHUNK_OVERLAP", "50"))


# RAG / generation configuration
TOP_K_RESULTS = int(os.getenv("LANGCHAIN_TOP_K_RESULTS", "3"))
TEMPERATURE = float(os.getenv("LANGCHAIN_TEMPERATURE", "0.7"))
MAX_LENGTH = int(os.getenv("LANGCHAIN_MAX_LENGTH", "512"))


# Reranker model configuration
RERANKER_MODEL_PATH = os.getenv(
    "LANGCHAIN_RERANKER_MODEL_PATH",
    os.path.join(MODEL_BASE_PATH, "bge-reranker-base"),
)
