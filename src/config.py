"""Paths, environment variables and LlamaIndex global settings."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_FILE = DATA_DIR / "eval" / "questions.jsonl"
STORAGE_DIR = ROOT_DIR / "storage"

load_dotenv(ROOT_DIR / ".env")


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    path = Path(value) if value else default
    return path if path.is_absolute() else ROOT_DIR / path


CHROMA_PATH = _path_from_env("CHROMA_PATH", STORAGE_DIR / "chroma")
# Splitted nodes are cached here so BM25 does not re-read raw documents on every query.
NODES_PATH = _path_from_env("NODES_PATH", STORAGE_DIR / "nodes.json")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION") or "enterprise_kb"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE") or 256)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP") or 40)
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K") or 20)
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N") or 5)


def setup_llamaindex() -> None:
    """Configure the global LLM and embedding model from environment variables."""
    # Imported lazily so commands that do not call a model (e.g. indexing helpers,
    # tests) work without the Google integration installed.
    from llama_index.core import Settings
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
    from llama_index.llms.google_genai import GoogleGenAI

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your .env file (see README)."
        )

    Settings.llm = GoogleGenAI(
        model=os.getenv("GEMINI_LLM_MODEL") or "gemini-2.5-flash",
        api_key=api_key,
        temperature=0,
    )
    Settings.embed_model = GoogleGenAIEmbedding(
        model_name=os.getenv("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001",
        api_key=api_key,
        request_delay=1.0,
    )
