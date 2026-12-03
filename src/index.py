"""Building and loading the Chroma vector index and the BM25 retriever."""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import CHROMA_COLLECTION, CHROMA_PATH, NODES_PATH, RETRIEVE_TOP_K
from src.corpus import load_nodes


def _chroma_client() -> chromadb.PersistentClient:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def _get_collection(
    client: chromadb.PersistentClient, *, create: bool
) -> chromadb.Collection:
    if create:
        return client.get_or_create_collection(CHROMA_COLLECTION)
    try:
        return client.get_collection(CHROMA_COLLECTION)
    except Exception as exc:
        raise RuntimeError(
            f"Chroma collection '{CHROMA_COLLECTION}' not found in {CHROMA_PATH}. "
            "Build the index first: python -m src.cli index"
        ) from exc


def _save_nodes(nodes: list[BaseNode], path: Path | None = None) -> None:
    path = path or NODES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [node.to_dict() for node in nodes]
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp_path.replace(path)


def _load_saved_nodes(path: Path | None = None) -> list[BaseNode]:
    path = path or NODES_PATH
    if not path.exists():
        raise RuntimeError(
            f"Cached nodes not found at {path}. "
            "Build the index first: python -m src.cli index"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [TextNode.from_dict(item) for item in payload]


def build_index() -> list[BaseNode]:
    """Build a fresh vector index and cache the nodes used by BM25.

    The existing collection is deleted first so re-indexing replaces documents
    instead of duplicating them.
    """
    nodes = load_nodes()
    client = _chroma_client()

    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass

    collection = _get_collection(client, create=True)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage_context)

    _save_nodes(nodes)
    return nodes


def load_vector_index() -> VectorStoreIndex:
    collection = _get_collection(_chroma_client(), create=False)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def load_bm25_retriever(top_k: int = RETRIEVE_TOP_K) -> BM25Retriever:
    from llama_index.retrievers.bm25 import BM25Retriever

    return BM25Retriever.from_defaults(
        nodes=_load_saved_nodes(),
        similarity_top_k=top_k,
    )
