"""Loading, splitting and metadata preparation for the document corpus.

This module is the single source of truth for how documents become nodes.
Both the vector index and the BM25 index use these nodes, so the two
retrievers always see the same chunks.
"""

from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, RAW_DIR

SUPPORTED_EXTENSIONS = [".pdf", ".md", ".txt", ".csv", ".pptx", ".jsonl"]

# Chroma only accepts scalar metadata values; everything else is stringified.
_CHROMA_METADATA_TYPES = (str, int, float, type(None))


def load_documents(input_dir: Path | str | None = None) -> list[Document]:
    """Read supported files from ``input_dir`` (defaults to ``data/raw``)."""
    input_dir = Path(input_dir) if input_dir is not None else RAW_DIR
    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {input_dir}. "
            "Create it and add your source files (see README)."
        )

    try:
        documents = SimpleDirectoryReader(
            input_dir=str(input_dir),
            recursive=True,
            required_exts=SUPPORTED_EXTENSIONS,
        ).load_data()
    except ValueError as exc:
        # LlamaIndex raises its own "No files found" error; replace it with a
        # message that names the supported extensions.
        raise ValueError(
            f"No supported documents found in {input_dir}. "
            f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
        ) from exc

    if not documents:
        raise ValueError(
            f"No supported documents found in {input_dir}. "
            f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return documents


def split_documents(documents: list[Document]) -> list[BaseNode]:
    """Split documents into overlapping chunks."""
    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.get_nodes_from_documents(documents)


def clean_metadata(nodes: list[BaseNode]) -> list[BaseNode]:
    """Make node metadata compatible with ChromaDB."""
    for node in nodes:
        node.metadata = {
            key: value if isinstance(value, _CHROMA_METADATA_TYPES) else str(value)
            for key, value in node.metadata.items()
        }
    return nodes


def load_nodes() -> list[BaseNode]:
    """Load, split and clean the corpus in one step."""
    return clean_metadata(split_documents(load_documents()))
