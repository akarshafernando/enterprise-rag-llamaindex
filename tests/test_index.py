from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.schema import TextNode

import src.corpus as corpus
import src.index as index


def test_node_cache_roundtrip(tmp_path):
    path = tmp_path / "nodes.json"
    nodes = [
        TextNode(text="alpha", metadata={"file_name": "a.md"}),
        TextNode(text="beta", metadata={"file_name": "b.md"}),
    ]

    index._save_nodes(nodes, path)
    restored = index._load_saved_nodes(path)

    assert [node.text for node in restored] == ["alpha", "beta"]
    assert [node.metadata["file_name"] for node in restored] == ["a.md", "b.md"]


def test_load_saved_nodes_reports_missing_cache(tmp_path):
    missing = tmp_path / "nodes.json"

    try:
        index._load_saved_nodes(missing)
    except RuntimeError as exc:
        assert "Build the index first" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_build_index_roundtrip(tmp_path, monkeypatch):
    """Build a real Chroma index with a mock embedding model (no API calls)."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "policy.md").write_text(
        "The refund window is 30 days from purchase.", encoding="utf-8"
    )

    monkeypatch.setattr(corpus, "RAW_DIR", raw)
    monkeypatch.setattr(index, "CHROMA_PATH", tmp_path / "chroma")
    monkeypatch.setattr(index, "NODES_PATH", tmp_path / "nodes.json")
    # Set the private attributes directly: the public getters resolve the
    # "default" model (OpenAI) when unset, which would make a network call.
    monkeypatch.setattr(Settings, "_embed_model", MockEmbedding(embed_dim=8))
    monkeypatch.setattr(Settings, "_llm", MockLLM())

    nodes = index.build_index()

    assert len(nodes) == 1
    assert (tmp_path / "nodes.json").exists()
    assert len(index._load_saved_nodes()) == 1

    retriever = index.load_vector_index().as_retriever(similarity_top_k=1)
    results = retriever.retrieve("refund")
    assert results[0].node.metadata["file_name"] == "policy.md"
