from llama_index.core.schema import Document, TextNode

import src.corpus as corpus


def test_clean_metadata_stringifies_unsupported_values():
    node = TextNode(
        text="hello",
        metadata={"page": 3, "score": 0.5, "tags": ["a", "b"], "none": None},
    )

    cleaned = corpus.clean_metadata([node])[0]

    assert cleaned.metadata == {
        "page": 3,
        "score": 0.5,
        "tags": "['a', 'b']",
        "none": None,
    }


def test_split_documents_uses_shared_chunk_settings():
    documents = [Document(text="word " * 1000, metadata={"file_name": "a.txt"})]

    nodes = corpus.split_documents(documents)

    assert len(nodes) > 1
    assert all(len(node.text) > 0 for node in nodes)
    assert all(node.metadata["file_name"] == "a.txt" for node in nodes)


def test_load_documents_requires_existing_directory(tmp_path):
    missing = tmp_path / "missing"

    try:
        corpus.load_documents(missing)
    except FileNotFoundError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_load_documents_rejects_empty_directory(tmp_path):
    try:
        corpus.load_documents(tmp_path)
    except ValueError as exc:
        assert "No supported documents" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_load_documents_reads_supported_files(tmp_path):
    (tmp_path / "note.txt").write_text("Refund window is 30 days.", encoding="utf-8")
    (tmp_path / "ignored.bin").write_text("not a document", encoding="utf-8")

    documents = corpus.load_documents(tmp_path)

    assert len(documents) == 1
    assert "30 days" in documents[0].text
