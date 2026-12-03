# Enterprise RAG (LlamaIndex + Chroma + Gemini)

Retrieval-augmented generation over your own documents, using:

- **LlamaIndex** for ingestion, chunking and query orchestration
- **Google Gemini** for embeddings and answer generation
- **ChromaDB** as the vector store
- **BM25** keyword retrieval fused with semantic retrieval
- **LLM reranking** of the fused candidates

## How it works

```
data/raw/ ──► load + split (one place) ──► nodes
                                            │
                       ┌────────────────────┴────────────────────┐
                       ▼                                         ▼
              Chroma vector index                          nodes cache (JSON)
              (semantic search)                            (BM25 keyword search)
                       └────────────────────┬────────────────────┘
                                            ▼
                                fusion retriever (top 20)
                                            ▼
                                LLM reranker (top 5)
                                            ▼
                                  Gemini answer + sources
```

Vector and BM25 retrieval use the **same nodes**, split by `src/corpus.py`, so
the two retrievers can never drift apart.

## Project structure

```
src/
  config.py     # paths, env vars, LlamaIndex Settings
  corpus.py     # load + split + clean metadata (single source of truth)
  index.py      # build/load Chroma index, build/load BM25 retriever
  engine.py     # hybrid retriever + reranker + query engine
  evaluate.py   # retrieval metrics (hit@k, recall@k, MRR)
  cli.py        # index | ask | eval
tests/          # pytest unit tests
data/
  raw/          # source documents (pdf, md, txt, csv, pptx, jsonl)
  eval/         # evaluation questions
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Create `.env` from the template and add your key:

```bash
cp .env.example .env
# then edit .env and set GOOGLE_API_KEY
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | — | Gemini API key (required) |
| `GEMINI_LLM_MODEL` | `gemini-2.5-flash` | Answer + rerank model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `CHROMA_PATH` | `storage/chroma` | Vector DB location |
| `CHROMA_COLLECTION` | `enterprise_kb` | Chroma collection name |
| `NODES_PATH` | `storage/nodes.json` | Cached nodes for BM25 |
| `CHUNK_SIZE` | `256` | Chunk size (tokens) |
| `CHUNK_OVERLAP` | `40` | Chunk overlap (tokens) |
| `RETRIEVE_TOP_K` | `20` | Candidates per retriever |
| `RERANK_TOP_N` | `5` | Nodes kept after reranking |

## Usage

Add documents to `data/raw/`, then build the index:

```bash
rag index            # or: python -m src.cli index
```

Re-indexing **replaces** the existing collection, so documents are not duplicated.

Ask a question:

```bash
rag ask "What is the refund window?"
rag ask "What is the refund window?" --no-rerank   # faster, no LLM rerank
```

## Evaluation

`data/eval/questions.jsonl` contains one JSON object per line. Label the files
that contain the answer:

```jsonl
{"question": "What is the refund window?", "relevant_files": ["refund-policy.md"]}
{"question": "Who approves travel expenses?", "relevant_files": ["travel.md", "finance.md"]}
```

Run:

```bash
rag eval                  # retrieval metrics after LLM reranking
rag eval --no-rerank      # evaluate fused retrieval only
rag eval --k 10
```

This reports **hit@k**, **recall@k** and **MRR** per question and overall. It is
a retrieval metric, not an answer-quality metric — it tells you whether the
right source chunks reach the model.

## Contributors

- Akarsha Fernando

## Contributing

1. Create a branch: `git checkout -b feature/my-change`
2. Commit your changes.
3. Push the branch and open a pull request against `main`.

Please make sure `pytest` passes before opening a pull request.

## Tests

```bash
pytest
```
