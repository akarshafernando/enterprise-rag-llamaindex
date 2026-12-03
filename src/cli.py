"""Command line interface: index | ask | eval."""

import argparse
from pathlib import Path

from src.config import (
    EVAL_FILE,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
    setup_llamaindex,
)


def _source_label(node: object) -> str:
    inner = getattr(node, "node", node)
    metadata = getattr(inner, "metadata", None) or {}
    return metadata.get("file_name") or metadata.get("file_path") or "unknown"


def _source_text(node: object, limit: int = 500) -> str:
    text = getattr(getattr(node, "node", node), "text", "")
    return text[:limit]


def cmd_index(_: argparse.Namespace) -> None:
    from src.index import build_index

    setup_llamaindex()
    nodes = build_index()
    print(f"Indexed {len(nodes)} nodes into ChromaDB and cached them for BM25.")


def cmd_ask(args: argparse.Namespace) -> None:
    from src.engine import build_query_engine

    setup_llamaindex()
    query_engine = build_query_engine(
        top_k=args.top_k,
        top_n=args.top_n,
        rerank=not args.no_rerank,
    )
    response = query_engine.query(args.question)

    print("\nANSWER\n" + str(response))

    print("\nSOURCES")
    for source_node in response.source_nodes:
        print("-" * 60)
        print(f"Score: {source_node.score}")
        print(f"Source: {_source_label(source_node)}")
        print(_source_text(source_node))


def cmd_eval(args: argparse.Namespace) -> None:
    from src.engine import build_reranker, build_retriever
    from src.evaluate import evaluate, format_report, load_examples

    setup_llamaindex()
    examples = load_examples(args.eval_file)
    retriever = build_retriever(top_k=args.retrieve_k)

    if args.no_rerank:
        retrieve = retriever.retrieve
    else:
        reranker = build_reranker(top_n=args.k)

        def retrieve(question: str):
            nodes = retriever.retrieve(question)
            return reranker.postprocess_nodes(nodes, query_str=question)

    report = evaluate(examples, retrieve, k=args.k)
    print(format_report(report))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Enterprise RAG over LlamaIndex, ChromaDB and Gemini.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("index", help="Build the vector index and BM25 cache")

    ask = subparsers.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=RETRIEVE_TOP_K)
    ask.add_argument("--top-n", type=int, default=RERANK_TOP_N)
    ask.add_argument("--no-rerank", action="store_true", help="Skip LLM reranking")

    evaluate_parser = subparsers.add_parser("eval", help="Evaluate retrieval quality")
    evaluate_parser.add_argument("--k", type=int, default=5, help="Cutoff for metrics")
    evaluate_parser.add_argument(
        "--retrieve-k", type=int, default=RETRIEVE_TOP_K, help="Candidates before rerank"
    )
    evaluate_parser.add_argument(
        "--eval-file", type=Path, default=EVAL_FILE, help="JSONL questions file"
    )
    evaluate_parser.add_argument(
        "--no-rerank", action="store_true", help="Evaluate without LLM reranking"
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handlers = {"index": cmd_index, "ask": cmd_ask, "eval": cmd_eval}
    handlers[args.command](args)


if __name__ == "__main__":
    main()
