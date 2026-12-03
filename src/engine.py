"""Hybrid retrieval (vector + BM25) with optional LLM reranking."""

from llama_index.core.postprocessor import LLMRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever

from src.config import RERANK_TOP_N, RETRIEVE_TOP_K
from src.index import load_bm25_retriever, load_vector_index


def build_retriever(top_k: int = RETRIEVE_TOP_K) -> QueryFusionRetriever:
    """Combine semantic and keyword retrieval into one ranked candidate list."""
    vector_retriever = load_vector_index().as_retriever(similarity_top_k=top_k)
    bm25_retriever = load_bm25_retriever(top_k=top_k)

    return QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=top_k,
        num_queries=1,  # no query rewriting; just fuse the two retrievers
        mode="reciprocal_rerank",
        use_async=False,
    )


def build_reranker(top_n: int = RERANK_TOP_N) -> LLMRerank:
    return LLMRerank(top_n=top_n, choice_batch_size=5)


def build_query_engine(
    top_k: int = RETRIEVE_TOP_K,
    top_n: int = RERANK_TOP_N,
    *,
    rerank: bool = True,
) -> RetrieverQueryEngine:
    return RetrieverQueryEngine.from_args(
        retriever=build_retriever(top_k=top_k),
        node_postprocessors=[build_reranker(top_n)] if rerank else [],
    )
