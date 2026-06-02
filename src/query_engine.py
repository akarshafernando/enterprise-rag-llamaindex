# 2. BM25 retriever -> keyword search
from llama_index.core.retrievers import QueryFusionRetriever # combine retrivals from multiple retrivers , we use semantic and keyword serch
from llama_index.core.query_engine import RetrieverQueryEngine # send to llm and take asnwers
from llama_index.core.postprocessor import LLMRerank # get top nodes from bm 25 and sementic and pass to llm and get top like ex: 7 nodes

from src.build_index import build_indexes

from src.build_index import load_vector_index, load_bm25_retriever

# ... (upstream setup code for initialization goes here)

# RAG Pipeline Execution Flow:
# 1. User asks a question
# 2. Vector retriever finds candidate chunks
# 3. BM25 retriever finds candidate chunks
# 4. QueryFusionRetriever combines those candidates
# 5. LLMRerank reviews the candidates and selects the best ones
# 6. Send selected chunks + question to Gemini
# 7. Gemini generates the final answer and source nodes

'''def build_query_engine():
    # Unpack indexes generated from upstream source processing
    #vector_index, bm25_retriever, _ = build_indexes()  # in efficent
    
    # We create a vector retriever from the vector index. This retriever will use t
    # 1. Take the vector index
    # 2. Convert it into a searchable retriever
    # 3. Configure it to return top 20 semantic matches
    vector_retriever = load_vector_index.as_retriever(
        similarity_top_k=20, 
    )
    
    # We create a QueryFusionRetriever that combines the results from both the vect
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[
            vector_retriever,  # This retriever will return nodes based on semantic
            #bm25_retriever,    # This retriever will return nodes based on exact keyword
        ],
        similarity_top_k=20,   # get to 20 after combine
        num_queries=1,         # This means that the QueryFusionRetrie
        mode="reciprocal_rerank", # The QueryFusionRetriever w
        use_async=False,       # This means that the retrieval proceess in happening one after another
    )


    reranker = LLMRerank( # send the nodes from fution to llm to re rank and get top 5
        top_n=5,
        choice_batch_size=5, # we do not send whole 20 as one batch to rerank we sent 5 by 5 # becasue context window may exead
    )

    query_engine = RetrieverQueryEngine.from_args( # connects all and retun q engine
        retriever = hybrid_retriever,
        node_postprocessors=[reranker],
    )

    return query_engine'''


def build_query_engine():

    vector_index = load_vector_index()

    bm25_retriever = load_bm25_retriever()

    vector_retriever = vector_index.as_retriever(
        similarity_top_k=20
    )

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[
            vector_retriever,
            bm25_retriever,
        ],
        similarity_top_k=20,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )

    reranker = LLMRerank(
        top_n=5,
        choice_batch_size=5,
    )

    query_engine = RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        node_postprocessors=[reranker],
    )

    return query_engine