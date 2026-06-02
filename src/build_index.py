import chromadb


from llama_index.core import StorageContext, VectorStoreIndex # sc set llama index with chromadb , vsi make embeddings for nodes
 
from llama_index.core.node_parser import SentenceSplitter # separte doc to chunks

from llama_index.vector_stores.chroma import ChromaVectorStore# llama index adapter for chromadb

from llama_index.retrievers.bm25 import BM25Retriever


from src.config import CHROMA_PATH
from src.load_data import load_documents




def clean_metadata_for_chroma(nodes): # covert unsupported datatypes for cromadb in nodes to supported values
    allowed_types = (str, int, float, type(None))
    for node in nodes:
        clean_metadata = {}
        for key, value in node.metadata.items():
            if isinstance(value, allowed_types):
                clean_metadata[key] = value
            else:
                clean_metadata[key] = str(value)
        node.metadata = clean_metadata
    return nodes


def build_indexes():

    documents = load_documents()

    splitter = SentenceSplitter(
        chunk_size=256, # take 512 tokens for each node 
        chunk_overlap=40 # take 80 token from previous chunk and overlap in next one cause to prevent context,meaning losses
    )

    nodes=splitter.get_nodes_from_documents(documents) # get nodes

    nodes= clean_metadata_for_chroma(nodes) # covert metadata

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH)) # create instance of cromadb locally

    chroma_collection = chroma_client.get_or_create_collection("enterprise_kb")

    vector_store = ChromaVectorStore(#the actual vector database connection
        chroma_collection=chroma_collection # alowes lama index to use chroma db as its vector store for storing and retrieving
    )

    storage_context = StorageContext.from_defaults( # the configuration object that tells LlamaIndex to use that vector database
        vector_store=vector_store
    )

    vector_index = VectorStoreIndex(
        nodes,
        storage_context=storage_context #Create a searchable vector index from these document chunks (nodes) and store/retrieve their embeddings using the vector database defined in storage_context (ChromaDB).
    )# take nodes and create embeddings for them and store in db

    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k = 20,
    )

    return vector_index,bm25_retriever,nodes




def load_vector_index():

    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    chroma_collection = chroma_client.get_collection(
        "enterprise_kb"
    )

    vector_store = ChromaVectorStore(
        chroma_collection=chroma_collection
    )

    vector_index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store
    )

    return vector_index

def load_bm25_retriever():

    documents = load_documents()

    splitter = SentenceSplitter(
        chunk_size=256,
        chunk_overlap=40,
    )

    nodes = splitter.get_nodes_from_documents(documents)

    nodes = clean_metadata_for_chroma(nodes)

    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=20,
    )

    return bm25_retriever