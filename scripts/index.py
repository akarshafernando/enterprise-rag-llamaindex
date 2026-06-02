from src.config import setup_llamaindex # env settings for llama index - settings
from src.build_index import build_indexes # do chunks and save in db



def main():
    setup_llamaindex()
    vector_index,bm25_retriver,nodes = build_indexes()


    print(f" indexed { len(nodes)} nodes into ChromaDB")
    print("BM25 retriver created")


if __name__ == "__main__": # function only run if this file ran directly not on imports
        main()