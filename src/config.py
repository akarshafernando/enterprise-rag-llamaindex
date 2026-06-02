import os
from pathlib import Path
from dotenv import load_dotenv


from llama_index.core import Settings # global config object  - default llm settings

from llama_index.llms.google_genai import GoogleGenAI # google llm wrapper for llama index

from llama_index.embeddings.google_genai import GoogleGenAIEmbedding # same for google embeddings


ROOT_DIR = Path(__file__).resolve().parents[1] # get root path
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
STORAGE_DIR = ROOT_DIR / "storage"
CHROMA_PATH = STORAGE_DIR / "chroma"

load_dotenv(ROOT_DIR / ".env")


def setup_llamaindex() -> None:
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise RuntimeError("missing api key")
    
    print(os.getenv("GEMINI_LLM_MODEL"))

    Settings.llm = GoogleGenAI(
        model=os.getenv("GEMINI_LLM_MODEL" , "gemini-2.5-flash"),
        api_key=api_key,
        temperature=0,

    )

    Settings.embed_model = GoogleGenAIEmbedding(
        model_name=os.getenv("GEMINI_EMBEDDING_MODEL" , "gemini-embedding-001"),
        api_key=api_key,
        request_delay=1.0
    )