

📚 Enterprise RAG System (LlamaIndex + Chroma + Gemini)

An Enterprise Retrieval-Augmented Generation (RAG) system built using LlamaIndex, Google Gemini models, and ChromaDB.
This system allows you to load documents, create embeddings, store them in a vector database, and query them intelligently using natural language.

🚀 Features
📄 Document ingestion and chunking
🔎 Semantic search using embeddings
🧠 LLM-powered Q&A (Google Gemini)
🗂 Vector storage with ChromaDB
⚡ Fast retrieval using hybrid indexing
🧪 Evaluation scripts for testing answers
🏗 Project Structure

ENTERPRISE-RAG-LLAMAINDEX/
│
├── data/
│   ├── raw/                  # Your source documents (PDFs, reports)
│   └── eval/                 # Evaluation datasets
│
├── scripts/                 # Utility scripts (ask, evaluate, etc.)
│
├── src/
│   ├── build_index.py       # Build vector index
│   ├── load_data.py         # Load documents
│   ├── query_engine.py      # RAG query pipeline
│   ├── config.py            # Environment config loader
│
├── storage/
│   └── chroma/              # Chroma vector DB (IGNORED in git)
│
├── .env                     # Environment variables (NOT pushed)
├── requirements.txt
├── README.md
└── test.py


⚙️ Setup Instructions

1. Clone the repository
git clone https://github.com/your-username/enterprise-rag.git
cd enterprise-rag

2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows

3. Install dependencies
pip install -r requirements.txt

4. Configure environment variables

Create a .env file in the root directory:

GOOGLE_API_KEY=your_google_api_key_here

GEMINI_LLM_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

CHROMA_PATH=storage/chroma
CHROMA_COLLECTION=enterprise_kb

🔐 Environment Variables Explained
Variable	Description
GOOGLE_API_KEY	Your Google Gemini API key
GEMINI_LLM_MODEL	LLM used for answering questions
GEMINI_EMBEDDING_MODEL	Model used for embeddings
CHROMA_PATH	Local path to vector database
CHROMA_COLLECTION	Name of the vector collection

📦 Build the Knowledge Base

Run the index builder to process documents:

PYTHONPATH=. python scripts/index.py


This will:

Load documents from data/raw/
Split into chunks
Generate embeddings
Store in ChromaDB
💬 Ask Questions

Use the query engine:

PYTHONPATH=. python scripts/ask.py "what's the accuracy for baseline and mitigation 1"

Example:

Ask: What is the attendance policy?
🧪 Evaluate System

Run evaluation tests:

PYTHONPATH=. python scripts/evaluate.py


#HuggingFaceEmbedding(model_name="BAAI/bge-small-en") # for future use