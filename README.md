# RAG Chatbot for Custom Documents (Python + Groq)

A resume-ready end-to-end Retrieval-Augmented Generation (RAG) chatbot built with Python.  
It supports two interaction modes:

- **General Chat Mode**: regular conversational LLM responses.
- **Document QA Mode**: answers grounded in user-provided documents via semantic retrieval.
- **Streamlit Web UI**: interactive chat interface with upload + index controls.

## Features

- Document ingestion pipeline for `.txt`, `.md`, `.pdf`, and `.docx`
- Text chunking with overlap for better retrieval quality
- Local embeddings using a free sentence-transformer model
- FAISS vector database for fast semantic search
- Groq API integration for low-latency LLM responses
- Source-aware answers in doc mode (shows retrieved source files)

## Tech Stack

- **LLM API**: Groq (`llama-3.1-8b-instant` default)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB**: FAISS
- **Framework**: LangChain components for loading/splitting/vector ops
- **Language**: Python 3.10+

## Project Structure

```
RAG-Chatbot/
├─ app/
│  ├─ config.py
│  ├─ main.py
│  ├─ streamlit_app.py
│  └─ rag/
│     ├─ loader.py
│     ├─ pipeline.py
│     └─ vector_store.py
├─ data/
│  ├─ docs/
│  └─ index/
├─ .env.example
├─ requirements.txt
└─ README.md
```

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment:

```bash
Copy-Item .env.example .env
```

Then edit `.env` and add your Groq API key.

## Run the Project

1. Put your documents inside `data/docs/`.
2. Build vector index:

```bash
python -m app.main ingest --source data/docs
```

3. Start chatbot (CLI):

```bash
# Document-grounded mode
python -m app.main chat --mode docs

# General conversational mode
python -m app.main chat --mode general
```

4. Start Streamlit web UI:

```bash
streamlit run app/streamlit_app.py
```

In the sidebar:
- Upload files
- Click **Save Files**
- Click **Build Index**
- Chat in **Document QA** or **General Chat** mode

## Resume Bullets (You Can Use)

- Built an end-to-end Retrieval-Augmented Generation (RAG) chatbot in Python that enables users to query custom documents in natural language.
- Implemented a document ingestion + embedding pipeline (`txt/md/pdf/docx`) and stored vectors in FAISS for semantic retrieval.
- Integrated Groq-hosted LLM inference with retrieved context to generate accurate, source-grounded responses.
- Designed a dual-mode chat interface supporting both general conversational queries and document-specific Q&A.

## Notes

- The default Groq model is set to `llama-3.1-8b-instant` (fast and free-tier friendly).
- You can swap to other Groq-supported free-tier models by changing `GROQ_MODEL` in `.env`.
