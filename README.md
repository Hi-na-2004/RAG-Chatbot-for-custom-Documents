# RAG Chatbot for Custom Documents (Python + Groq)

<img width="1876" height="851" alt="Screenshot 2026-04-26 221400" src="https://github.com/user-attachments/assets/2f634b3f-8a83-4db9-83d9-83fef5ef4043" />
<img width="1907" height="886" alt="Screenshot 2026-04-26 221632" src="https://github.com/user-attachments/assets/379342dc-6da4-49e9-a95e-16df15c57848" />


> ⚡ A Retrieval-Augmented Generation (RAG) system focused on **retrieval quality, traceability, and ML experimentation**, not just chatbot responses.

---

## 📌 Overview

This project implements an end-to-end **Retrieval-Augmented Generation (RAG) system** in Python that allows users to query custom documents using natural language.

Unlike basic chatbot systems, this project emphasizes:

- Retrieval quality over response generation
- Chunk-level traceability
- Experiment-friendly ML pipeline design
- Configurable embeddings and chunking strategies

---

## 🧠 Key Features

- 📄 Multi-format document ingestion (`.txt`, `.md`, `.pdf`, `.docx`)
- ✂️ Configurable text chunking with overlap
- 🔎 FAISS-based semantic vector search
- 🎯 MMR (Maximum Marginal Relevance) for diverse retrieval
- 🧾 Chunk-level metadata tracking (source file + chunk ID)
- 🤖 Groq LLM integration for fast inference
- 📚 Source-grounded response generation

---

## ⚙️ System Architecture

Documents
↓
Document Loader
↓
Text Chunking (configurable size + overlap)
↓
Embedding Model (HuggingFace)
↓
FAISS Vector Database
↓
Retriever (MMR optimized)
↓
LLM (Groq)
↓
Final Answer + Sources


---

## 🧪 ML Engineering Focus

This project is designed with an ML system mindset:

- Retrieval-first design (not just generation)
- Experiment-ready architecture
- Chunk-level observability
- Configurable embedding models
- Debuggable retrieval pipeline

---

## 🚀 Retrieval Strategy

- Dense vector search using FAISS
- Maximum Marginal Relevance (MMR) for diversity
- Configurable `k` and `fetch_k`
- Optional retrieval debugging mode

---

## 📊 What Makes This Project Different

Compared to a basic RAG chatbot:

- Reduces redundant chunks using MMR
- Adds chunk-level metadata tracking
- Supports retrieval inspection and debugging
- Designed for experimentation (chunk size, embeddings)
- Modular architecture for research extension

---

## 🧰 Tech Stack

- **LLM API:** Groq (`llama-3.1-8b-instant`)
- **Embeddings:** sentence-transformers (configurable)
- **Vector DB:** FAISS
- **Framework:** LangChain components for loading/splitting/vector ops
- **Language:** Python 3.10+

---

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
