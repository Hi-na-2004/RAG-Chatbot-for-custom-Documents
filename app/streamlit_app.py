from __future__ import annotations

from pathlib import Path

import streamlit as st
from groq import Groq

from app.config import get_settings
from app.rag.loader import load_documents
from app.rag.pipeline import split_documents
from app.rag.vector_store import (
    build_faiss_index,
    create_embeddings,
    load_index,
    save_index,
)

SYSTEM_PROMPT_GENERAL = "You are a helpful assistant. Answer clearly and concisely."
SYSTEM_PROMPT_DOCS = (
    "You are a document-grounded assistant. Use the provided context to answer. "
    "If context is insufficient, say that clearly."
)

st.set_page_config(page_title="RAG Chatbot (Groq)", page_icon="🤖", layout="wide")


def ensure_data_dirs() -> tuple[Path, Path]:
    settings = get_settings()
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    return settings.docs_dir, settings.index_dir


def get_client() -> Groq:
    settings = get_settings()
    if not settings.groq_api_key:
        raise ValueError("Missing GROQ_API_KEY in .env")
    return Groq(api_key=settings.groq_api_key)


def llm_answer(question: str, mode: str, context: str = "") -> str:
    settings = get_settings()
    client = get_client()

    prompt = question
    if mode == "docs":
        prompt = f"Question:\n{question}\n\nContext:\n{context}\n\nAnswer based on context."

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT_DOCS if mode == "docs" else SYSTEM_PROMPT_GENERAL,
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


def get_retriever():
    settings = get_settings()
    embeddings = create_embeddings(settings.embeddings_model)
    db = load_index(settings.index_dir, embeddings)
    return db.as_retriever(search_kwargs={"k": settings.top_k})


def rebuild_index() -> None:
    settings = get_settings()
    docs = load_documents(settings.docs_dir)
    if not docs:
        raise ValueError("No supported documents found in data/docs.")

    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)
    embeddings = create_embeddings(settings.embeddings_model)
    db = build_faiss_index(chunks, embeddings)
    save_index(db, settings.index_dir)


def save_uploaded_files(files) -> int:
    docs_dir, _ = ensure_data_dirs()
    count = 0
    for f in files:
        path = docs_dir / f.name
        with path.open("wb") as out:
            out.write(f.getbuffer())
        count += 1
    return count


def sidebar():
    st.sidebar.header("Controls")
    mode = st.sidebar.radio("Mode", options=["docs", "general"], horizontal=True)

    uploaded = st.sidebar.file_uploader(
        "Upload documents",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if st.sidebar.button("Save Files", use_container_width=True):
        if not uploaded:
            st.sidebar.warning("No files selected.")
        else:
            count = save_uploaded_files(uploaded)
            st.sidebar.success(f"Saved {count} file(s).")

    if st.sidebar.button("Build Index", use_container_width=True):
        try:
            rebuild_index()
            st.sidebar.success("Index built successfully.")
        except Exception as exc:
            st.sidebar.error(f"Index build failed: {exc}")

    return mode


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption(f"Sources: {', '.join(msg['sources'])}")


def handle_chat(mode: str) -> None:
    question = st.chat_input("Ask anything...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            if mode == "general":
                answer = llm_answer(question, mode="general")
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                return

            retriever = get_retriever()
            retrieved_docs = retriever.invoke(question)
            context = "\n\n".join(d.page_content for d in retrieved_docs)
            sources = list({d.metadata.get("source_file", "unknown") for d in retrieved_docs})
            answer = llm_answer(question, mode="docs", context=context)
            st.markdown(answer)
            st.caption(f"Sources: {', '.join(sources) if sources else 'None'}")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            st.error(f"Request failed: {exc}")


def main() -> None:
    ensure_data_dirs()
    init_state()
    st.title("RAG Chatbot with Groq + Streamlit")
    st.write("Use sidebar to upload files, build index, and switch chat mode.")

    mode = sidebar()
    render_history()
    handle_chat(mode)


if __name__ == "__main__":
    main()
