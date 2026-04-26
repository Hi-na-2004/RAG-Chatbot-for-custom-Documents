from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


def create_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


def build_faiss_index(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    return FAISS.from_documents(chunks, embeddings)


def save_index(db: FAISS, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    db.save_local(str(index_dir))


def load_index(index_dir: Path, embeddings: HuggingFaceEmbeddings) -> FAISS:
    if not index_dir.exists():
        raise FileNotFoundError(f"Index directory not found: {index_dir}")

    # Needed because FAISS stores metadata as pickled objects.
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
