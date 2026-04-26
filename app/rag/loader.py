from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def iter_supported_files(source_dir: Path) -> Iterable[Path]:
    for path in source_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def load_documents(source_dir: Path) -> list[Document]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    docs: list[Document] = []

    for file_path in iter_supported_files(source_dir):
        suffix = file_path.suffix.lower()
        if suffix == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
        elif suffix == ".md":
            loader = TextLoader(str(file_path), encoding="utf-8")
        elif suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(file_path))
        else:
            continue

        loaded = loader.load()
        for doc in loaded:
            doc.metadata["source_file"] = file_path.name
            doc.metadata["source_path"] = str(file_path)
        docs.extend(loaded)

    return docs
