from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    embeddings_model: str
    docs_dir: Path
    index_dir: Path
    chunk_size: int
    chunk_overlap: int
    top_k: int


def get_settings() -> Settings:
    project_root = Path(__file__).resolve().parent.parent
    docs_dir = project_root / "data" / "docs"
    index_dir = project_root / "data" / "index"

    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
    embeddings_model = os.getenv(
        "EMBEDDINGS_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    ).strip()

    return Settings(
        groq_api_key=groq_api_key,
        groq_model=groq_model,
        embeddings_model=embeddings_model,
        docs_dir=docs_dir,
        index_dir=index_dir,
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("TOP_K", "4")),
    )
