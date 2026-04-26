from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from groq import Groq
from rich import print

from app.config import get_settings
from app.rag.loader import load_documents
from app.rag.pipeline import split_documents
from app.rag.vector_store import (
    build_faiss_index,
    create_embeddings,
    load_index,
    save_index,
)

SYSTEM_PROMPT_GENERAL = (
    "You are a helpful assistant. Answer clearly and concisely."
)

SYSTEM_PROMPT_DOCS = (
    "You are a document-grounded assistant. Use only the provided context when possible. "
    "If the context is insufficient, clearly say so."
)


def _require_groq_key() -> str:
    settings = get_settings()
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is missing. Please set it in .env.")
    return settings.groq_api_key


def _chat_completion(client: Groq, model: str, messages: list[dict[str, str]]) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


def ingest(source: str | None = None) -> None:
    settings = get_settings()
    source_dir = settings.docs_dir if source is None else Path(source)

    print(f"[cyan]Loading documents from:[/cyan] {source_dir}")
    docs = load_documents(source_dir)
    if not docs:
        raise ValueError(f"No supported docs found in {source_dir}")

    print(f"[cyan]Loaded {len(docs)} documents/pages. Splitting...[/cyan]")
    chunks = split_documents(
        docs=docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    print(f"[cyan]Created {len(chunks)} chunks. Building FAISS index...[/cyan]")

    embeddings = create_embeddings(settings.embeddings_model)
    db = build_faiss_index(chunks, embeddings)
    save_index(db, settings.index_dir)
    print(f"[green]Index saved at:[/green] {settings.index_dir}")


def _format_context(retrieved_docs: Iterable) -> tuple[str, list[str]]:
    parts: list[str] = []
    sources: list[str] = []
    for d in retrieved_docs:
        source = d.metadata.get("source_file", "unknown")
        if source not in sources:
            sources.append(source)
        parts.append(f"[source: {source}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts), sources


def chat(mode: str) -> None:
    settings = get_settings()
    client = Groq(api_key=_require_groq_key())
    embeddings = create_embeddings(settings.embeddings_model)
    retriever = None
    if mode == "docs":
        db = load_index(settings.index_dir, embeddings)
        retriever = db.as_retriever(search_kwargs={"k": settings.top_k})

    print(f"[green]Chat started in '{mode}' mode. Type 'exit' to quit.[/green]")

    while True:
        user_query = input("\nYou: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("[yellow]Goodbye![/yellow]")
            break
        if not user_query:
            continue

        if mode == "general":
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_GENERAL},
                {"role": "user", "content": user_query},
            ]
            answer = _chat_completion(client, settings.groq_model, messages)
            print(f"[bold]Assistant:[/bold] {answer}")
            continue

        assert retriever is not None
        retrieved_docs = retriever.invoke(user_query)
        context, sources = _format_context(retrieved_docs)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_DOCS},
            {
                "role": "user",
                "content": (
                    f"Question:\n{user_query}\n\n"
                    f"Context:\n{context}\n\n"
                    "Answer using this context."
                ),
            },
        ]
        answer = _chat_completion(client, settings.groq_model, messages)
        print(f"[bold]Assistant:[/bold] {answer}")
        print(f"[dim]Sources: {', '.join(sources) if sources else 'None'}[/dim]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG Chatbot CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Build vector index")
    ingest_parser.add_argument("--source", type=str, default=None, help="Source documents folder")

    chat_parser = subparsers.add_parser("chat", help="Start chatbot")
    chat_parser.add_argument(
        "--mode",
        choices=["general", "docs"],
        default="general",
        help="Chat mode",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "ingest":
        ingest(source=args.source)
    elif args.command == "chat":
        chat(mode=args.mode)


if __name__ == "__main__":
    main()
