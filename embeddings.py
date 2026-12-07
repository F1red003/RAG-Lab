from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

EMBED_MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = Path("chroma")


def get_vectorstore(collection: str, model: str = EMBED_MODEL) -> Chroma:
    """Open or create a persistent Chroma collection backed by OllamaEmbeddings."""
    return Chroma(
        collection_name=collection,
        persist_directory=str(CHROMA_DIR),
        embedding_function=OllamaEmbeddings(model=model),
    )


def index_passages(
    collection: str,
    rows: Iterable[tuple[str, int, str]],
    model: str = EMBED_MODEL,
    batch_size: int = 64,
) -> int:
    """Embed and store passages in Chroma with filename, page, and numeric passage ID."""
    docs: list[Document] = []
    ids: list[str] = []
    for idx, (filename, page_number, passage) in enumerate(rows, 1):
        docs.append(
            Document(
                page_content=passage,
                metadata={
                    "filename": filename,
                    "page": page_number,
                    "passage_id": idx,
                },
            )
        )
        ids.append(str(idx))

    if not docs:
        return 0

    store = get_vectorstore(collection=collection, model=model)
    for start in range(0, len(docs), batch_size):
        store.add_documents(
            documents=docs[start : start + batch_size],
            ids=ids[start : start + batch_size],
        )
    return len(docs)
