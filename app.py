from __future__ import annotations

import math
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from embeddings import EMBED_MODEL, get_vectorstore, index_passages
from ingest import extract_pdf

CHAT_MODEL = "qwen3.5:2b"
DB_PATH = Path("rag_lab.db")
POOL_LIMIT = 20

app = FastAPI(title="RAG Lab — Ollama & LangChain")


# ---------------------------------------------------------------------------
# SQLite helpers (active collection state + FTS5 keyword index)
# ---------------------------------------------------------------------------


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS collections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection_name TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                embed_model TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                passage_count INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                collection_name UNINDEXED,
                passage_id UNINDEXED,
                filename UNINDEXED,
                page UNINDEXED,
                text,
                tokenize = 'porter unicode61'
            )
            """
        )


init_db()


def get_active_collection() -> sqlite3.Row | None:
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM collections WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()


def set_active_collection(
    collection_name: str,
    filename: str,
    embed_model: str,
    page_count: int,
    passage_count: int,
    rows: list[tuple[str, int, str]],
) -> None:
    with get_db() as conn:
        conn.execute("UPDATE collections SET is_active = 0")
        conn.execute(
            """
            INSERT INTO collections
                (collection_name, filename, embed_model, page_count, passage_count, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            """,
            (collection_name, filename, embed_model, page_count, passage_count, time.time()),
        )
        conn.executemany(
            """
            INSERT INTO passages_fts (collection_name, passage_id, filename, page, text)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (collection_name, idx, fname, page_num, passage)
                for idx, (fname, page_num, passage) in enumerate(rows, 1)
            ],
        )


def fts_search(collection_name: str, query: str, limit: int = POOL_LIMIT) -> list[dict]:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return []
    fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT passage_id, filename, page, text, bm25(passages_fts) AS rank_score
            FROM passages_fts
            WHERE passages_fts MATCH ? AND collection_name = ?
            ORDER BY rank_score
            LIMIT ?
            """,
            (fts_query, collection_name, limit),
        ).fetchall()
    return [
        {
            "id": int(r["passage_id"]),
            "filename": r["filename"],
            "page": int(r["page"]),
            "text": r["text"],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# MMR diversity reranking (Listing 3)
# ---------------------------------------------------------------------------


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def diversify(
    pool: list[int],
    scores: dict[int, float],
    vectors: dict[int, list[float]],
    k: int,
    weight: float,
) -> list[int]:
    """Greedy Maximal Marginal Relevance (MMR) selection over the hybrid pool."""
    if not pool or k <= 0:
        return []

    selected: list[int] = []
    remaining = list(pool)
    penalty: dict[int, float] = {i: 0.0 for i in remaining}
    top_score = scores[pool[0]] or 1.0

    while remaining and len(selected) < k:
        def objective(i: int) -> float:
            return weight * scores[i] / top_score - (1.0 - weight) * penalty[i]

        best = max(remaining, key=objective)
        selected.append(best)
        remaining.remove(best)
        if len(selected) < k:
            for i in remaining:
                cosine = sum(
                    a * b for a, b in zip(vectors[i], vectors[best], strict=True)
                )
                penalty[i] = max(penalty[i], cosine)

    return selected


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: Literal["dense", "hybrid"] = "dense"
    mmr: bool = False
    weight: float = Field(default=0.7, ge=0.0, le=1.0)
    k: int = Field(default=4, ge=1, le=20)


class PassageOut(BaseModel):
    id: int
    filename: str
    page: int
    excerpt: str
    base_rank: int
    score: float


class RetrieveResponse(BaseModel):
    collection: str
    filename: str
    mode: str
    mmr: bool
    weight: float
    k: int
    candidate_ids: list[int]
    passages: list[PassageOut]


class AskResponse(RetrieveResponse):
    answer: str


# ---------------------------------------------------------------------------
# Retrieval helper
# ---------------------------------------------------------------------------


def _retrieve_passages(req: QueryRequest) -> RetrieveResponse:
    active = get_active_collection()
    if active is None:
        raise HTTPException(
            status_code=503,
            detail="No active index found. Upload and index a PDF via POST /index first.",
        )
    if active["embed_model"] != EMBED_MODEL:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Embedding model mismatch (indexed with {active['embed_model']}, "
                f"configured {EMBED_MODEL}). Rebuild the index."
            ),
        )

    collection_name = active["collection_name"]
    store = get_vectorstore(collection=collection_name, model=EMBED_MODEL)

    try:
        dense_limit = POOL_LIMIT if req.mode == "hybrid" else req.k
        dense_docs = store.similarity_search_with_score(req.question, k=dense_limit)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Embedding/Ollama error: {exc}") from exc

    if req.mode == "dense":
        passages: list[PassageOut] = []
        candidate_ids: list[int] = []
        for rank, (doc, dist) in enumerate(dense_docs, 1):
            pid = int(doc.metadata.get("passage_id", rank))
            candidate_ids.append(pid)
            passages.append(
                PassageOut(
                    id=pid,
                    filename=str(doc.metadata.get("filename", active["filename"])),
                    page=int(doc.metadata.get("page", 1)),
                    excerpt=doc.page_content,
                    base_rank=rank,
                    score=round(float(1.0 / (1.0 + max(dist, 0.0))), 6),
                )
            )
        return RetrieveResponse(
            collection=collection_name,
            filename=active["filename"],
            mode=req.mode,
            mmr=False,
            weight=req.weight,
            k=req.k,
            candidate_ids=candidate_ids,
            passages=passages,
        )

    # Hybrid mode: Reciprocal Rank Fusion (RRF) of dense + keyword (FTS5)
    keyword_docs = fts_search(collection_name, req.question, limit=POOL_LIMIT)
    candidates_by_id: dict[int, dict] = {}
    rrf_scores: dict[int, float] = {}

    for rank, (doc, _dist) in enumerate(dense_docs, 1):
        pid = int(doc.metadata.get("passage_id", rank))
        candidates_by_id[pid] = {
            "id": pid,
            "filename": str(doc.metadata.get("filename", active["filename"])),
            "page": int(doc.metadata.get("page", 1)),
            "text": doc.page_content,
        }
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (60 + rank)

    for rank, item in enumerate(keyword_docs, 1):
        pid = item["id"]
        if pid not in candidates_by_id:
            candidates_by_id[pid] = item
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (60 + rank)

    pool = sorted(rrf_scores.keys(), key=lambda pid: (-rrf_scores[pid], pid))[:POOL_LIMIT]
    base_rank_map = {pid: idx for idx, pid in enumerate(pool, 1)}

    if req.mmr and pool:
        raw_vecs = store._collection.get(
            ids=[str(pid) for pid in pool], include=["embeddings"]
        )
        vec_map: dict[int, list[float]] = {}
        for raw_id, emb in zip(raw_vecs["ids"], raw_vecs["embeddings"]):
            vec_map[int(raw_id)] = _normalize([float(x) for x in emb])
        # Fallback if any embedding was missing
        for pid in pool:
            vec_map.setdefault(pid, [])
        selected_ids = diversify(pool, rrf_scores, vec_map, req.k, req.weight)
    else:
        selected_ids = pool[: req.k]

    passages = [
        PassageOut(
            id=pid,
            filename=candidates_by_id[pid]["filename"],
            page=candidates_by_id[pid]["page"],
            excerpt=candidates_by_id[pid]["text"],
            base_rank=base_rank_map[pid],
            score=round(rrf_scores[pid], 6),
        )
        for pid in selected_ids
    ]

    return RetrieveResponse(
        collection=collection_name,
        filename=active["filename"],
        mode=req.mode,
        mmr=req.mmr,
        weight=req.weight,
        k=req.k,
        candidate_ids=pool,
        passages=passages,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/status")
def status():
    active = get_active_collection()
    if active is None:
        return {"indexed": False, "embed_model": EMBED_MODEL, "chat_model": CHAT_MODEL}
    return {
        "indexed": True,
        "collection": active["collection_name"],
        "filename": active["filename"],
        "pages": active["page_count"],
        "passages": active["passage_count"],
        "embed_model": active["embed_model"],
        "chat_model": CHAT_MODEL,
    }


@app.post("/index")
async def index_pdf(file: UploadFile = File(...)):
    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    raw = await file.read()
    try:
        rows, num_pages = extract_pdf(raw, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not rows:
        raise HTTPException(
            status_code=400,
            detail="No selectable text found in PDF. Scanned PDFs require OCR.",
        )

    collection_name = f"col_{uuid.uuid4().hex[:12]}"
    try:
        passage_count = index_passages(collection_name, rows, model=EMBED_MODEL)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Indexing/Ollama error: {exc}") from exc

    set_active_collection(
        collection_name=collection_name,
        filename=filename,
        embed_model=EMBED_MODEL,
        page_count=num_pages,
        passage_count=passage_count,
        rows=rows,
    )

    return {
        "collection": collection_name,
        "filename": filename,
        "pages": num_pages,
        "passages": passage_count,
        "embed_model": EMBED_MODEL,
    }


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: QueryRequest):
    return _retrieve_passages(req)


@app.post("/ask", response_model=AskResponse)
def ask(req: QueryRequest):
    retrieved = _retrieve_passages(req)
    context_blocks = [
        f"[{p.id}] ({p.filename}, p. {p.page}): {p.excerpt}"
        for p in retrieved.passages
    ]
    context_text = "\n\n".join(context_blocks)

    prompt = (
        "You are a careful research assistant. Answer the question using ONLY the "
        "provided excerpts. Cite supporting passages using bracketed citation IDs "
        "like [12]. If the excerpts do not contain enough information to answer "
        "the question, explicitly state that you cannot answer from the provided "
        "document and do not guess.\n\n"
        f"Excerpts:\n{context_text}\n\n"
        f"Question: {req.question}\n\n"
        "Answer:"
    )

    try:
        llm = ChatOllama(model=CHAT_MODEL, temperature=0)
        response = llm.invoke(prompt)
        answer_text = str(response.content).strip()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Chat model/Ollama error: {exc}") from exc

    return AskResponse(**retrieved.model_dump(), answer=answer_text)
