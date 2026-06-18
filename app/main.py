"""FastAPI app: upload (OCR->chunk->embed->store) and hybrid RAG search."""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client.http import models as qm

from .chunking import chunk_pages, detect_language
from .config import settings
from .embeddings import embed_passages
from .ocr import run_ocr
from .rag import answer
from .schemas import (DocumentInfo, SearchRequest, SearchResponse, UploadResponse)
from .vectorstore import (date_to_epoch_day, ensure_collection, list_documents,
                          upsert_chunks)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("main")

app = FastAPI(title="Local OCR & Dynamic RAG", version="1.0.0")

STATIC_DIR = Path(__file__).parent / "static"


@app.on_event("startup")
def _startup() -> None:
    # collection is created lazily on first upload (needs embedding dim);
    # warm the model so first request isn't slow.
    logger.info("startup: engine=%s embed=%s ollama=%s",
                settings.ocr_engine, settings.embedding_model, settings.ollama_model)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(
    file: UploadFile = File(...),
    doc_type: Optional[str] = Form(None),
    doc_date: Optional[str] = Form(None),
) -> UploadResponse:
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")

    # 1. local OCR
    ocr = run_ocr(data, file.filename or "upload")
    full_text = ocr.full_text
    if not full_text.strip():
        raise HTTPException(422, "OCR produced no text; check scan quality / langs")

    # 2. language detect (whole doc)
    language = detect_language(full_text)
    ocr.logs.append(f"[lang] detected language={language}")

    # 3. chunk
    chunks = chunk_pages([(p.page, p.text) for p in ocr.pages])
    ocr.logs.append(f"[chunk] {len(chunks)} chunks "
                    f"(size={settings.chunk_size}, overlap={settings.chunk_overlap})")

    # 4. embed
    vectors = embed_passages([c.text for c in chunks])
    ocr.logs.append(f"[embed] {len(vectors)} vectors dim={len(vectors[0]) if vectors else 0}")

    # 5. store
    ensure_collection()
    doc_id = str(uuid.uuid4())
    epoch = date_to_epoch_day(doc_date)
    points = []
    for ch, vec in zip(chunks, vectors):
        points.append(qm.PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "doc_id": doc_id,
                "filename": file.filename,
                "doc_type": doc_type,
                "doc_date": epoch,
                "language": language,
                "page": ch.page,
                "chunk_idx": ch.chunk_idx,
                "text": ch.text,
            },
        ))
    upsert_chunks(points)
    ocr.logs.append(f"[store] upserted {len(points)} points -> "
                    f"qdrant collection '{settings.qdrant_collection}' doc_id={doc_id}")
    for line in ocr.logs:
        logger.info(line)

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename or "upload",
        language=language,
        pages=len(ocr.pages),
        chunks=len(chunks),
        doc_type=doc_type,
        doc_date=doc_date,
        text_preview=full_text[:600],
        logs=ocr.logs,
    )


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest) -> SearchResponse:
    top_k = req.top_k or settings.top_k
    return answer(req.query, req.filters, top_k)


@app.get("/documents", response_model=list[DocumentInfo])
def documents() -> list[DocumentInfo]:
    try:
        return [DocumentInfo(**d) for d in list_documents()]
    except Exception as e:
        logger.warning("list documents failed (collection may be empty): %s", e)
        return []


# static UI (mounted last so API routes win)
if STATIC_DIR.exists():
    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
