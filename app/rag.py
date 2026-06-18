"""Retrieval-augmented generation using a LOCAL Ollama model."""
from __future__ import annotations

import logging

import httpx

from .config import settings
from .embeddings import embed_query
from .schemas import SearchFilters, SearchResponse, SourceChunk
from .vectorstore import build_filter, epoch_day_to_date, search

logger = logging.getLogger("rag")

_SYSTEM = (
    "You are a precise assistant for a bilingual (Bangla/English) document corpus. "
    "Answer ONLY from the provided context. If the answer is not in the context, say "
    "you cannot find it. Reply in the same language as the user's question. "
    "Cite sources as [filename p.PAGE]."
)


def _build_prompt(query: str, chunks: list[SourceChunk]) -> str:
    ctx = "\n\n".join(
        f"[{c.filename} p.{c.page}] ({c.language})\n{c.text}" for c in chunks
    )
    return (
        f"Context:\n{ctx}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context above and cite sources:"
    )


def _ollama_generate(prompt: str) -> str:
    url = f"{settings.ollama_url}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "options": {"temperature": 0.1},
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        with httpx.Client(timeout=180) as cli:
            r = cli.post(url, json=payload)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
    except Exception as e:  # graceful: still return retrieved sources
        logger.warning("ollama generation failed: %s", e)
        return (
            f"[LLM unavailable: {e}] Retrieved context is shown in sources below. "
            "Start Ollama and pull the model to enable generated answers."
        )


def answer(query: str, filters: SearchFilters, top_k: int) -> SearchResponse:
    flt = build_filter(
        doc_type=filters.doc_type,
        language=filters.language,
        date_from=filters.date_from,
        date_to=filters.date_to,
    )
    qvec = embed_query(query)
    points = search(qvec, flt, top_k)

    sources: list[SourceChunk] = []
    for pt in points:
        p = pt.payload or {}
        sources.append(SourceChunk(
            doc_id=p.get("doc_id", ""),
            filename=p.get("filename", ""),
            page=int(p.get("page", 0)),
            chunk_idx=int(p.get("chunk_idx", 0)),
            language=p.get("language", "unknown"),
            doc_type=p.get("doc_type"),
            doc_date=epoch_day_to_date(p.get("doc_date")),
            score=float(pt.score),
            text=p.get("text", ""),
        ))

    if not sources:
        return SearchResponse(
            query=query,
            answer="No matching documents for this query and filter combination.",
            sources=[], used_filters=filters,
        )

    generated = _ollama_generate(_build_prompt(query, sources))
    return SearchResponse(query=query, answer=generated, sources=sources, used_filters=filters)
