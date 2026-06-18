"""Qdrant vector store: collection mgmt, upsert, hybrid (filter+vector) search."""
from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from .config import settings
from .embeddings import vector_size

logger = logging.getLogger("vectorstore")

_client: Optional[QdrantClient] = None


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url, timeout=60)
    return _client


# ---- date <-> epoch-day (integer, range-filterable) ----
_EPOCH = date(1970, 1, 1)


def date_to_epoch_day(d: str | None) -> Optional[int]:
    if not d:
        return None
    parsed = datetime.strptime(d[:10], "%Y-%m-%d").date()
    return (parsed - _EPOCH).days


def epoch_day_to_date(n: int | None) -> Optional[str]:
    if n is None:
        return None
    return (_EPOCH.fromordinal(_EPOCH.toordinal() + n)).isoformat()


def ensure_collection() -> None:
    c = client()
    name = settings.qdrant_collection
    if c.collection_exists(name):
        return
    logger.info("creating collection %s", name)
    c.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=vector_size(), distance=qm.Distance.COSINE),
    )
    # payload indexes -> fast manual metadata filtering
    for field, schema in [
        ("doc_type", qm.PayloadSchemaType.KEYWORD),
        ("language", qm.PayloadSchemaType.KEYWORD),
        ("doc_id", qm.PayloadSchemaType.KEYWORD),
        ("doc_date", qm.PayloadSchemaType.INTEGER),
    ]:
        c.create_payload_index(collection_name=name, field_name=field, field_schema=schema)


def upsert_chunks(points: list[qm.PointStruct]) -> None:
    client().upsert(collection_name=settings.qdrant_collection, points=points)


def build_filter(
    doc_type: Optional[str] = None,
    language: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> Optional[qm.Filter]:
    """Translate manual UI filters into a strict Qdrant pre-filter (AND of musts)."""
    must: list[qm.FieldCondition] = []
    if doc_type:
        must.append(qm.FieldCondition(key="doc_type", match=qm.MatchValue(value=doc_type)))
    if language:
        must.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=language)))
    if doc_id:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)))
    gte = date_to_epoch_day(date_from)
    lte = date_to_epoch_day(date_to)
    if gte is not None or lte is not None:
        must.append(qm.FieldCondition(key="doc_date", range=qm.Range(gte=gte, lte=lte)))
    return qm.Filter(must=must) if must else None


def search(query_vector: list[float], flt: Optional[qm.Filter], top_k: int):
    """Pre-filter by payload, then ANN cosine ranking within the filtered set."""
    res = client().query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=flt,
        limit=top_k,
        with_payload=True,
    )
    return res.points


def list_documents() -> list[dict]:
    """Aggregate points into per-document summaries via scroll."""
    c = client()
    docs: dict[str, dict] = {}
    offset = None
    while True:
        records, offset = c.scroll(
            collection_name=settings.qdrant_collection,
            limit=256, offset=offset, with_payload=True, with_vectors=False,
        )
        for r in records:
            p = r.payload or {}
            did = p.get("doc_id")
            if not did:
                continue
            d = docs.setdefault(did, {
                "doc_id": did,
                "filename": p.get("filename"),
                "language": p.get("language"),
                "doc_type": p.get("doc_type"),
                "doc_date": epoch_day_to_date(p.get("doc_date")),
                "pages": 0,
                "chunks": 0,
            })
            d["chunks"] += 1
            d["pages"] = max(d["pages"], int(p.get("page", 1)))
        if offset is None:
            break
    return list(docs.values())
