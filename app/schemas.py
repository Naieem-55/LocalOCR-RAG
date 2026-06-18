"""Pydantic request/response models."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    doc_type: Optional[str] = None
    language: Optional[str] = None          # "bn" | "en" | "mixed"
    date_from: Optional[str] = None         # ISO "YYYY-MM-DD"
    date_to: Optional[str] = None           # ISO "YYYY-MM-DD"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    filters: SearchFilters = SearchFilters()
    top_k: Optional[int] = None


class SourceChunk(BaseModel):
    doc_id: str
    filename: str
    page: int
    chunk_idx: int
    language: str
    doc_type: Optional[str] = None
    doc_date: Optional[str] = None
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceChunk]
    used_filters: SearchFilters


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    language: str
    pages: int
    chunks: int
    doc_type: Optional[str] = None
    doc_date: Optional[str] = None
    text_preview: str
    logs: list[str]


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    language: str
    doc_type: Optional[str] = None
    doc_date: Optional[str] = None
    pages: int
    chunks: int
