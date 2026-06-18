"""Local multilingual embeddings via sentence-transformers (CPU)."""
from __future__ import annotations

import logging
import threading

from .config import settings

logger = logging.getLogger("embeddings")

_model = None
_lock = threading.Lock()


def _needs_e5_prefix() -> bool:
    name = settings.embedding_model.lower()
    return "e5" in name


def get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("loading embedding model %s on %s",
                            settings.embedding_model, settings.embedding_device)
                _model = SentenceTransformer(
                    settings.embedding_model, device=settings.embedding_device
                )
    return _model


def vector_size() -> int:
    return get_model().get_sentence_embedding_dimension()


def embed_passages(texts: list[str]) -> list[list[float]]:
    model = get_model()
    if _needs_e5_prefix():
        texts = [f"passage: {t}" for t in texts]
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=16,
                        show_progress_bar=False)
    return [v.tolist() for v in vecs]


def embed_query(text: str) -> list[float]:
    model = get_model()
    if _needs_e5_prefix():
        text = f"query: {text}"
    vec = model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
    return vec.tolist()
