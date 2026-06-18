"""Central configuration, loaded from environment / .env."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OCR
    ocr_engine: str = "tesseract"
    ocr_langs: str = "ben+eng"
    ocr_dpi: int = 300
    tesseract_cmd: str = ""
    poppler_path: str = ""

    # Embeddings
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "cpu"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    # Ollama
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b-instruct"

    # Retrieval
    top_k: int = 5


settings = Settings()
