"""Local OCR: PDF / image -> text. No external APIs.

Engine is pluggable via OCR_ENGINE:
  - tesseract (default): pytesseract with ben+eng, CPU, light.
  - easyocr: torch-based, heavier, often better on complex Bangla (needs install).
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .config import settings

logger = logging.getLogger("ocr")


@dataclass
class OcrPage:
    page: int
    text: str
    mean_confidence: float = 0.0


@dataclass
class OcrResult:
    pages: list[OcrPage] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


# ---------------------------------------------------------------- preprocessing
def _preprocess(img: Image.Image) -> Image.Image:
    """Grayscale + adaptive threshold to help OCR on scanned pages."""
    arr = np.array(img.convert("L"))
    # Light denoise then adaptive threshold (handles uneven scan lighting).
    arr = cv2.fastNlMeansDenoising(arr, h=10)
    arr = cv2.adaptiveThreshold(
        arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
    return Image.fromarray(arr)


# ---------------------------------------------------------------- rasterize
def _images_from_bytes(data: bytes, filename: str, logs: list[str]) -> list[Image.Image]:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pdf2image import convert_from_bytes

        kwargs = {"dpi": settings.ocr_dpi}
        if settings.poppler_path:
            kwargs["poppler_path"] = settings.poppler_path
        logs.append(f"[ocr] rasterizing PDF at {settings.ocr_dpi} DPI (poppler, local)")
        return convert_from_bytes(data, **kwargs)
    # single image
    logs.append("[ocr] loading image")
    return [Image.open(io.BytesIO(data))]


# ---------------------------------------------------------------- tesseract
def _ocr_tesseract(images: list[Image.Image], logs: list[str]) -> list[OcrPage]:
    import pytesseract

    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    pages: list[OcrPage] = []
    config = "--oem 1 --psm 3"  # LSTM engine, automatic page segmentation
    for i, img in enumerate(images, start=1):
        pre = _preprocess(img)
        logs.append(f"[ocr] tesseract page {i} langs={settings.ocr_langs} cfg='{config}'")
        data = pytesseract.image_to_data(
            pre, lang=settings.ocr_langs, config=config,
            output_type=pytesseract.Output.DICT,
        )
        words, confs = [], []
        for word, conf in zip(data["text"], data["conf"]):
            if word and word.strip():
                words.append(word)
                try:
                    c = float(conf)
                    if c >= 0:
                        confs.append(c)
                except ValueError:
                    pass
        text = pytesseract.image_to_string(pre, lang=settings.ocr_langs, config=config)
        mean_conf = float(np.mean(confs)) if confs else 0.0
        logs.append(f"[ocr] page {i}: {len(words)} words, mean_conf={mean_conf:.1f}")
        pages.append(OcrPage(page=i, text=text.strip(), mean_confidence=mean_conf))
    return pages


# ---------------------------------------------------------------- easyocr
def _ocr_easyocr(images: list[Image.Image], logs: list[str]) -> list[OcrPage]:
    import easyocr  # type: ignore

    reader = easyocr.Reader(["bn", "en"], gpu=False)
    pages: list[OcrPage] = []
    for i, img in enumerate(images, start=1):
        logs.append(f"[ocr] easyocr page {i} (bn,en) cpu")
        arr = np.array(img.convert("RGB"))
        results = reader.readtext(arr, detail=1, paragraph=False)
        lines = [r[1] for r in results]
        confs = [float(r[2]) * 100 for r in results if len(r) > 2]
        mean_conf = float(np.mean(confs)) if confs else 0.0
        pages.append(OcrPage(page=i, text="\n".join(lines).strip(), mean_confidence=mean_conf))
    return pages


# ---------------------------------------------------------------- public
def run_ocr(data: bytes, filename: str) -> OcrResult:
    logs: list[str] = []
    logs.append(f"[ocr] engine={settings.ocr_engine} file={filename}")
    images = _images_from_bytes(data, filename, logs)
    logs.append(f"[ocr] {len(images)} page(s) to process locally")

    if settings.ocr_engine == "easyocr":
        pages = _ocr_easyocr(images, logs)
    else:
        pages = _ocr_tesseract(images, logs)

    for line in logs:
        logger.info(line)
    return OcrResult(pages=pages, logs=logs)
