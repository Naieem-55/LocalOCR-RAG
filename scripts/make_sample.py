"""Generate a bilingual (Bangla+English) sample as PNG + PDF for the demo.

Renders text to an image (so the pipeline genuinely OCRs it, not just text-extract).
Run:  python scripts/make_sample.py
Needs a Bangla-capable font; tries common locations, else falls back to PIL default
(English only). On Linux install: fonts-noto-bengali.
"""
from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)

LINES = [
    "Invoice / চালান",
    "Date: 2024-03-15   তারিখ: ২০২৪-০৩-১৫",
    "Company: Onnorokom Software   প্রতিষ্ঠান: অন্যরকম সফটওয়্যার",
    "Item: Laptop computer   পণ্য: ল্যাপটপ কম্পিউটার",
    "Quantity / পরিমাণ: 2",
    "Unit price / একক মূল্য: 75,000 BDT",
    "Total amount / মোট পরিমাণ: 150,000 টাকা",
    "Note: Payment due within 30 days.",
    "নোট: ত্রিশ দিনের মধ্যে পরিশোধ করতে হবে।",
]

FONT_CANDIDATES = [
    "C:/Windows/Fonts/Nirmala.ttc",            # Windows Bangla-capable (collection)
    "C:/Windows/Fonts/NirmalaUI.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "C:/Windows/Fonts/Vrinda.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf",
]


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    print("WARN: no Bangla font found, using default (Bangla may not render)")
    return ImageFont.load_default()


def main() -> None:
    W, H = 1240, 1000
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = load_font(34)
    y = 60
    for line in LINES:
        d.text((70, y), line, fill="black", font=font)
        y += 90
    png = OUT / "sample_invoice_bn_en.png"
    pdf = OUT / "sample_invoice_bn_en.pdf"
    img.save(png)
    img.save(pdf, "PDF", resolution=200.0)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
