# Local OCR & Dynamic RAG System

A **fully offline** document-processing + Retrieval-Augmented Generation (RAG) pipeline for
**Bangla / English / mixed** scanned documents and PDFs. No data leaves the machine — OCR,
embeddings, vector store, and the answering LLM all run locally.

> Upload a scanned doc → local OCR extracts text → text is chunked, embedded, and stored
> with metadata in a vector DB → ask natural-language questions with **strict manual
> filters (date / type / language)** combined with **semantic search** → get a grounded,
> cited answer from a local LLM.

---

## 1. Architecture

```
 Browser UI (app/static/index.html)
   │  POST /upload (file + doc_type + doc_date)        │  POST /search (query + filters)
   ▼                                                   ▼
 FastAPI backend (app/)
   ocr.py        pdf2image(poppler) + pytesseract(ben+eng) ─► raw text + word confidences
   chunking.py   recursive split (Bangla danda ।, newline…) + overlap; per-doc lang detect
   embeddings.py sentence-transformers multilingual (CPU)  ─► dense vectors
   vectorstore.py Qdrant upsert: vector + payload{doc_id, filename, doc_type, language,
                                                   doc_date(epoch-day), page, chunk_idx, text}
   rag.py        build Qdrant Filter from manual filters + query vector ─► retrieve
                 ─► context ─► local Ollama LLM ─► grounded, cited answer
   │                                  │
   ▼ HTTP/gRPC                        ▼ HTTP
 Qdrant (Docker)                    Ollama (host :11434, qwen2.5 instruct)
 payload indexes on
 doc_type / language / doc_date
```

**Everything local:** Qdrant (Docker container), embeddings (sentence-transformers on CPU),
LLM (Ollama on host). No commercial/external API is called anywhere in the code.

---

## 2. The three "must explain" points

### 2.1 OCR model choice, trade-offs, Bangla accuracy

**Choice: Tesseract 5 (LSTM/OEM 1) with `ben+eng` traineddata**, run inside Docker so the
Bangla language pack and poppler are reproducible across machines.

| Engine | Bangla accuracy | Cost | Why / why not here |
|---|---|---|---|
| **Tesseract `ben+eng`** (chosen) | decent on clean print, weaker on conjuncts | very light, CPU, easy packaging | reproducible offline baseline, no GPU |
| Surya | high (incl. complex scripts) | heavy, GPU-preferred, large download | great accuracy but impractical on CPU-only box |
| EasyOCR | good, between the two | torch-based, heavier | offered as drop-in (`OCR_ENGINE=easyocr`) |
| Vision-LLM (Qwen2-VL etc.) | highest on messy scans | GPU + big VRAM | overkill / too slow on CPU |

**Trade-off made:** prioritized *reproducibility and CPU-friendliness* over peak accuracy.
The OCR engine is **pluggable** (`OCR_ENGINE` env) so a reviewer with a GPU can switch to
EasyOCR for harder Bangla without code changes.

**Baseline Bangla accuracy (observed characteristics):**
- Clean, digital-quality Bangla text (300 DPI): **good** — most words correct.
- Printed scans: **usable** — occasional errors on punctuation and joined letters.
- Complex conjuncts (যুক্তাক্ষর like ক্ষ, ত্র, জ্ঞ), low DPI, or handwriting: **degraded** —
  character-level errors on conjuncts are Tesseract's known Bangla weakness.
- **Mitigations applied in `ocr.py`:** rasterize PDFs at 300 DPI, grayscale +
  denoise + adaptive threshold preprocessing, `--oem 1 --psm 3`, and per-word confidence
  logging so low-confidence pages are visible in the processing logs.

### 2.2 Chunking strategy & embedding model

**Chunking (`app/chunking.py`):** recursive character splitter with **Bangla-aware
separators** in priority order: `\n\n`, `\n`, **danda `।`**, `. `, `? `, `! `, `; `, `, `,
space, then hard-wrap. Default `CHUNK_SIZE=800` chars with `CHUNK_OVERLAP=120`.
- The danda `।` is Bangla's sentence terminator, so splitting on it keeps semantic units
  intact. Overlap preserves context across boundaries (Bangla sentences are long; overlap
  prevents conjunct/clause loss at cut points).
- Each chunk carries metadata: `page`, `chunk_idx`, plus the document-level `language`,
  `doc_type`, `doc_date`.

**Embedding model:** default **`intfloat/multilingual-e5-small`** (fast, CPU-friendly,
100+ languages incl. Bangla), upgradeable to **`BAAI/bge-m3`** (stronger Bangla+English,
1024-dim) via `EMBEDDING_MODEL`.
- **One multilingual model, one shared vector space** — so a Bangla query can retrieve
  English chunks and vice-versa (**cross-lingual retrieval**), which is essential for a
  bilingual corpus. Separate per-language models would fragment the space and break
  cross-lingual matches.
- e5 models need `query:` / `passage:` prefixes — handled automatically in
  `embeddings.py`. Vectors are L2-normalized and compared with **cosine** distance.

### 2.3 How manual metadata filtering works with vector similarity

Each chunk is one Qdrant **point** = `vector` + `payload`. Payload fields `doc_type`,
`language`, `doc_date` (stored as an **integer epoch-day** so ranges work) and `doc_id`
have **payload indexes**.

On search (`app/vectorstore.py` → `build_filter` + `search`):
1. Manual UI filters become a strict Qdrant `Filter` of **`must`** conditions:
   `doc_type == …`, `language == …`, `doc_date` within `[date_from, date_to]`.
2. The query text is embedded into a vector.
3. `query_points(query=vector, query_filter=filter)` makes Qdrant **pre-filter** the
   payload first, then run **ANN cosine similarity only inside the filtered subset**.

So filters are **hard constraints** (structured `WHERE`) while ranking within them is
**semantic** (vector `ORDER BY similarity`). That is the hybrid: *strict metadata gate +
fuzzy semantic ranking*, computed in a single store-side query — no post-filtering, no
leaking of out-of-filter results.

---

## 3. Quick start

### Prerequisites
- Docker + Docker Compose, and **Ollama** installed on the host.

### Run (Docker, recommended — bundles Tesseract+Bangla+poppler)
```powershell
# 1. pull a local LLM (multilingual) on the host
ollama pull qwen2.5:3b-instruct

# 2. build + start Qdrant and the app
docker compose up -d --build

# 3. generate a bilingual sample doc
python scripts/make_sample.py     # writes samples/sample_invoice_bn_en.png|pdf
```
Or just run `scripts/setup.ps1` which does all three.

Open **http://localhost:8000** — upload the sample, then search.
Qdrant dashboard: **http://localhost:6333/dashboard**.

### Run the backend on the host instead of Docker
Install Tesseract (with `ben`) + poppler and set `TESSERACT_CMD` / `POPPLER_PATH` in `.env`,
then:
```powershell
pip install -r requirements.txt
copy .env.example .env
# start only Qdrant in Docker:
docker compose up -d qdrant
uvicorn app.main:app --reload
```

---

## 4. API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/upload` | multipart `file` + optional `doc_type`, `doc_date` → OCR→chunk→embed→store. Returns counts, detected language, preview, and **processing logs** (shown in the UI and stdout for the demo). |
| `POST` | `/search` | JSON `{query, filters{doc_type,language,date_from,date_to}, top_k}` → hybrid retrieve + local-LLM answer + sources. |
| `GET` | `/documents` | list ingested docs + metadata. |
| `GET` | `/healthz` | health check. |
| `GET` | `/` | web UI. |

Example search:
```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d '{
  "query": "মোট পরিমাণ কত?",
  "filters": {"language": "mixed", "doc_type": "invoice",
              "date_from": "2024-01-01", "date_to": "2024-12-31"},
  "top_k": 5
}'
```

---

## 5. Database schema (Qdrant)

Collection **`documents`** — vectors: size = embedding dim (384 for e5-small / 1024 for
bge-m3), distance **Cosine**.

| Payload field | Type | Indexed | Use |
|---|---|---|---|
| `doc_id` | keyword | ✓ | group chunks per document |
| `filename` | keyword | – | display / citation |
| `doc_type` | keyword | ✓ | manual filter |
| `language` | keyword | ✓ | manual filter (`bn`/`en`/`mixed`) |
| `doc_date` | integer (epoch-day) | ✓ | manual **range** filter |
| `page` | integer | – | citation |
| `chunk_idx` | integer | – | ordering |
| `text` | text | – | returned context / answer grounding |

Point `id` is a UUID per chunk; the vector is the L2-normalized chunk embedding.

---

## 6. Configuration

All via `.env` (see `.env.example`): OCR engine/langs/DPI, embedding model/device,
chunk size/overlap, Qdrant URL/collection, Ollama URL/model, top-k.

---

## 7. Demo video checklist
1. Show `docker compose up` / Ollama running locally (no network calls).
2. Upload `samples/sample_invoice_bn_en.png` (Bangla text) → show the `[ocr] … tesseract …`
   logs in the UI / terminal proving **local** processing.
3. In search, apply a **manual filter** (e.g. `language=mixed`, a date range) **plus** a
   Bangla natural-language query (e.g. "মোট পরিমাণ কত?").
4. Show the dynamic RAG answer + cited source chunks.

---

## 8. Project layout
```
app/                FastAPI backend (ocr, chunking, embeddings, vectorstore, rag, main)
app/static/         single-page UI
Dockerfile          app image w/ tesseract(ben)+poppler
docker-compose.yml  qdrant + app (ollama on host)
scripts/            setup.ps1, make_sample.py
samples/            generated bilingual sample
plan.md             investigation + implementation plan
```
