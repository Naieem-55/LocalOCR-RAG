# Plan — Local OCR & Dynamic RAG System (Assessment 3)

## 0. Goal restate
Fully local (no external commercial API) pipeline:
1. Upload scanned docs / PDFs (Bangla, English, or mixed).
2. OCR locally → extract multilingual text.
3. Chunk + embed → store text + metadata in vector store.
4. Natural-language RAG search answering from processed files.
5. Hybrid search: strict manual metadata filters (date / type / language) **+** semantic query.

## 1. Environment (verified)
- Windows 11, Python 3.13.9, Docker 28.3 + Compose v2.39, Ollama 0.30.9, git 2.54.
- CPU-only (no NVIDIA GPU), 28 cores, 32 GB RAM.
- Tesseract binary NOT installed on host → must run OCR inside Docker (reproducible) or install host binary. Chosen: Docker bundles tesseract + bangla lang data + poppler.

## 2. Architecture

```
        ┌──────────────────────────── Browser UI (static HTML/JS) ───────────────────────────┐
        │  upload form          filters(date,type,lang) + NL query        RAG answer + sources │
        └───────────────▲───────────────────────────▲──────────────────────────▲──────────────┘
                         │ POST /upload              │ POST /search             │
        ┌────────────────┴───────────────────────────┴──────────────────────────┴──────────────┐
        │                              FastAPI backend (app/)                                    │
        │  main.py  routes                                                                       │
        │  ocr.py   pdf2image(poppler)+pytesseract(ben+eng)  ->  raw text + per-doc lang detect  │
        │  chunking.py  recursive splitter (Bangla danda ।, newline, space) + overlap            │
        │  embeddings.py  sentence-transformers multilingual (e5-small default / bge-m3 opt)     │
        │  vectorstore.py  Qdrant upsert(points = vector + payload metadata)                     │
        │  rag.py   retrieve(filter + vector) -> context -> Ollama local LLM -> grounded answer  │
        └───────────────▲───────────────────────────────────────────────▲────────────────────────┘
                         │ gRPC/HTTP                                      │ HTTP
                ┌────────┴─────────┐                            ┌─────────┴─────────┐
                │ Qdrant (docker)  │                            │ Ollama (host:11434)│
                │ collection +     │                            │ qwen2.5 instruct   │
                │ payload indexes  │                            │ (multilingual)     │
                └──────────────────┘                            └────────────────────┘
```

### Hybrid search mechanics (the key "must explain")
- Each chunk stored as Qdrant **point**: `{ id, vector(dense), payload{ doc_id, filename, doc_type, language, doc_date(int epoch day), page, text, chunk_idx } }`.
- Payload fields `doc_type`, `language`, `doc_date` get **payload indexes** → fast filtering.
- Query flow: build a Qdrant `Filter` from manual UI filters (must conditions: `doc_type==`, `language==`, `doc_date` range) → pass alongside the query vector to `query_points`. Qdrant applies the filter as a **pre-filter** over the payload, then runs ANN vector similarity (cosine) only within the filtered subset. So filters are *strict* (hard constraints) while ranking inside them is *semantic*. This is true hybrid: structured WHERE + vector ORDER BY.

## 3. Component choices + trade-offs (for the writeup)

### OCR — Tesseract 5 (LSTM) `ben+eng`
- **Why**: fully offline, light on CPU, trivial Docker packaging, mature Bangla `ben.traineddata`, page-segmentation control, gives word confidences.
- **Trade-off vs Surya / EasyOCR / vision-LLM**: Surya & vision-LLMs (e.g. Qwen2-VL) give higher accuracy on complex/conjunct Bangla (যুক্তাক্ষর) and degraded scans but are heavy (GPU-hungry, slow on CPU, large downloads). EasyOCR is middle ground but also torch-heavy. For a CPU-only reproducible container, Tesseract is the pragmatic baseline.
- **Pluggable**: `OCR_ENGINE=tesseract|easyocr` env so a reviewer with GPU can swap to EasyOCR for accuracy.
- **Baseline Bangla accuracy note** (documented in README): clean digital-quality Bangla ≈ good; printed scans ≈ usable; complex conjuncts / low-DPI / handwriting ≈ degraded (char errors on যুক্তবর্ণ). Mitigations: `--oem 1 --psm 3/6`, 300 DPI rasterize, grayscale + threshold preprocess.

### Embeddings — multilingual, bilingual-safe
- Default `intfloat/multilingual-e5-small` (~470 MB, fast on CPU, needs `query:`/`passage:` prefixes, 100+ langs incl Bangla).
- Upgrade `BAAI/bge-m3` (stronger Bangla+English, 1024-dim) via env `EMBEDDING_MODEL`.
- **Why multilingual single model**: one shared vector space for Bangla & English means a Bangla query can retrieve English chunks and vice-versa (cross-lingual retrieval) — essential for a bilingual corpus. Separate per-language models would fragment the space.

### Chunking
- Recursive character splitter, separators ordered: `\n\n`, `\n`, Bangla danda `।`, `.`, `?`, `!`, space.
- `CHUNK_SIZE≈800` chars, `CHUNK_OVERLAP≈120` to preserve context across boundaries (Bangla sentences run long; overlap keeps conjunct context).
- Metadata attached per chunk: page, chunk_idx, language (per-doc detected), doc_type, doc_date.

### Vector store — Qdrant
- Native filter+vector hybrid, payload indexing, Docker one-liner, cosine distance, persistent volume.

### LLM generation — Ollama (host)
- `qwen2.5:3b-instruct` default (good multilingual incl Bangla, small CPU footprint). Configurable `OLLAMA_MODEL`.
- Strict grounded prompt: answer only from retrieved context, cite sources, reply in query language.

## 4. API
- `POST /upload` (multipart): file + optional `doc_type`, `doc_date` → runs OCR, chunk, embed, upsert. Returns doc_id, page/chunk counts, detected language, preview, **streamed processing logs** also written to server stdout (for demo video).
- `POST /search` (json): `{ query, filters{ doc_type?, language?, date_from?, date_to? }, top_k }` → hybrid retrieve → Ollama answer + source chunks.
- `GET /documents` : list ingested docs + metadata.
- `GET /healthz`, `GET /` (UI).

## 5. Files to create
```
app/{__init__,config,schemas,ocr,chunking,embeddings,vectorstore,rag,main}.py
app/static/index.html
Dockerfile                 # app + tesseract(ben) + poppler
docker-compose.yml         # qdrant + app  (ollama on host)
requirements.txt
.env.example
README.md                  # setup, writeup, accuracy notes, demo script
scripts/{setup.ps1,make_sample.py}
samples/                   # generated bangla+english sample pdf/png
.gitignore
```

## 6. DB schema (Qdrant)
- Collection `documents`, vector size = model dim, distance = Cosine.
- Payload schema + indexes: `doc_type`(keyword), `language`(keyword), `doc_date`(integer, epoch-day), `doc_id`(keyword). Documented in README + schema section.

## 7. Steps
1. plan.md (this).
2. requirements.txt, .env.example, .gitignore.
3. config + schemas.
4. ocr.py (pdf/image → text, preprocess, lang detect, logging).
5. chunking.py, embeddings.py, vectorstore.py.
6. rag.py (Ollama).
7. main.py routes + static UI.
8. Dockerfile + docker-compose.
9. scripts (sample generator, setup).
10. README with full writeup.
11. Smoke test: start Qdrant, ingest sample, run a filtered query end-to-end.
12. git init + commit.

## 8. Validation / acceptance
- Upload Bangla sample → logs show local OCR → text extracted.
- `/documents` lists it with language=bn/mixed.
- `/search` with `language=bn` filter + Bangla NL query → grounded answer + sources.
- All offline (Qdrant local, embeddings local, Ollama local). No external API calls in code.
