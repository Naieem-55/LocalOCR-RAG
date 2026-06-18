# One-shot local setup (Windows PowerShell).
# Brings up Qdrant + app in Docker, pulls the Ollama model on the host.

$ErrorActionPreference = "Stop"

Write-Host "== 1. Pull local LLM via Ollama (host) ==" -ForegroundColor Cyan
$model = if ($env:OLLAMA_MODEL) { $env:OLLAMA_MODEL } else { "qwen2.5:3b-instruct" }
ollama pull $model

Write-Host "== 2. Build + start Qdrant and app (Docker) ==" -ForegroundColor Cyan
docker compose up -d --build

Write-Host "== 3. Generate bilingual sample ==" -ForegroundColor Cyan
python scripts/make_sample.py

Write-Host ""
Write-Host "Ready:" -ForegroundColor Green
Write-Host "  UI      -> http://localhost:8000"
Write-Host "  Qdrant  -> http://localhost:6333/dashboard"
Write-Host "  Sample  -> samples/sample_invoice_bn_en.png"
