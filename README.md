---
title: MarketMind Financial Intelligence API
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# MarketMind — AI-Powered Financial Intelligence Platform

[![MarketMind CI](https://github.com/gourab007-ai/MarketMind/actions/workflows/ci.yml/badge.svg)](https://github.com/gourab007-ai/MarketMind/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://marketmind-gg.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Explainable%20ML-9C27B0)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-2563EB)

**Live Interactive Demo:** [https://marketmind-gg.streamlit.app/](https://marketmind-gg.streamlit.app/)

> **Disclaimer:** MarketMind is a software engineering and educational portfolio project. Nothing in this repository or its hosted demo constitutes financial advice or an investment recommendation.

---

## Overview

**MarketMind** is an end-to-end financial NLP, retrieval-augmented generation (RAG), and explainable ML platform that processes corporate earnings-call PDF transcripts and SEC filings into structured KPIs, speaker-role sentiment signals, market-reaction classifications, SHAP explanations, and drift telemetry.

### Implemented Capabilities

- **PDF Earnings-Call Parsing:** Layout-aware text extraction via PyMuPDF (`src/ingestion/transcript_parser.py`) with explicit date-provenance tracking (no silent fallback date substitution) and section segmentation (`PREPARED_REMARKS`, `QA_QUESTION`, `QA_ANSWER`, `OPERATOR`). *Note: MarketMind operates on text/PDF transcripts and does not include automated audio speech-to-text transcription (optional MP3 playback is only available if pre-recorded audio is linked locally).*
- **FinBERT Sentiment Analysis:** Domain-adapted financial polarity inference via `ProsusAI/finbert` (`src/processing/sentiment_analyzer.py`), with an automatic lexical fallback when running without transformer weights.
- **Speaker-Role Sentiment Analysis:** Classifies speaker turns by role (`CEO`, `CFO`, `Executive`, `Analyst`, `Operator`), tracks executive tone divergence (`CEO` vs. `CFO`), and computes strictly within-ticker consecutive-quarter sentiment deltas.
- **Rule-Based Q&A Evasion Detection:** Deterministic three-rule heuristic engine (`src/processing/evasion_detector.py`) scoring analyst-executive Q&A pairs on quantitative avoidance, institutional hedging phrases, and brevity anomalies.
- **Financial Metric Extraction:** Clause-level extraction of headline financial KPIs (Revenue, Data Center Revenue, GAAP & Non-GAAP Gross Margin, Diluted EPS) with forward-guidance separation, reporting-unit consistency, and within-ticker consecutive-quarter QoQ math (`src/processing/metric_extractor.py`, `src/features/feature_builder.py`).
- **LightGBM Market Signal Classification:** Multi-class LightGBM classifier (`src/models/trainer.py`) targeting short-horizon benchmark-relative abnormal returns (`T+1` primary, `T+3` secondary vs. `SMH`) with strict chronological split assertions, pre-call lookback isolation, native `NaN` handling, and Majority-Class / Logistic Regression baselines.
- **SHAP Explainability:** Exact `TreeExplainer` attributions (`src/models/explainer.py`, `src/models/shap_plots.py`) decomposing class log-odds into per-feature contributions, paired with global SHAP vs. LightGBM split/gain comparisons and interactive waterfall plots.
- **SEC Document Retrieval (ChromaDB & RAG):** Overlapping text chunking and 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` embeddings persisted in ChromaDB (`src/rag/vector_store.py`) with combined `$and` metadata filtering (`ticker`, `doc_type`, `call_id`), paired with an SEC EDGAR Form 10-K/10-Q loader (`src/rag/sec_loader.py`) and a Google Gemini RAG analyst agent (`src/rag/agent.py`) with deterministic offline fallback when `GEMINI_API_KEY` is unset.
- **FastAPI Backend:** REST API (`src/api/main.py`) exposing endpoints for companies, calls, PDF upload (filename sanitization + 50 MB size cap), signals & SHAP attributions, RAG chat/audits, due-diligence questions, backtesting, drift monitoring, and ReportLab PDF/Markdown report exports.
- **Streamlit Analytical Terminal:** Six-tab dark-mode UI (`dashboard/app.py`) covering Signal & SHAP Waterfall (with an interactive What-If sensitivity simulator), Evasion & Forensic Audit, Tone Dynamics & Guidance, AI Forensic Analyst Chat, Peer Benchmark, and MLOps & Drift Monitor.
- **Evaluation, Drift Monitoring & Reproducible Orchestration:** Event-driven backtester (`src/backtesting/backtester.py`), Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) drift monitor with zero-variance and small-sample guards (`src/models/monitoring.py`), MLflow experiment logging, and a fail-fast experiment runner (`src/run_experiment.py`).

---

## System Architecture

![MarketMind System Architecture](docs/architecture.png)

1. **Ingestion & Metadata Verification (`src/ingestion/`, `src/rag/sec_loader.py`):** Parses earnings-call PDFs, tracks call-date provenance and `BMO`/`INTRADAY`/`AMC` session timing, downloads SEC EDGAR Form 10-K/10-Q filings, and fetches adjusted daily prices via `yfinance`.
2. **NLP & Feature Engineering (`src/processing/`, `src/features/`):** Performs speaker diarization, FinBERT polarity scoring, rule-based Q&A evasion scoring, KPI extraction, pre-call lookbacks, and leakage-guarded feature assembly.
3. **Storage (`src/db/`, `src/rag/vector_store.py`):** Uses **SQLite by default** via SQLAlchemy (`data/marketmind.db`), alongside persistent ChromaDB vector storage (`data/vector_store/`). An external PostgreSQL URL can be supplied via `DATABASE_URL` (`psycopg2-binary` is included in `requirements.txt`), though PostgreSQL is not provisioned in `docker-compose.yml` or tested in CI.
4. **Modeling, XAI, RAG & MLOps (`src/models/`, `src/backtesting/`, `src/rag/agent.py`):** Chronological LightGBM training, SHAP TreeExplainer, event backtesting, PSI/KS drift checks, and source-cited RAG Q&A.
5. **Serving & UI (`src/api/`, `dashboard/`, `src/run_experiment.py`):** FastAPI REST backend, Streamlit analytical terminal, and fail-fast CLI orchestrator.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.12+ (CI verified on Python 3.12; local & `Dockerfile` verified on Python 3.14) |
| **NLP & Embeddings** | `transformers` (`ProsusAI/finbert`), `sentence-transformers` (`all-MiniLM-L6-v2`), PyMuPDF |
| **RAG & Vector Store** | ChromaDB, `google-genai` (Gemini Flash), SEC EDGAR public API |
| **ML, XAI & Stats** | LightGBM, scikit-learn, SHAP, SciPy, pandas, NumPy |
| **Market Data** | `yfinance` |
| **Database & Tracking** | SQLAlchemy + SQLite (default; external PostgreSQL via `DATABASE_URL`), MLflow |
| **Backend & Reports** | FastAPI, Pydantic, Uvicorn, ReportLab |
| **Frontend** | Streamlit, Plotly |
| **DevOps & Quality** | Docker, Docker Compose, Render (`render.yaml`), GitHub Actions, `pytest`, `ruff` |

---

## Installation & Configuration

### Prerequisites
- **Python 3.12+** (matches `pyproject.toml`; CI tests on Python 3.12, while local development and `Dockerfile` use Python 3.14)
- Git
- *(Optional)* Docker & Docker Compose

### 1. Clone and Install

```bash
git clone https://github.com/gourab007-ai/MarketMind.git
cd MarketMind

python -m venv venv
# Windows (Command Prompt / PowerShell):
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
# Windows:
copy .env.example .env
# macOS / Linux:
cp .env.example .env
```

| Variable | Description | Default |
|---|---|---|
| `DATABASE_URL` | SQLAlchemy database URL (SQLite default; external PostgreSQL optional) | `sqlite:///data/marketmind.db` |
| `API_HOST` / `API_PORT` | FastAPI bind host and port (`PORT` overrides `API_PORT` on Render) | `0.0.0.0` / `8000` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:8501,http://localhost:8502` |
| `GEMINI_API_KEY` | Google AI Studio key for live RAG generation *(optional; falls back cleanly)* | *(unset)* |
| `GEMINI_MODEL` | Gemini model identifier | `gemini-2.0-flash` |
| `SEC_USER_AGENT` | SEC EDGAR compliant User-Agent (`AppName email@domain.com`) | `MarketMind Research Platform contact@example.com` |
| `MODEL_URL` | Optional private URL to download `final_model.pkl` at startup without committing binaries | *(unset)* |
| `MARKETMIND_API_URL` | FastAPI base URL used by Streamlit (`dashboard/api_client.py`) | `http://localhost:8000` |

> **Excluded Private Artifacts:** Private earnings-call PDFs, processed feature matrices, trained model binaries (`.pkl`), local SQLite/ChromaDB stores, and generated reports are intentionally excluded from this public repository via `.gitignore`. To run the full training or ingestion pipeline locally, place your own transcript PDFs under `data/raw/transcripts/<TICKER>/<YEAR>/`.

---

## Execution Instructions

### 1. Verify Database Schema & Launch API + Dashboard

```bash
# Verify SQLAlchemy schema creation (in-memory SQLite + configured .env if present)
python scripts/verify_db.py

# Terminal 1 — Start FastAPI backend (Swagger UI at http://localhost:8000/docs)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Start Streamlit terminal (UI at http://localhost:8501)
streamlit run dashboard/app.py
```

### 2. Run Processing & Experiment Pipelines (With Local Transcripts)

```bash
# Process a single transcript PDF end-to-end
python -m src.pipeline --pdf data/raw/transcripts/NVDA/2026/sample.pdf

# Or run the full fail-fast experiment runner (requires local transcripts & verified call-date CSV)
python -m src.run_experiment

# Individual pipeline modules
python -m src.rag.sec_loader
python -m src.rag.vector_store
python -m src.features.market_returns
python -m src.features.feature_builder
python -m src.models.trainer
python -m src.models.monitoring
```

### 3. Run with Docker

```bash
# Single FastAPI container (matches root Dockerfile & Render)
docker build -t marketmind-api .
docker run -p 10000:10000 -e GEMINI_API_KEY=your_key marketmind-api

# Multi-service stack (API + Streamlit Dashboard + MLflow)
docker compose up --build
```

### 4. Linting & Automated Tests

```bash
ruff check src/ tests/ dashboard/
pytest tests/ -v
```

Tests that inspect private local datasets, trained models, or generated report artifacts skip cleanly when those files are absent; all unit, API, feature-engineering, leakage-guard, market-return, drift, evasion, and RAG tests execute in clean environments.

---

## Cloud Deployment & External Service Constraints

This repository includes deployment configs for **Render** (`render.yaml` + `Dockerfile`) and **Streamlit Community Cloud** (`dashboard/app.py` + `dashboard/requirements.txt`).

- **Render (`render.yaml`, Free Plan):** Builds the root `Dockerfile` on port `10000` with health check `/health`, `DEBUG=False`, and `sync: false` secrets (`GEMINI_API_KEY`, `MODEL_URL`). Free-tier Render instances have **512 MB RAM**, an **ephemeral filesystem** (local SQLite/ChromaDB state resets on redeploy or restart), and **spin down after ~15 minutes of inactivity** (causing **30–50 s cold starts**).
- **Streamlit Community Cloud (`dashboard/app.py`):** Uses `dashboard/requirements.txt`, provides **~1 GB RAM**, puts inactive apps to sleep, and reads `MARKETMIND_API_URL` from Streamlit Secrets. When the backend is waking up or no private model/dataset is hosted, the UI falls back cleanly to illustrative demo data (`dashboard/utils/mock_data.py`).
- **External Service Dependencies:**
  - **Yahoo Finance (`yfinance`):** Unofficial public market-data endpoint; subject to occasional throttling or schema changes.
  - **SEC EDGAR REST API:** Requires a valid `SEC_USER_AGENT` header and fair-use rate limiting; Form 10-K/10-Q fetching applies to U.S. domestic filers.
  - **Google Gemini API (`google-genai`):** Requires a user-supplied `GEMINI_API_KEY` and is subject to Google AI Studio rate/quota limits.
  - **Hugging Face Hub:** Downloads `ProsusAI/finbert` and `all-MiniLM-L6-v2` weights on first local run unless cached offline.

---

## Public Repository Structure

```text
MarketMind/
├── .github/workflows/ci.yml    # GitHub Actions: ruff lint, pytest (Python 3.12), docker compose check
├── docs/architecture.png       # Six-layer system architecture diagram
├── src/
│   ├── ingestion/              # PDF transcript parser & speaker diarizer
│   ├── processing/             # KPI extractor, FinBERT sentiment, rule-based evasion engine
│   ├── features/               # Within-ticker QoQ builder & session-aligned market returns
│   ├── rag/                    # ChromaDB store, SEC EDGAR 10-K/10-Q loader, Gemini agent
│   ├── models/                 # Chronological LightGBM trainer, SHAP explainer, PSI/KS monitor
│   ├── backtesting/            # Event-driven strategy backtester
│   ├── reporting/              # Markdown & ReportLab PDF intelligence reports
│   ├── api/                    # FastAPI REST backend (main.py)
│   ├── db/                     # SQLAlchemy ORM models, SQLite/PostgreSQL connection, seeding
│   ├── config.py               # Environment-driven configuration
│   ├── pipeline.py             # Single-PDF / batch transcript processor
│   └── run_experiment.py       # Fail-fast end-to-end experiment runner
├── dashboard/                  # Six-tab Streamlit UI, API client, and demo fallback provider
├── models/                     # Feature contract schema only (feature_columns.json; .pkl excluded)
├── data/                       # Empty directory placeholders (.gitkeep only; datasets excluded)
├── reports/                    # Empty directory placeholder (.gitkeep only; reports excluded)
├── scripts/verify_db.py        # Database schema & connection verifier
├── tests/                      # Automated unit, API, pipeline & regression tests (pytest)
├── docker/                     # Service-specific Dockerfiles & compose config
├── Dockerfile                  # Root production FastAPI container image (python:3.14-slim)
├── docker-compose.yml          # Local API + Dashboard + MLflow stack
├── render.yaml                 # Render Web Service Blueprint
├── pyproject.toml              # Project metadata, ruff & pytest configuration
├── requirements.txt            # Core Python dependencies
└── .env.example                # Environment variable template
```

---

## Author

**Gourab Ghosh** — [github.com/gourab007-ai](https://github.com/gourab007-ai)

---

## Licensing & Reuse Notice

No `LICENSE` file is currently included in this repository. **All rights are reserved; no license is granted for reuse, modification, or redistribution** unless an explicit license is added by the author.
