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

**Live Interactive Terminal:** [marketmind-gg.streamlit.app](https://marketmind-gg.streamlit.app/)

> **Disclaimer:** MarketMind is built for software engineering showcase, educational, and analytical purposes only. Nothing in this repository constitutes financial advice or an investment recommendation.

---

## Overview

**MarketMind** is an end-to-end AI and MLOps platform that transforms unstructured corporate earnings-call transcripts and SEC regulatory filings into structured financial metrics, role-level sentiment signals, explainable market-reaction classifications, grounded RAG Q&A, and automated drift telemetry.

### Core Capabilities

- **Financial Earnings-Call Analysis:** Layout-aware PDF transcript parsing via PyMuPDF with explicit date-provenance tracking (no silent fallback date fabrication), section segmentation (`PREPARED_REMARKS`, `QA_QUESTION`, `QA_ANSWER`, `OPERATOR`), and automated PDF/Markdown intelligence report generation.
- **FinBERT-Based Sentiment Analysis:** Domain-adapted financial polarity inference powered by `ProsusAI/finbert` (with lexical fallback when running lightweight), producing calibrated positive/negative/neutral probabilities and normalized compound scores in `[-1.0, +1.0]`.
- **Speaker-Role Sentiment Analysis:** Diarizes dialogue by institutional role (`CEO`, `CFO`, `Executive`, `Analyst`, `Operator`), computing role-specific sentiment aggregates, executive tone divergence (`CEO` vs. `CFO`), and strictly within-ticker consecutive-quarter sentiment deltas.
- **Rule-Based Q&A Evasion Detection:** Deterministic, interpretable three-rule heuristic engine scoring analyst-executive Q&A pairs across quantitative avoidance, institutional hedging phrases, and brevity anomalies.
- **Financial Metric Extraction:** Clause-level extraction of reported headline KPIs (Revenue, Data Center Revenue, GAAP & Non-GAAP Gross Margin, Diluted EPS) with forward-guidance separation, reporting-unit consistency, and strictly within-ticker consecutive-quarter QoQ calculations.
- **LightGBM Market Signal Classification:** Multi-class gradient-boosted decision tree pipeline predicting short-horizon benchmark-relative market reactions (`POSITIVE`, `NEUTRAL`, `NEGATIVE`) with strict chronological split enforcement, pre-call lookback isolation, native missing-value handling, and baseline comparisons (Majority-Class and Logistic Regression).
- **SHAP Explainability:** Exact polynomial-time `TreeExplainer` attributions decomposing class log-odds into per-feature contributions, paired with global SHAP vs. LightGBM split/gain importance views and interactive waterfall visualizations.
- **SEC Document Retrieval (ChromaDB & RAG):** Overlapping text chunking and 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` embeddings persisted in ChromaDB with combined metadata filtering (`ticker`, `doc_type`, `call_id`), powering a Google Gemini RAG analyst agent over transcripts and SEC EDGAR Form 10-K/10-Q filings.
- **FastAPI Backend:** Hardened REST service exposing endpoints for companies, calls, transcript upload (with filename sanitization and 50 MB size limits), signals with SHAP attributions, RAG chat & forensic audits, due-diligence questions, backtesting, drift monitoring, and ReportLab PDF exports.
- **Streamlit Dashboard:** Six-tab dark-mode analytical terminal covering Signal & SHAP Waterfall, Evasion & Forensic Audit, Tone Dynamics & Guidance, AI Forensic Analyst Chat, Peer Benchmarking, and MLOps Drift Governance.
- **Monitoring, Evaluation & Reproducibility:** Event-driven backtesting engine (Sharpe ratio, win rate, chronological drawdown, confidence sensitivity), Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) drift monitoring with zero-variance and small-sample guards, MLflow tracking, and a fail-fast experiment runner (`src/run_experiment.py`).

---

## System Architecture

![MarketMind System Architecture](docs/architecture.png)

MarketMind is organized into six decoupled layers:

1. **Ingestion & Metadata Verification (`src/ingestion/`, `src/rag/sec_loader.py`):** Parses PDF transcripts, verifies release dates and BMO/INTRADAY/AMC session timing, fetches SEC EDGAR filings (rate-limited with configurable `SEC_USER_AGENT`), and retrieves adjusted historical equity and benchmark prices via `yfinance`.
2. **NLP & Feature Engineering (`src/processing/`, `src/features/`):** Runs speaker diarization, FinBERT sentiment scoring, rule-based Q&A evasion analysis, financial metric extraction, pre-call market lookbacks, and leakage-free feature matrix assembly.
3. **Hybrid Persistence (`src/db/`, `src/rag/vector_store.py`):** Relational persistence via SQLAlchemy (SQLite by default, PostgreSQL-compatible) paired with persistent ChromaDB vector storage.
4. **Modeling, Explainability & Governance (`src/models/`, `src/backtesting/`, `src/rag/agent.py`):** Chronological LightGBM training with leakage assertions, SHAP TreeExplainer attributions, event-driven backtesting, PSI/KS drift governance, and source-cited RAG auditing.
5. **Serving & Orchestration (`src/api/`, `src/run_experiment.py`):** FastAPI REST backend with environment-driven CORS allowlists, non-root Docker packaging, and a single fail-fast CLI orchestrator.
6. **Analytical Terminal (`dashboard/`):** Interactive Streamlit UI communicating with FastAPI over REST with graceful offline/demo fallbacks.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Language & Runtime** | Python 3.12+ |
| **NLP & Embeddings** | `transformers` (`ProsusAI/finbert`), `sentence-transformers` (`all-MiniLM-L6-v2`), PyMuPDF |
| **RAG & Vector DB** | ChromaDB, Google `google-genai` (Gemini Flash), SEC EDGAR REST API |
| **ML, XAI & Statistics** | LightGBM, scikit-learn, SHAP (`TreeExplainer`), SciPy, pandas, NumPy |
| **Market Data** | `yfinance` |
| **Database & Tracking** | SQLAlchemy, SQLite / PostgreSQL, MLflow |
| **Backend & Reporting** | FastAPI, Pydantic, Uvicorn, ReportLab |
| **Frontend** | Streamlit, Plotly |
| **DevOps & Quality** | Docker, Docker Compose, Render Blueprint, GitHub Actions, `pytest`, `ruff` |

---

## Installation & Configuration

### Prerequisites
- Python 3.12+
- Git
- *(Optional)* Docker & Docker Compose for containerized execution

### 1. Clone and Install

```bash
git clone https://github.com/gourab007-ai/MarketMind.git
cd MarketMind

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your local settings:

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

Key environment variables:

| Variable | Description | Default |
|---|---|---|
| `DATABASE_URL` | SQLAlchemy connection string (SQLite or PostgreSQL) | `sqlite:///data/marketmind.db` |
| `GEMINI_API_KEY` | Google AI Studio API key for live RAG responses | *(optional; falls back cleanly)* |
| `GEMINI_MODEL` | Gemini model identifier | `gemini-2.0-flash` |
| `SEC_USER_AGENT` | SEC EDGAR compliant User-Agent (`AppName email@domain.com`) | `MarketMind Research Platform contact@example.com` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:8501,http://localhost:8502` |
| `MARKETMIND_API_URL` | Backend URL used by the Streamlit dashboard | `http://localhost:8000` |

> **Data Note:** Private datasets, raw earnings-call PDFs, trained binary model artifacts, and local databases are intentionally excluded from this public repository via `.gitignore`. Place your own transcript PDFs under `data/raw/transcripts/<TICKER>/<YEAR>/` to run the full pipeline locally.

---

## Execution Instructions

### Run the FastAPI Backend & Streamlit Dashboard

```bash
# Terminal 1 — Initialize DB (if needed) and start FastAPI backend
python scripts/verify_db.py
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Launch Streamlit analytical terminal
streamlit run dashboard/app.py
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`, and the dashboard runs at `http://localhost:8501`.

### Run the End-to-End Pipeline CLI

Once local transcript PDFs and verified call-date metadata are in place:

```bash
# Strict fail-fast mode (halts if unresolved dates or invalid feature values exist)
python -m src.run_experiment

# Or run individual stages:
python -m src.rag.sec_loader
python -m src.rag.vector_store
python -m src.features.market_returns
python -m src.features.feature_builder
python -m src.models.trainer
python -m src.models.monitoring
```

### Run with Docker

```bash
docker build -t marketmind-api .
docker run -p 10000:10000 -e GEMINI_API_KEY=your_key marketmind-api
```

### Run Linting & Automated Tests

```bash
ruff check src/ tests/ dashboard/
pytest tests/ -v
```

Tests that inspect local datasets or trained model artifacts skip gracefully when those private files are not present, while all unit, API, feature-engineering, leakage-guard, market-return, drift, evasion, and RAG tests execute in clean CI environments.

---

## Repository Structure

```text
MarketMind/
├── .github/workflows/ci.yml    # GitHub Actions lint, test & compose validation
├── docs/architecture.png       # Six-layer system architecture diagram
├── src/
│   ├── ingestion/              # PDF transcript parser & speaker diarizer
│   ├── processing/             # Metric extractor, FinBERT sentiment, evasion engine
│   ├── features/               # Within-ticker QoQ builder & session-aligned returns
│   ├── rag/                    # ChromaDB vector store, SEC EDGAR loader, Gemini agent
│   ├── models/                 # Chronological LightGBM trainer, SHAP & PSI/KS monitor
│   ├── backtesting/            # Event-driven strategy backtester
│   ├── reporting/              # Markdown & ReportLab PDF intelligence reports
│   ├── api/                    # FastAPI REST backend
│   ├── db/                     # SQLAlchemy ORM models & connection management
│   ├── config.py               # Environment-driven configuration
│   └── run_experiment.py       # Fail-fast end-to-end experiment orchestrator
├── dashboard/                  # Six-tab Streamlit analytical terminal
├── models/                     # Feature contract schema (feature_columns.json)
├── scripts/verify_db.py        # Database connectivity & schema verifier
├── tests/                      # Automated unit, API, pipeline & regression tests
├── Dockerfile                  # Non-root production container image
├── docker-compose.yml          # Multi-service local stack
├── render.yaml                 # Render Blueprint deployment spec
├── pyproject.toml              # Project metadata, ruff & pytest configuration
└── requirements.txt            # Python dependencies
```

---

## Author

**Gourab Ghosh** — [github.com/gourab007-ai](https://github.com/gourab007-ai)

---

## License

Provided for educational and portfolio demonstration purposes. Not financial advice.
