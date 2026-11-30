# 📊 Market Research Intelligence Platform (v2.0)

A production-grade, multi-agent market research platform powered by **React 19 + TypeScript + Tailwind CSS v4 + Recharts**, a **FastAPI** SSE streaming backend, **LangGraph**, **OpenAI**, and **SQLite**.

---

## Architecture Overview

```
React 19 SPA (frontend/src)  ──SSE / REST──►  FastAPI Server (api.py)
   ├── Recharts Interactive Dashboards             │
   ├── 8-Tab Executive Workspace                   ▼
   ├── Live SSE Agent Pipeline Tracker       LangGraph Supervisor (supervisor.py)
   └── Follow-up Chat & Compare Mode            ├── competitive_analysis_agent
                                                ├── market_trends_agent
                                                ├── consumer_insights_agent
                                                ├── market_sizing_agent
                                                └── strategy_gtm_agent
                                                   │
                                                   ▼
                                             SQLite History & TTL Cache (storage.py)
                                             Multi-Format Exporters (MD, HTML, PDF, CSV, JSON)
```

## Key Features

- **Modern React 19 UI (`frontend/`)**:
  - Real-time Server-Sent Events (SSE) progress feed showing agent transitions as they happen
  - Executive KPI strip + 8 interactive tabs (Overview, Market Sizing, Competitive & 2×2 SWOT + Porter's Five Forces Radar, Consumer Sentiment & Trends, Go-To-Market Roadmap & Risk Matrix, Full Markdown Report, Sources & Telemetry, Follow-Up Analyst Chat)
  - Side-by-side report comparison and searchable/starrable SQLite history
- **5 Configurable Specialist Agents**: Toggle individual specialists per run; depth, model (`gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini`, `o3-mini`), location, industry, business stage, and currency dynamically configure the LangGraph supervisor.
- **Resilient Live Data Integrations**: Yahoo Finance, Google Maps Places, NewsAPI, SerpAPI, Google News RSS, DuckDuckGo, and Wikipedia with explicit **Live API vs AI Synthesis** provenance badges.
- **5-Format Export Center**: Download reports as `.md`, `.html`, `.pdf`, `.csv`, or `.json`.

---

## Quickstart

### 1. Environment Setup

```powershell
# Python 3.13 virtual environment
.\.venv\Scripts\activate
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# Build React frontend bundle
cd frontend
npm install
npm run build
cd ..
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate your keys:

```ini
OPENAI_API_KEY=sk-...          # Required (can also be entered in the UI)
NEWS_API_KEY=...               # Optional (falls back to Google News RSS)
SERP_API_KEY=...               # Optional (falls back to DuckDuckGo / RSS)
GOOGLE_MAPS_API_KEY=...        # Optional (for local business & review data)
```

### 3. Run the Production App (React UI + FastAPI)

```powershell
.\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

**Development mode with Vite HMR** (two terminals):
```powershell
# Terminal 1: FastAPI backend
.\.venv\Scripts\uvicorn.exe api:app --reload --port 8000

# Terminal 2: React Vite dev server (proxies /api to :8000)
cd frontend && npm run dev
```

### 4. Alternative Interfaces (CLI & Legacy Streamlit)

```powershell
# CLI
.\.venv\Scripts\python.exe main.py --query "Electric vehicles market in Europe" --out ev_report.pdf

# Legacy Streamlit UI
.\.venv\Scripts\streamlit.exe run app.py
```

### 5. Run Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
