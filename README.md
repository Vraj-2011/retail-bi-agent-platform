# Retail BI + Agent Platform

**Ask a business question in plain English. Get a real answer, pulled live from a data warehouse, with an AI that decides on its own how to find it.**

> *"What was our revenue in December, broken down by category?"*
> *"What's the revenue forecast for next week, and how confident should I be in that number?"*

This project builds a small but complete data platform end-to-end — from raw, messy transaction data all the way to an AI agent that can query it and reason about it live.

---

## What this actually is

Picture a retail company with ~1 million sales transactions across 25 stores. This project builds everything a data team would build to make that data useful:

1. **A data pipeline** that takes raw, messy transaction data (missing values, duplicates, inconsistent formats — all the real-world problems) and turns it into a clean, well-structured warehouse
2. **A forecasting model** (built with PyTorch) that predicts future revenue, and is honestly evaluated against a simple baseline to prove it's actually better than guessing
3. **An AI agent** that can be asked a question in plain English, and *decides for itself* whether to look up historical data, run the forecasting model, or both — this is a real "agentic AI" system, not just a chatbot with a script
4. **A web API and simple chat interface** so you can actually talk to it

This is meant to demonstrate the full skill set a Data Analyst, Data Engineer, Data Scientist, BI Engineer, AI/ML Engineer, or Business Analyst would use on the job — as one coherent system, not five disconnected exercises.

---

## Architecture

```
Raw transaction data (~1M rows, intentionally messy)
        |
        v
   Cleaning pipeline  -->  data_quality_report.json
        |                  (every issue found + how it was fixed)
        v
Star-schema data warehouse (DuckDB)
   dim_date . dim_store . dim_product . dim_customer  ->  fact_sales
        |
        +--> PyTorch LSTM forecasting model --> eval_report.json
        |    (beats a naive baseline by ~46%)   (real accuracy numbers)
        |
        +--> AI Agent (LangGraph)
                 +-- SQL tool -- queries historical data
                 +-- Forecast tool -- calls the trained model
                          |
                          v
              FastAPI backend + web chat UI
```

---

## What's real vs. what's synthetic -- and why that's not a weakness

The transaction data is synthetically generated, since real retail data at this granularity isn't publicly available. But it's built to behave like real data, not like a clean toy dataset:

- **Real seasonality** -- November/December holiday spikes, weekday vs. weekend patterns, and ~14%/year growth, so the forecasting model has an actual signal to learn from
- **Real messiness, deliberately injected** -- missing values, duplicate records, formatting inconsistencies, and outliers, all documented in `data_quality_report.json` with the exact business rule used to resolve each one

Everything downstream of the data (the cleaning logic, the warehouse, the trained model, the agent) is running against this data exactly the way it would against real data.

---

## Verified results

| Metric | Value |
|---|---|
| Transactions processed | ~1,000,000 |
| Data quality issues found & resolved | ~13,000 (nulls, duplicates, outliers) |
| Forecast accuracy (MAPE) | 6.9% |
| Improvement over naive baseline | 46% |
| Automated test coverage | 14 tests, all passing |

---

## Tech stack

**Data & ETL:** Python, Pandas, SQL, DuckDB
**Machine Learning:** PyTorch (LSTM), evaluation methodology (time-based split, baseline comparison)
**AI / Agents:** LangGraph, LangChain, Google Gemini / OpenAI, RAG, tool-calling
**Backend:** FastAPI, Pydantic
**Testing:** Pytest, Selenium
**DevOps:** Docker, GitHub Actions CI, Azure/cloud deployment

---

## How to run it

### 1. Setup

```bash
git clone <this-repo-url>
cd retail-bi-agent-platform
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build the data pipeline (run in order)

```bash
python etl/generate_data.py
python etl/clean.py
python etl/load_to_warehouse.py
python models/build_forecast_features.py
python models/train_forecast_model.py
```

Each step prints its own results as it runs, so you can watch it working -- row counts, data quality findings, model accuracy.

### 3. Get a free AI API key

Go to **https://aistudio.google.com/apikey**, sign in with a Google account, and create a key. No credit card needed.

```bash
export GOOGLE_API_KEY=your-key-here      # Windows: set GOOGLE_API_KEY=your-key-here
```
### 4. Talk to it

```bash
uvicorn api.main:app --reload --port 8000
```

Open **http://localhost:8000/ui/** in your browser and ask a question. Or, for the interactive API docs, visit **http://localhost:8000/docs**.

### 5. Run the tests

```bash
pytest tests/test_api.py -v
```

Should show 14 tests passing.

---

## Project structure

```
etl/        Data generation, cleaning, warehouse loading
models/     Feature engineering, LSTM training, evaluation
agent/      SQL tool, forecast tool, the LangGraph AI agent
api/        FastAPI backend + web chat UI
tests/      Automated tests (API + Selenium UI tests)
docs/       Deployment guide, Power BI setup guide, verification checklist
```

---

## Honest notes on scope

- The Gemini free tier is limited (~20 requests/day) -- plenty for demoing, but worth knowing if you're testing repeatedly in one day.
- Docker/cloud deployment and Selenium browser tests are written and documented but need to be run in a real environment with Docker/a browser installed -- see `docs/DEPLOYMENT.md` for the full deployment path.
- Two real bugs were found and fixed while building the forecasting model (a scaling mix-up that produced nonsensical error metrics, and a subtler double-scaling bug) -- both caught by refusing to trust suspicious-looking numbers rather than reporting them blindly. Worth mentioning in an interview as an example of real debugging discipline, not something to hide.
