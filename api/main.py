"""
FastAPI Backend
=================
Exposes the Business Operations AI Agent as a web API, plus direct
endpoints for the underlying tools (useful for the Power BI dashboard
and for testing without needing an LLM call).

Run: uvicorn api.main:app --reload --port 8000
Docs (auto-generated): http://localhost:8000/docs
"""
import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Point at the PROJECT ROOT and use fully-qualified package imports --
# see the detailed comment in agent/agent.py for why inserting a
# subpackage's own directory (e.g. "agent/") onto sys.path is a trap here.
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PROJECT_ROOT)
from agent.sql_tool import run_sql_query  # noqa: E402
from agent.forecast_tool import forecast_revenue  # noqa: E402

app = FastAPI(
    title="Retail BI + Agent Platform API",
    description="Query the retail data warehouse, get revenue forecasts, "
                 "or ask the AI agent a natural-language business question.",
    version="1.0.0",
)


# -----------------------------
# Request/response schemas (Pydantic -- validates input automatically)
# -----------------------------
class SQLQueryRequest(BaseModel):
    sql: str = Field(..., description="A read-only SELECT query against the warehouse")


class ForecastRequest(BaseModel):
    days_ahead: int = Field(7, ge=1, le=14, description="How many days ahead to forecast (1-14)")


class ChatRequest(BaseModel):
    question: str = Field(..., description="A natural-language business question")
    provider: str = Field("gemini", description="'gemini' (free) or 'openai' (paid)")


class ChatResponse(BaseModel):
    question: str
    answer: str


# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health_check():
    """Basic liveness check -- also useful for CI/CD and deployment health probes."""
    return {"status": "ok"}


@app.post("/query")
def query_warehouse_endpoint(request: SQLQueryRequest):
    """Run a read-only SQL query against the warehouse directly (no LLM needed)."""
    result = run_sql_query(request.sql)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/forecast")
def forecast_endpoint(request: ForecastRequest):
    """Get a revenue forecast directly from the trained model (no LLM needed)."""
    result = forecast_revenue(days_ahead=request.days_ahead)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    """
    Ask the AI agent a natural-language question. The agent decides which
    tool(s) to call. Requires GOOGLE_API_KEY or OPENAI_API_KEY to be set
    in the environment.
    """
    from agent.agent import ask  # imported lazily so /health and /query work even without an API key set

    try:
        answer = ask(request.question, provider=request.provider, verbose=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    return ChatResponse(question=request.question, answer=answer)


# Mount the minimal web UI so it's served at http://localhost:8000/ui/
app.mount("/ui", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="ui")
