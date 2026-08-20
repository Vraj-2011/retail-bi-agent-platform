"""
API + Tool Test Suite
========================
Real automated tests, not smoke tests -- covers success paths, security
rejections, and input validation for both the tools and the API layer.

Run: pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from api.main import app
from agent.sql_tool import run_sql_query, is_safe_query
from agent.forecast_tool import forecast_revenue


@pytest.fixture
def client():
    return TestClient(app)


# -----------------------------
# SQL Tool tests
# -----------------------------
class TestSQLTool:
    def test_valid_select_query_returns_data(self):
        result = run_sql_query("SELECT COUNT(*) as n FROM dim_store")
        assert "error" not in result
        assert result["row_count"] == 1
        assert result["rows"][0]["n"] == 25

    def test_blocks_drop_statement(self):
        safe, reason = is_safe_query("DROP TABLE fact_sales")
        assert not safe
        assert "SELECT" in reason

    def test_blocks_delete_statement(self):
        safe, reason = is_safe_query("DELETE FROM fact_sales WHERE store_id = 1")
        assert not safe

    def test_blocks_multi_statement_injection(self):
        result = run_sql_query("SELECT 1; DROP TABLE fact_sales;")
        assert "error" in result

    def test_enforces_row_limit_on_unbounded_query(self):
        result = run_sql_query("SELECT * FROM fact_sales")
        assert result["row_count"] <= 200  # MAX_ROWS


# -----------------------------
# Forecast Tool tests
# -----------------------------
class TestForecastTool:
    def test_valid_forecast_returns_prediction(self):
        result = forecast_revenue(days_ahead=7)
        assert "error" not in result
        assert result["predicted_net_revenue"] > 0
        assert "model_backtested_mape_pct" in result

    def test_rejects_horizon_too_far_out(self):
        result = forecast_revenue(days_ahead=30)
        assert "error" in result

    def test_rejects_zero_or_negative_horizon(self):
        result = forecast_revenue(days_ahead=0)
        assert "error" in result


# -----------------------------
# API endpoint tests
# -----------------------------
class TestAPI:
    def test_health_check(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}

    def test_query_endpoint_success(self, client):
        r = client.post("/query", json={"sql": "SELECT COUNT(*) as n FROM dim_product"})
        assert r.status_code == 200
        assert r.json()["rows"][0]["n"] == 200

    def test_query_endpoint_rejects_destructive_sql(self, client):
        r = client.post("/query", json={"sql": "DROP TABLE fact_sales"})
        assert r.status_code == 400

    def test_forecast_endpoint_success(self, client):
        r = client.post("/forecast", json={"days_ahead": 3})
        assert r.status_code == 200
        assert "predicted_net_revenue" in r.json()

    def test_forecast_endpoint_validates_input_range(self, client):
        r = client.post("/forecast", json={"days_ahead": 999})
        assert r.status_code == 422  # Pydantic validation error, not a 500

    def test_forecast_endpoint_default_horizon(self, client):
        r = client.post("/forecast", json={})
        assert r.status_code == 200
        assert r.json()["days_ahead"] == 7  # default from Field(7, ...)
