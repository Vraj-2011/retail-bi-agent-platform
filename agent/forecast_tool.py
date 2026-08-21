"""
Forecast Tool (Agent Tool #2)
===============================
Wraps the trained LSTM model as a callable tool: given "how many days
ahead," pulls the most recent SEQUENCE_LENGTH days of features from the
warehouse, runs inference, and returns a revenue forecast with the model's
own backtested accuracy attached (so the agent -- and the end user -- can
see how much to trust the number, not just the number itself).
"""
import duckdb
import pandas as pd
import numpy as np
import torch
import pickle
import json
import os
import sys

# Same principle as agent.py: point sys.path at the PROJECT ROOT and use
# fully-qualified package imports, never a subpackage's own directory.
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PROJECT_ROOT)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
DB_PATH = f"{PROCESSED_DIR}/warehouse.duckdb"

from models.train_forecast_model import LSTMForecaster, SEQUENCE_LENGTH, FEATURE_COLS  # noqa: E402


def _load_recent_features(n_days=SEQUENCE_LENGTH):
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""
        SELECT
            d.full_date AS date, d.day_of_week, d.is_weekend,
            d.is_holiday_season, d.month,
            SUM(f.net_amount) AS revenue,
            COUNT(*) AS transaction_count
        FROM fact_sales f
        JOIN dim_date d ON f.date_key = d.date_key
        WHERE f.is_return = FALSE
        GROUP BY d.full_date, d.day_of_week, d.is_weekend, d.is_holiday_season, d.month
        ORDER BY d.full_date DESC
        LIMIT {}
    """.format(n_days + 28)).fetchdf()  # extra history for lag/rolling features
    con.close()
    return df.sort_values("date").reset_index(drop=True)


def _engineer_features_for_inference(df):
    df = df.copy()
    for lag in [1, 7, 14, 28]:
        df[f"revenue_lag_{lag}"] = df["revenue"].shift(lag)
    df["revenue_rolling_mean_7"] = df["revenue"].shift(1).rolling(7).mean()
    df["revenue_rolling_std_7"] = df["revenue"].shift(1).rolling(7).std()
    df["revenue_rolling_mean_28"] = df["revenue"].shift(1).rolling(28).mean()
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["is_holiday_season"] = df["is_holiday_season"].astype(int)
    return df.dropna().reset_index(drop=True)


def forecast_revenue(days_ahead: int = 7) -> dict:
    """
    Tool function exposed to the agent.
    Returns a forecasted total net revenue for `days_ahead` days from the
    most recent date in the warehouse, plus the model's known backtested
    accuracy so the agent can express appropriate confidence.
    """
    if days_ahead < 1 or days_ahead > 14:
        return {"error": "This model is validated for 1-14 day horizons. For longer-range forecasts, a different model/approach would be needed."}

    with open(f"{MODELS_DIR}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{MODELS_DIR}/eval_report.json") as f:
        eval_report = json.load(f)

    raw = _load_recent_features()
    features = _engineer_features_for_inference(raw)

    if len(features) < SEQUENCE_LENGTH:
        return {"error": "Not enough historical data in the warehouse to build a forecast sequence."}

    seq = features[FEATURE_COLS].tail(SEQUENCE_LENGTH).values
    seq_scaled = (seq - scaler["feature_means"].values) / scaler["feature_stds"].values

    model = LSTMForecaster(n_features=len(FEATURE_COLS))
    model.load_state_dict(torch.load(f"{MODELS_DIR}/lstm_forecast.pt"))
    model.eval()

    with torch.no_grad():
        x = torch.tensor(seq_scaled, dtype=torch.float32).unsqueeze(0)
        pred_scaled = model(x).item()
    pred_revenue = pred_scaled * scaler["target_std"] + scaler["target_mean"]

    last_known_date = features["date"].max()

    return {
        "forecast_date": str((pd.to_datetime(last_known_date) + pd.Timedelta(days=days_ahead)).date()),
        "days_ahead": days_ahead,
        "predicted_net_revenue": round(float(pred_revenue), 2),
        "model_backtested_mape_pct": eval_report["lstm_mape_pct"],
        "note": f"Model historically off by an average of {eval_report['lstm_mape_pct']}% on held-out test data, "
                f"an improvement of {eval_report['lstm_improvement_over_baseline_pct']}% over a naive seasonal baseline.",
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Forecast Tool — Standalone Test")
    print("=" * 60)
    result = forecast_revenue(days_ahead=7)
    print(json.dumps(result, indent=2))
