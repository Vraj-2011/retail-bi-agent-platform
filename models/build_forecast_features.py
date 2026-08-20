"""
Forecasting Feature Engineering
=================================
Aggregates the fact_sales table into a daily revenue time series with
engineered features (lags, rolling stats, calendar features), ready for
the PyTorch LSTM forecasting model.

Run: python models/build_forecast_features.py
Output: data/processed/daily_revenue_features.csv
"""
import duckdb
import pandas as pd
import numpy as np
import os

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
DB_PATH = f"{PROCESSED_DIR}/warehouse.duckdb"


def get_daily_revenue():
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""
        SELECT
            d.full_date AS date,
            d.day_of_week,
            d.is_weekend,
            d.is_holiday_season,
            d.month,
            SUM(f.net_amount) AS revenue,
            COUNT(*) AS transaction_count
        FROM fact_sales f
        JOIN dim_date d ON f.date_key = d.date_key
        WHERE f.is_return = FALSE
        GROUP BY d.full_date, d.day_of_week, d.is_weekend, d.is_holiday_season, d.month
        ORDER BY d.full_date
    """).fetchdf()
    con.close()
    return df


def engineer_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Lag features -- what happened recently is the strongest predictor for tomorrow
    for lag in [1, 7, 14, 28]:
        df[f"revenue_lag_{lag}"] = df["revenue"].shift(lag)

    # Rolling statistics -- smooth signal, captures trend
    df["revenue_rolling_mean_7"] = df["revenue"].shift(1).rolling(7).mean()
    df["revenue_rolling_std_7"] = df["revenue"].shift(1).rolling(7).std()
    df["revenue_rolling_mean_28"] = df["revenue"].shift(1).rolling(28).mean()

    # Calendar features as cyclical encodings (better for neural nets than raw integers)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["is_holiday_season"] = df["is_holiday_season"].astype(int)

    # Drop the warm-up rows where lag features are NaN
    df = df.dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("RETAIL BI + AGENT PLATFORM — Forecast Feature Engineering")
    print("=" * 60)

    daily = get_daily_revenue()
    print(f"Raw daily series: {len(daily)} days, {daily['date'].min()} to {daily['date'].max()}")

    features = engineer_features(daily)
    print(f"After feature engineering (lags/rolling drop warm-up rows): {len(features)} days")
    print(f"Feature columns: {list(features.columns)}")

    features.to_csv(f"{PROCESSED_DIR}/daily_revenue_features.csv", index=False)
    print(f"\nWritten to {PROCESSED_DIR}/daily_revenue_features.csv")
