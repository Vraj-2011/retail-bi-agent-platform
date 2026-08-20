"""
PyTorch LSTM Revenue Forecasting Model
=========================================
Forecasts daily net revenue N days ahead using an LSTM over engineered
features (lags, rolling stats, cyclical calendar encodings).

Methodology notes (the kind of thing to be ready to explain in an interview):
  - TIME-BASED train/test split (never random) -- random splitting on time
    series data leaks future information into training and silently inflates
    reported accuracy. This is one of the most common ML mistakes and
    deliberately avoided here.
  - Compared against a SEASONAL NAIVE baseline (predict = value from 7 days
    ago). A model that can't beat this trivial baseline isn't earning its
    complexity.
  - Evaluated with MAE, RMSE, and MAPE -- MAPE specifically because it's
    the metric a business stakeholder actually understands ("forecast is
    off by X% on average").

Run: python models/train_forecast_model.py
Output: models/lstm_forecast.pt, models/scaler.pkl, models/eval_report.json
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
import pickle
import os

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.dirname(__file__)

SEQUENCE_LENGTH = 28   # look back 28 days
FORECAST_HORIZON = 7   # predict 7 days ahead
FEATURE_COLS = [
    "revenue", "transaction_count", "is_weekend", "is_holiday_season",
    "revenue_lag_1", "revenue_lag_7", "revenue_lag_14", "revenue_lag_28",
    "revenue_rolling_mean_7", "revenue_rolling_std_7", "revenue_rolling_mean_28",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
]
TARGET_COL = "revenue"


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_sequences(df, feature_cols, target_col, seq_len, horizon):
    """Sliding-window sequences: seq_len days of features -> revenue `horizon` days later."""
    data = df[feature_cols].values
    target = df[target_col].values
    X, y = [], []
    for i in range(len(df) - seq_len - horizon + 1):
        X.append(data[i:i + seq_len])
        y.append(target[i + seq_len + horizon - 1])
    return np.array(X), np.array(y)


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]  # final hidden state
        return self.fc(last_step).squeeze(-1)


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def seasonal_naive_baseline(df, horizon):
    """Predict revenue = value from `horizon + 7` days before target (same weekday, prior week)."""
    preds = df["revenue"].shift(horizon + 6).values  # aligns to same weekday
    return preds


def train():
    df = pd.read_csv(f"{PROCESSED_DIR}/daily_revenue_features.csv", parse_dates=["date"])

    # --- TIME-BASED split: last 90 days = test, rest = train. Never shuffle. ---
    split_date = df["date"].max() - pd.Timedelta(days=90)
    train_df = df[df["date"] <= split_date].reset_index(drop=True)
    test_df = df[df["date"] > split_date].reset_index(drop=True)
    print(f"Train: {len(train_df)} days ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"Test:  {len(test_df)} days ({test_df['date'].min().date()} to {test_df['date'].max().date()})")

    # --- Scale features using TRAIN stats only (prevents test-set leakage) ---
    feature_means = train_df[FEATURE_COLS].mean()
    feature_stds = train_df[FEATURE_COLS].std()
    target_mean = train_df[TARGET_COL].mean()
    target_std = train_df[TARGET_COL].std()

    def scale(df_):
        df_ = df_.copy()
        df_[FEATURE_COLS] = (df_[FEATURE_COLS] - feature_means) / feature_stds
        return df_

    train_scaled = scale(train_df)
    # Include the tail of train in test input so the first test sequences have full lookback
    combined_for_test = pd.concat([train_df.tail(SEQUENCE_LENGTH + FORECAST_HORIZON), test_df]).reset_index(drop=True)
    test_scaled = scale(combined_for_test)

    # X_train features come from the SCALED frame; y_train (target) must be
    # pulled from the ORIGINAL unscaled frame and scaled exactly once here --
    # 'revenue' appears in both FEATURE_COLS (as an autoregressive input) and
    # as TARGET_COL, so extracting the target from the already-scaled frame
    # would double-scale it. This is a real, easy-to-make time series bug.
    X_train, _ = make_sequences(train_scaled, FEATURE_COLS, TARGET_COL, SEQUENCE_LENGTH, FORECAST_HORIZON)
    _, y_train = make_sequences(train_df, FEATURE_COLS, TARGET_COL, SEQUENCE_LENGTH, FORECAST_HORIZON)
    y_train_scaled = (y_train - target_mean) / target_std

    # X_test features come from the SCALED frame (model expects scaled inputs),
    # but y_test (ground truth for evaluation) must come from the ORIGINAL
    # unscaled frame -- comparing predictions against real revenue units.
    X_test, _ = make_sequences(test_scaled, FEATURE_COLS, TARGET_COL, SEQUENCE_LENGTH, FORECAST_HORIZON)
    _, y_test = make_sequences(combined_for_test, FEATURE_COLS, TARGET_COL, SEQUENCE_LENGTH, FORECAST_HORIZON)

    print(f"Training sequences: {X_train.shape}, Test sequences: {X_test.shape}")

    train_ds = TimeSeriesDataset(X_train, y_train_scaled)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = LSTMForecaster(n_features=len(FEATURE_COLS))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    print("\nTraining LSTM...")
    n_epochs = 60
    best_loss = float("inf")
    patience, patience_counter = 10, 0

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(train_ds)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            torch.save(model.state_dict(), f"{MODELS_DIR}/lstm_forecast.pt")
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"  Epoch {epoch:3d} | Train MSE (scaled): {epoch_loss:.4f}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # --- Evaluate on held-out test set (original revenue units) ---
    model.load_state_dict(torch.load(f"{MODELS_DIR}/lstm_forecast.pt"))
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        pred_scaled = model(X_test_t).numpy()
        pred_revenue = pred_scaled * target_std + target_mean

    mae = np.mean(np.abs(y_test - pred_revenue))
    rmse = np.sqrt(np.mean((y_test - pred_revenue) ** 2))
    mape_val = mape(y_test, pred_revenue)

    # --- Baseline comparison ---
    baseline_preds = seasonal_naive_baseline(combined_for_test, FORECAST_HORIZON)
    baseline_preds = baseline_preds[SEQUENCE_LENGTH + FORECAST_HORIZON - 1:]
    baseline_preds = baseline_preds[:len(y_test)]
    valid = ~np.isnan(baseline_preds)
    baseline_mae = np.mean(np.abs(y_test[valid] - baseline_preds[valid]))
    baseline_rmse = np.sqrt(np.mean((y_test[valid] - baseline_preds[valid]) ** 2))
    baseline_mape = mape(y_test[valid], baseline_preds[valid])

    report = {
        "model": "LSTM (2-layer, 64 hidden units)",
        "sequence_length_days": SEQUENCE_LENGTH,
        "forecast_horizon_days": FORECAST_HORIZON,
        "train_days": len(train_df),
        "test_days": len(test_df),
        "lstm_mae": round(float(mae), 2),
        "lstm_rmse": round(float(rmse), 2),
        "lstm_mape_pct": round(float(mape_val), 2),
        "baseline_seasonal_naive_mae": round(float(baseline_mae), 2),
        "baseline_seasonal_naive_rmse": round(float(baseline_rmse), 2),
        "baseline_seasonal_naive_mape_pct": round(float(baseline_mape), 2),
        "lstm_improvement_over_baseline_pct": round(
            (1 - mae / baseline_mae) * 100, 2
        ),
    }

    with open(f"{MODELS_DIR}/eval_report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(f"{MODELS_DIR}/scaler.pkl", "wb") as f:
        pickle.dump({
            "feature_means": feature_means, "feature_stds": feature_stds,
            "target_mean": target_mean, "target_std": target_std,
            "feature_cols": FEATURE_COLS,
        }, f)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(json.dumps(report, indent=2))

    return report


if __name__ == "__main__":
    print("=" * 60)
    print("RETAIL BI + AGENT PLATFORM — LSTM Forecast Model Training")
    print("=" * 60)
    train()
