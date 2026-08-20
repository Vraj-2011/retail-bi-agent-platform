"""
Data Cleaning Module
=====================
Cleans the raw sales_transactions.csv, resolving each data quality issue
with an explicit, documented business rule (not silent dropping).

Produces:
  - data/processed/sales_transactions_clean.csv
  - data/processed/data_quality_report.json  (interview-ready artifact:
    shows exactly what was found and how it was handled)

Run: python etl/clean.py
"""
import pandas as pd
import numpy as np
import json
import os

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_raw():
    return pd.read_csv(f"{RAW_DIR}/sales_transactions.csv")


def clean_sales(df, products_df):
    report = {}
    df = df.copy()
    n_start = len(df)
    report["rows_ingested"] = n_start

    # --- 1. Parse mixed date formats (YYYY-MM-DD and MM/DD/YYYY both present) ---
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], format="mixed", errors="coerce")
    unparsed_dates = df["transaction_date"].isna().sum()
    report["unparseable_dates_dropped"] = int(unparsed_dates)
    df = df.dropna(subset=["transaction_date"])

    # --- 2. Deduplicate on transaction_id (POS sync duplication) ---
    n_before_dedupe = len(df)
    df = df.drop_duplicates(subset=["transaction_id"], keep="first")
    report["duplicate_rows_removed"] = int(n_before_dedupe - len(df))

    # --- 3. Standardize payment_method casing/values ---
    df["payment_method"] = df["payment_method"].str.strip().str.title()
    df["payment_method"] = df["payment_method"].replace({"Debit": "Debit Card"})
    report["payment_method_values_after_cleaning"] = df["payment_method"].value_counts().to_dict()

    # --- 4. Handle null unit_price: impute from product catalog (business rule:
    #     price should never be null - system glitch - use catalog price of record) ---
    price_lookup = products_df.set_index("product_id")["unit_price"].to_dict()
    null_price_mask = df["unit_price"].isna()
    report["null_unit_price_imputed_from_catalog"] = int(null_price_mask.sum())
    df.loc[null_price_mask, "unit_price"] = df.loc[null_price_mask, "product_id"].map(price_lookup)

    # --- 5. Handle negative quantities: business rule = these represent RETURNS,
    #     not errors. Flag them explicitly rather than dropping real business events. ---
    df["is_return"] = df["quantity"] < 0
    report["returns_flagged"] = int(df["is_return"].sum())
    df["quantity"] = df["quantity"].abs()

    # --- 6. Handle extreme outliers (qty > 500): flagged as likely data-entry
    #     errors (e.g. keypad stuck). Business rule: cap at a documented threshold
    #     rather than silently drop revenue-bearing rows. ---
    OUTLIER_THRESHOLD = 50  # no single retail transaction realistically exceeds this
    outlier_mask = df["quantity"] > OUTLIER_THRESHOLD
    report["quantity_outliers_capped"] = int(outlier_mask.sum())
    report["outlier_threshold_used"] = OUTLIER_THRESHOLD
    df.loc[outlier_mask, "quantity"] = OUTLIER_THRESHOLD

    # --- 7. Handle null customer_id: legitimate business case (guest checkout),
    #     NOT an error. Assign to a placeholder "Guest" customer key (-1),
    #     a standard dimensional-modeling technique rather than dropping rows. ---
    guest_mask = df["customer_id"].isna()
    report["guest_checkouts_assigned_placeholder_key"] = int(guest_mask.sum())
    df["customer_id"] = df["customer_id"].fillna(-1).astype(int)

    # --- 8. Derived measures for the fact table ---
    df["gross_amount"] = (df["unit_price"] * df["quantity"]).round(2)
    df["discount_amount"] = (df["gross_amount"] * df["discount_pct"]).round(2)
    df["net_amount"] = (df["gross_amount"] - df["discount_amount"]).round(2)

    report["rows_after_cleaning"] = len(df)
    report["rows_removed_total"] = int(n_start - len(df))
    report["pct_rows_removed"] = round((n_start - len(df)) / n_start * 100, 3)

    return df, report


if __name__ == "__main__":
    print("=" * 60)
    print("RETAIL BI + AGENT PLATFORM — Data Cleaning")
    print("=" * 60)

    sales_raw = load_raw()
    products_df = pd.read_csv(f"{RAW_DIR}/products.csv")

    clean_df, report = clean_sales(sales_raw, products_df)

    clean_df.to_csv(f"{PROCESSED_DIR}/sales_transactions_clean.csv", index=False)
    with open(f"{PROCESSED_DIR}/data_quality_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(json.dumps(report, indent=2, default=str))
    print(f"\nClean data written to {PROCESSED_DIR}/sales_transactions_clean.csv")
    print(f"Data quality report written to {PROCESSED_DIR}/data_quality_report.json")
