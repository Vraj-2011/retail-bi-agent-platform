"""
Star Schema Warehouse Loader
==============================
Loads cleaned data into a proper dimensional model (star schema):

  dim_date, dim_store, dim_product, dim_customer  -->  fact_sales

Uses DuckDB for local development (free, zero-signup, fast for analytics).
Designed to be trivially portable to Snowflake: see snowflake_target.py
for the same schema targeting a real cloud warehouse.

Run: python etl/load_to_warehouse.py
Output: data/processed/warehouse.duckdb
"""
import duckdb
import pandas as pd
import os

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
DB_PATH = f"{PROCESSED_DIR}/warehouse.duckdb"


def build_dim_date(start_year=2021, end_year=2026):
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    dim_date = pd.DataFrame({
        "date_key": dates.strftime("%Y%m%d").astype(int),
        "full_date": dates,
        "year": dates.year,
        "quarter": dates.quarter,
        "month": dates.month,
        "month_name": dates.strftime("%B"),
        "day_of_month": dates.day,
        "day_of_week": dates.dayofweek,
        "day_name": dates.strftime("%A"),
        "is_weekend": dates.dayofweek >= 5,
        "is_holiday_season": dates.month.isin([11, 12]),
    })
    return dim_date


def build_dim_customer(customers_df):
    dim = customers_df.copy()
    # Standard dimensional-modeling pattern: an explicit "Unknown/Guest" member
    # so fact rows with no customer never produce a broken join.
    guest_row = pd.DataFrame([{
        "customer_id": -1, "customer_name": "Guest / Unknown", "email": None,
        "signup_date": None, "loyalty_tier": "N/A", "region": "N/A",
    }])
    return pd.concat([guest_row, dim], ignore_index=True)


def build_fact_sales(clean_sales_df):
    fact = clean_sales_df.copy()
    fact["date_key"] = pd.to_datetime(fact["transaction_date"]).dt.strftime("%Y%m%d").astype(int)
    fact = fact[[
        "transaction_id", "date_key", "store_id", "product_id", "customer_id",
        "quantity", "unit_price", "discount_pct", "discount_amount",
        "gross_amount", "net_amount", "payment_method", "is_return",
    ]]
    return fact


def load_warehouse():
    print("Loading dimensions and fact table into DuckDB warehouse...")

    stores_df = pd.read_csv(f"{RAW_DIR}/stores.csv")
    products_df = pd.read_csv(f"{RAW_DIR}/products.csv")
    customers_df = pd.read_csv(f"{RAW_DIR}/customers.csv")
    clean_sales_df = pd.read_csv(f"{PROCESSED_DIR}/sales_transactions_clean.csv")

    dim_date = build_dim_date()
    dim_customer = build_dim_customer(customers_df)
    fact_sales = build_fact_sales(clean_sales_df)

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = duckdb.connect(DB_PATH)

    con.execute("CREATE TABLE dim_date AS SELECT * FROM dim_date")
    con.execute("CREATE TABLE dim_store AS SELECT * FROM stores_df")
    con.execute("CREATE TABLE dim_product AS SELECT * FROM products_df")
    con.execute("CREATE TABLE dim_customer AS SELECT * FROM dim_customer")
    con.execute("CREATE TABLE fact_sales AS SELECT * FROM fact_sales")

    # Basic referential sanity checks -- the kind of check a real warehouse load should run
    orphan_products = con.execute("""
        SELECT COUNT(*) FROM fact_sales f
        LEFT JOIN dim_product p ON f.product_id = p.product_id
        WHERE p.product_id IS NULL
    """).fetchone()[0]
    orphan_stores = con.execute("""
        SELECT COUNT(*) FROM fact_sales f
        LEFT JOIN dim_store s ON f.store_id = s.store_id
        WHERE s.store_id IS NULL
    """).fetchone()[0]
    orphan_customers = con.execute("""
        SELECT COUNT(*) FROM fact_sales f
        LEFT JOIN dim_customer c ON f.customer_id = c.customer_id
        WHERE c.customer_id IS NULL
    """).fetchone()[0]

    print(f"Referential integrity check — orphan product keys: {orphan_products}")
    print(f"Referential integrity check — orphan store keys:   {orphan_stores}")
    print(f"Referential integrity check — orphan customer keys: {orphan_customers}")
    assert orphan_products == 0 and orphan_stores == 0 and orphan_customers == 0, \
        "Referential integrity violated -- fix before proceeding"

    counts = con.execute("""
        SELECT 'dim_date' AS table_name, COUNT(*) AS rows FROM dim_date
        UNION ALL SELECT 'dim_store', COUNT(*) FROM dim_store
        UNION ALL SELECT 'dim_product', COUNT(*) FROM dim_product
        UNION ALL SELECT 'dim_customer', COUNT(*) FROM dim_customer
        UNION ALL SELECT 'fact_sales', COUNT(*) FROM fact_sales
    """).fetchdf()
    print("\nWarehouse loaded:")
    print(counts.to_string(index=False))

    con.close()
    print(f"\nWarehouse file: {DB_PATH}")


if __name__ == "__main__":
    print("=" * 60)
    print("RETAIL BI + AGENT PLATFORM — Star Schema Warehouse Load")
    print("=" * 60)
    load_warehouse()
