"""
SQL Query Tool (Agent Tool #1)
================================
Lets the AI agent run READ-ONLY SQL against the warehouse to answer
business questions ("what was revenue last quarter by region?").

Supports TWO backends, controlled by the WAREHOUSE_BACKEND environment
variable:
  "duckdb"    (default) -- the local warehouse.duckdb file
  "snowflake" -- a real Snowflake account (requires SNOWFLAKE_ACCOUNT,
                 SNOWFLAKE_USER, SNOWFLAKE_PASSWORD env vars; see
                 docs/SNOWFLAKE_SETUP.md)

Security notes (worth being able to explain in an interview):
  - Blocks any statement that isn't a SELECT (no DROP/DELETE/UPDATE/INSERT/
    ALTER) via a keyword denylist checked before execution.
  - Enforces a row LIMIT so a runaway or malicious query can't return
    unbounded data back through the agent.
  - Runs against a read-only DuckDB connection (or a standard Snowflake
    connection under whatever role the credentials provide), a second
    independent layer of protection beyond the keyword check.

This is intentionally a simple, explainable guardrail approach rather than
a full SQL parser -- appropriate for a portfolio project, and the kind of
tradeoff worth being able to discuss (a production system would likely
also use a dedicated read-only DB role/user).

A note on cross-backend consistency: Snowflake automatically uppercases
unquoted column identifiers (DATE_KEY, not date_key), while DuckDB
preserves the lowercase names this project defines them with. Without
handling this, the exact same query would return differently-cased column
names depending on which backend is active -- a real, easy-to-miss bug for
anything downstream expecting consistent keys. This is handled centrally
in run_sql_query() by lowercasing every result column name regardless of
backend, so the agent (and the API/tests) never need to know or care which
backend is running underneath.
"""
import duckdb
import pandas as pd
import os
import re

WAREHOUSE_BACKEND = os.environ.get("WAREHOUSE_BACKEND", "duckdb").lower()

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
DB_PATH = f"{PROCESSED_DIR}/warehouse.duckdb"

FORBIDDEN_KEYWORDS = [
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE",
    "ATTACH", "DETACH", "COPY", "PRAGMA", "EXPORT", "IMPORT",
]
MAX_ROWS = 200

WAREHOUSE_SCHEMA_DESCRIPTION = """
Available tables in the warehouse (star schema):

fact_sales (one row per sales transaction line):
  transaction_id, date_key, store_id, product_id, customer_id,
  quantity, unit_price, discount_pct, discount_amount,
  gross_amount, net_amount, payment_method, is_return

dim_date (one row per calendar day):
  date_key, full_date, year, quarter, month, month_name,
  day_of_month, day_of_week, day_name, is_weekend, is_holiday_season

dim_store: store_id, store_name, region, city, opened_date, store_size_sqft

dim_product: product_id, product_name, category, sub_type, unit_cost,
  unit_price, supplier

dim_customer: customer_id, customer_name, email, signup_date,
  loyalty_tier, region  (customer_id = -1 represents guest checkouts)

Join fact_sales.date_key -> dim_date.date_key
Join fact_sales.store_id -> dim_store.store_id
Join fact_sales.product_id -> dim_product.product_id
Join fact_sales.customer_id -> dim_customer.customer_id
"""


def is_safe_query(sql: str) -> tuple[bool, str]:
    sql_upper = sql.upper()
    if not sql_upper.strip().startswith("SELECT") and not sql_upper.strip().startswith("WITH"):
        return False, "Only SELECT (or WITH ... SELECT) statements are permitted."
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", sql_upper):
            return False, f"Query contains forbidden keyword: {kw}"
    if ";" in sql.strip().rstrip(";"):
        return False, "Multiple statements are not permitted."
    return True, ""


def _execute_on_duckdb(sql: str) -> pd.DataFrame:
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def _execute_on_snowflake(sql: str) -> pd.DataFrame:
    import snowflake.connector  # imported lazily -- duckdb-only users
    # shouldn't need this dependency installed at all.

    required = ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD"]
    missing = [v for v in required if not os.environ.get(v)]
    if missing:
        raise RuntimeError(f"Missing Snowflake env vars: {', '.join(missing)}")

    conn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE", "RETAIL_BI_WH"),
        database=os.environ.get("SNOWFLAKE_DATABASE", "RETAIL_BI"),
        schema=os.environ.get("SNOWFLAKE_SCHEMA", "ANALYTICS"),
    )
    try:
        cur = conn.cursor()
        cur.execute(sql)
        return cur.fetch_pandas_all()
    finally:
        conn.close()


def run_sql_query(sql: str) -> dict:
    """
    Tool function exposed to the agent. Returns a dict (not a DataFrame)
    so it serializes cleanly for the LLM to reason over. Backend (DuckDB
    vs Snowflake) is controlled by the WAREHOUSE_BACKEND env var.
    """
    safe, reason = is_safe_query(sql)
    if not safe:
        return {"error": f"Query rejected: {reason}"}

    sql_to_run = sql.strip().rstrip(";")
    if "LIMIT" not in sql_to_run.upper():
        sql_to_run = f"{sql_to_run} LIMIT {MAX_ROWS}"

    try:
        if WAREHOUSE_BACKEND == "snowflake":
            result_df = _execute_on_snowflake(sql_to_run)
        else:
            result_df = _execute_on_duckdb(sql_to_run)
    except Exception as e:
        return {"error": f"Query execution failed: {str(e)}"}

    # Normalize column names to lowercase regardless of backend -- see the
    # module docstring for why this matters (Snowflake uppercases unquoted
    # identifiers; DuckDB doesn't).
    result_df.columns = [c.lower() for c in result_df.columns]

    return {
        "columns": list(result_df.columns),
        "row_count": len(result_df),
        "rows": result_df.to_dict(orient="records"),
        "backend": WAREHOUSE_BACKEND,
    }


if __name__ == "__main__":
    print("=" * 60)
    print(f"SQL Tool — Standalone Test (backend: {WAREHOUSE_BACKEND})")
    print("=" * 60)

    print("\n--- Test 1: valid query ---")
    result = run_sql_query("""
        SELECT p.category, ROUND(SUM(f.net_amount), 2) AS revenue
        FROM fact_sales f
        JOIN dim_product p ON f.product_id = p.product_id
        JOIN dim_date d ON f.date_key = d.date_key
        WHERE d.year = 2025 AND d.month = 12
        GROUP BY p.category
        ORDER BY revenue DESC
    """)
    if "error" in result:
        print(result)
    else:
        print(f"Rows returned: {result['row_count']}")
        for row in result["rows"]:
            print(f"  {row}")

    print("\n--- Test 2: blocked destructive query ---")
    result = run_sql_query("DROP TABLE fact_sales")
    print(result)

    print("\n--- Test 3: blocked multi-statement injection attempt ---")
    result = run_sql_query("SELECT 1; DROP TABLE fact_sales;")
    print(result)
