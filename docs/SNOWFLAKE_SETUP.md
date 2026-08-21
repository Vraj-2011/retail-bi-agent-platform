# Snowflake Migration Guide

## 1. Sign up (free, no card required)

https://signup.snowflake.com/ -- pick any cloud provider (AWS is fine).
After signup, note down from the account URL:
- **Account identifier** -- e.g. if your URL is
  `https://abc12345.us-east-1.snowflakecomputing.com`, your account
  identifier is `abc12345.us-east-1`
- Your **username** and the **password** you set

## 2. Create the schema

1. Log into Snowflake's web UI (Snowsight).
2. Open a new Worksheet.
3. Paste the entire contents of `etl/snowflake_schema.sql` and run it
   (select all, click Run, or Ctrl+Enter).
4. You should see each `CREATE TABLE` / `CREATE WAREHOUSE` statement
   succeed with a green checkmark.

## 3. Set your credentials locally

```bash
export SNOWFLAKE_ACCOUNT=abc12345.us-east-1     # your actual account identifier
export SNOWFLAKE_USER=your-username
export SNOWFLAKE_PASSWORD=your-password
```
(Windows: use `set` instead of `export`, same as with `GOOGLE_API_KEY`)

**Same security rule as your Gemini key: never paste these into a chat,
commit them to git, or put them in a file that gets pushed. Environment
variables only.**

## 4. Run the migration

```bash
python etl/load_to_snowflake.py
```

**You should see** each table load with a row count, then referential
integrity checks (should all show 0 orphans), ending in "Migration complete."

## 5. Point the SQL tool at Snowflake instead of DuckDB

This is now built. Set one more environment variable alongside your three
Snowflake credentials:

```bash
export WAREHOUSE_BACKEND=snowflake
```
(Windows: `set WAREHOUSE_BACKEND=snowflake`)

With this set, `agent/sql_tool.py` (and therefore the agent and the API)
will query Snowflake live instead of the local DuckDB file. Leave it unset
(or set to `duckdb`) to use the local file as before -- useful for quick
iteration without needing Snowflake credentials every time.

Test it directly:
```bash
python agent/sql_tool.py
```
The output will show `backend: snowflake` in each result if it's working.

Then run the full agent against Snowflake:
```bash
export GOOGLE_API_KEY=your-key-here
export WAREHOUSE_BACKEND=snowflake
export SNOWFLAKE_ACCOUNT=your-account
export SNOWFLAKE_USER=your-username
export SNOWFLAKE_PASSWORD=your-password
python agent/agent.py
```

## 6. Verify in Snowsight

Run this in a Snowflake worksheet to confirm the data is really there:
```sql
SELECT COUNT(*) FROM fact_sales;
SELECT category, SUM(net_amount) FROM fact_sales f
  JOIN dim_product p ON f.product_id = p.product_id
  GROUP BY category
  ORDER BY 2 DESC;
```
