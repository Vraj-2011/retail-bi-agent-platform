# Power BI Setup Guide

Power BI Desktop is Windows-only and can't be driven from this build
environment -- these instructions are written from documented, current
Power BI capabilities and are meant to be followed on your own machine,
same as the Selenium and cloud-deployment pieces.

## Option A (simplest, recommended to start): Import via Parquet/CSV export

Power BI doesn't have a native DuckDB connector as of writing this, so the
most reliable path is exporting the star schema tables and importing them
directly.

1. Export the warehouse tables:

```bash
python3 -c "
import duckdb
con = duckdb.connect('data/processed/warehouse.duckdb', read_only=True)
for table in ['dim_date', 'dim_store', 'dim_product', 'dim_customer', 'fact_sales']:
    con.execute(f\"COPY {table} TO 'data/processed/{table}.parquet' (FORMAT PARQUET)\")
    print(f'Exported {table}.parquet')
con.close()
"
```

2. In Power BI Desktop: **Get Data -> Parquet** (or CSV if you export that
   way instead) -> select each of the 5 files -> Load.
3. In the **Model** view, Power BI should auto-detect the relationships
   from the shared key columns (`date_key`, `store_id`, `product_id`,
   `customer_id`). Verify each relationship manually -- auto-detect isn't
   always right, and understanding *why* each join exists is exactly the
   kind of thing worth being able to explain in an interview.
4. Build your dashboards from there using the existing skills from your
   other Power BI projects (DAX measures, KPI cards, etc.).

## Option B: Live connection via ODBC (more advanced, closer to a "real" setup)

DuckDB has an official ODBC driver (see https://duckdb.org/docs/api/odbc)
that lets Power BI query the warehouse live instead of on a static export.
This is more involved to set up (installing and configuring the ODBC
driver, setting up a DSN) but means your dashboard reflects the warehouse
without a manual re-export step each time.

## Option C: Once you've set up Snowflake

Several of the job postings you've applied to specifically wanted
Snowflake + Power BI experience together. Power BI has a native,
first-class Snowflake connector: **Get Data -> Snowflake**, enter your
account identifier and warehouse/database/schema, and it connects
directly with no export step needed. If you follow through on setting up
Snowflake as recommended earlier in this project (swap the warehouse
target from DuckDB to Snowflake), this becomes the natural, resume-accurate
way to connect Power BI -- and directly mirrors what those postings
described.

## Suggested KPI dashboard to build (ties directly back to the postings you've applied to)

- **Revenue trend over time** (line chart, by month) -- with the forecast
  from `models/eval_report.json` overlaid as a reference point
- **Revenue by category / region / store** (bar charts)
- **KPI cards**: total revenue, total transactions, average order value,
  return rate
- **YoY growth** (DAX measure using `dim_date.year`)
- A page documenting the data quality issues found and resolved (pulls
  directly from `data/processed/data_quality_report.json`) -- this is an
  unusual, memorable addition that shows data governance thinking, not
  just visualization skill.
