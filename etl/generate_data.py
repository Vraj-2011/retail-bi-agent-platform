"""
Synthetic Retail Data Generator
================================
Generates realistic retail transaction data with:
- Seasonality (holiday spikes, weekly patterns)
- Multi-year growth trends (so forecasting is meaningful, not trivial)
- Multiple stores, products, categories, customers
- INTENTIONAL data quality issues (nulls, duplicates, inconsistent formats,
  outliers) so the cleaning/ETL story is real, not just "load a clean CSV"

This is Phase 1 of the Retail BI + Agent Platform project.
Run: python etl/generate_data.py
Output: data/raw/*.csv (source-of-truth "dirty" data before cleaning)
"""
import numpy as np
import pandas as pd
from faker import Faker
import random
from datetime import datetime, timedelta
import os

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 1. DIMENSION: STORES
# -----------------------------
REGIONS = ["Ontario", "Quebec", "Alberta", "British Columbia", "Manitoba", "Nova Scotia"]
N_STORES = 25

def generate_stores():
    stores = []
    for i in range(1, N_STORES + 1):
        region = random.choice(REGIONS)
        stores.append({
            "store_id": i,
            "store_name": f"{region} Store #{i}",
            "region": region,
            "city": fake.city(),
            "opened_date": fake.date_between(start_date="-8y", end_date="-2y"),
            "store_size_sqft": random.choice([5000, 8000, 12000, 15000, 20000]),
        })
    return pd.DataFrame(stores)


# -----------------------------
# 2. DIMENSION: PRODUCTS
# -----------------------------
CATEGORIES = {
    "Electronics": ["Headphones", "Smartphone Case", "Charging Cable", "Bluetooth Speaker", "Smart Watch"],
    "Home & Kitchen": ["Coffee Maker", "Blender", "Cookware Set", "Air Fryer", "Toaster"],
    "Apparel": ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Hoodie"],
    "Sporting Goods": ["Yoga Mat", "Dumbbells", "Water Bottle", "Running Shoes", "Bicycle Helmet"],
    "Toys & Games": ["Board Game", "Puzzle", "Action Figure", "Building Blocks", "Remote Control Car"],
}
N_PRODUCTS_PER_TYPE = 8

def generate_products():
    products = []
    pid = 1
    for category, product_types in CATEGORIES.items():
        for ptype in product_types:
            for _ in range(N_PRODUCTS_PER_TYPE):
                base_price = round(random.uniform(8, 250), 2)
                products.append({
                    "product_id": pid,
                    "product_name": f"{ptype} - {fake.color_name()} {random.choice(['Pro', 'Standard', 'Lite', 'Max', 'Classic'])}",
                    "category": category,
                    "sub_type": ptype,
                    "unit_cost": round(base_price * random.uniform(0.4, 0.6), 2),
                    "unit_price": base_price,
                    "supplier": fake.company(),
                })
                pid += 1
    return pd.DataFrame(products)


# -----------------------------
# 3. DIMENSION: CUSTOMERS
# -----------------------------
N_CUSTOMERS = 15000

def generate_customers():
    customers = []
    for i in range(1, N_CUSTOMERS + 1):
        signup_date = fake.date_between(start_date="-5y", end_date="today")
        customers.append({
            "customer_id": i,
            "customer_name": fake.name(),
            "email": fake.email(),
            "signup_date": signup_date,
            "loyalty_tier": random.choices(
                ["Bronze", "Silver", "Gold", "Platinum"],
                weights=[0.5, 0.3, 0.15, 0.05]
            )[0],
            "region": random.choice(REGIONS),
        })
    return pd.DataFrame(customers)


# -----------------------------
# 4. FACT: SALES TRANSACTIONS
# -----------------------------
def seasonality_multiplier(date):
    """Realistic seasonal demand curve: holiday spike, summer dip, weekly pattern."""
    month_mult = {
        1: 0.75, 2: 0.78, 3: 0.85, 4: 0.90, 5: 0.95, 6: 0.92,
        7: 0.88, 8: 0.95, 9: 1.0, 10: 1.05, 11: 1.35, 12: 1.65,
    }[date.month]
    # Weekday effect: weekends busier
    dow_mult = 1.25 if date.weekday() >= 5 else 1.0
    return month_mult * dow_mult


def yoy_growth_multiplier(date, start_year):
    """Gradual year-over-year growth trend so forecasting has a real signal to learn."""
    years_since_start = (date.year - start_year) + (date.month - 1) / 12
    return 1.0 + (0.14 * years_since_start)  # ~14% YoY growth


def generate_sales(stores_df, products_df, customers_df, start_date, end_date, target_rows=1_000_000):
    print(f"Generating ~{target_rows:,} sales transactions from {start_date} to {end_date}...")
    start_year = start_date.year
    total_days = (end_date - start_date).days

    store_ids = stores_df["store_id"].tolist()
    product_ids = products_df["product_id"].tolist()
    product_prices = dict(zip(products_df["product_id"], products_df["unit_price"]))
    customer_ids = customers_df["customer_id"].tolist()

    # Distribute target rows across days according to seasonality, so volume
    # itself carries a learnable signal (not just price).
    daily_weights = []
    dates = [start_date + timedelta(days=d) for d in range(total_days)]
    for d in dates:
        w = seasonality_multiplier(d) * yoy_growth_multiplier(d, start_year)
        daily_weights.append(w)
    daily_weights = np.array(daily_weights)
    daily_counts = (daily_weights / daily_weights.sum() * target_rows).astype(int)

    rows = []
    txn_id = 1
    for date, n in zip(dates, daily_counts):
        for _ in range(n):
            product_id = random.choice(product_ids)
            base_price = product_prices[product_id]
            quantity = random.choices([1, 2, 3, 4, 5], weights=[0.55, 0.25, 0.1, 0.06, 0.04])[0]
            discount_pct = random.choices([0, 0.1, 0.15, 0.2, 0.3], weights=[0.6, 0.15, 0.12, 0.08, 0.05])[0]

            rows.append({
                "transaction_id": txn_id,
                "transaction_date": date.strftime("%Y-%m-%d"),
                "store_id": random.choice(store_ids),
                "product_id": product_id,
                "customer_id": random.choice(customer_ids) if random.random() > 0.08 else None,  # 8% missing (guest checkouts)
                "quantity": quantity,
                "unit_price": base_price,
                "discount_pct": discount_pct,
                "payment_method": random.choice(["Credit Card", "Debit Card", "Cash", "Gift Card", "credit card", "DEBIT"]),
            })
            txn_id += 1

    df = pd.DataFrame(rows)
    print(f"Generated {len(df):,} rows.")
    return df


def inject_data_quality_issues(df):
    """
    Deliberately dirty the data so the ETL/cleaning layer of this project
    is doing real, defensible work (not decorative).
    """
    df = df.copy()
    n = len(df)

    # 1. Duplicate ~0.3% of transactions (common real-world POS sync issue)
    dupe_idx = np.random.choice(df.index, size=int(n * 0.003), replace=False)
    df = pd.concat([df, df.loc[dupe_idx]], ignore_index=True)

    # 2. Null out ~1% of unit_price (system glitch simulation)
    null_price_idx = np.random.choice(df.index, size=int(n * 0.01), replace=False)
    df.loc[null_price_idx, "unit_price"] = np.nan

    # 3. Inject a few extreme outliers in quantity (data entry errors)
    outlier_idx = np.random.choice(df.index, size=int(n * 0.0005), replace=False)
    df.loc[outlier_idx, "quantity"] = np.random.randint(500, 2000, size=len(outlier_idx))

    # 4. Inconsistent date formats in a small subset (simulate legacy system export)
    messy_date_idx = np.random.choice(df.index, size=int(n * 0.005), replace=False)
    for idx in messy_date_idx:
        d = pd.to_datetime(df.loc[idx, "transaction_date"])
        df.loc[idx, "transaction_date"] = d.strftime("%m/%d/%Y")  # different format

    # 5. Negative quantities (return/refund edge cases mixed in incorrectly)
    neg_idx = np.random.choice(df.index, size=int(n * 0.002), replace=False)
    df.loc[neg_idx, "quantity"] = -df.loc[neg_idx, "quantity"].abs()

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("RETAIL BI + AGENT PLATFORM — Synthetic Data Generation")
    print("=" * 60)

    stores_df = generate_stores()
    products_df = generate_products()
    customers_df = generate_customers()

    start_date = datetime(2021, 1, 1)
    end_date = datetime(2025, 12, 31)
    sales_df = generate_sales(stores_df, products_df, customers_df, start_date, end_date, target_rows=1_000_000)
    sales_df = inject_data_quality_issues(sales_df)

    stores_df.to_csv(f"{OUTPUT_DIR}/stores.csv", index=False)
    products_df.to_csv(f"{OUTPUT_DIR}/products.csv", index=False)
    customers_df.to_csv(f"{OUTPUT_DIR}/customers.csv", index=False)
    sales_df.to_csv(f"{OUTPUT_DIR}/sales_transactions.csv", index=False)

    print("\nDone. Files written to data/raw/:")
    print(f"  stores.csv              {len(stores_df):>10,} rows")
    print(f"  products.csv            {len(products_df):>10,} rows")
    print(f"  customers.csv           {len(customers_df):>10,} rows")
    print(f"  sales_transactions.csv  {len(sales_df):>10,} rows  <-- includes intentional data quality issues")
