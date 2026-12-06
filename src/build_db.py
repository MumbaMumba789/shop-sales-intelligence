import sqlite3
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "shop.db"

SCHEMA = """
DROP TABLE IF EXISTS daily_summary;
DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS products;

CREATE TABLE products (
    product_id      TEXT PRIMARY KEY,
    product_name    TEXT NOT NULL UNIQUE,
    category        TEXT,
    selling_price   REAL,
    unit_cost       REAL,
    shelf_life_days INTEGER,
    reorder_level   INTEGER,
    lead_time_days  INTEGER
);

CREATE TABLE sales (
    sale_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT,
    sale_date      TEXT NOT NULL,
    sold_at        TEXT,
    product_id     TEXT NOT NULL REFERENCES products(product_id),
    quantity       INTEGER NOT NULL,
    unit_price     REAL NOT NULL,
    discount       REAL DEFAULT 0,
    revenue        REAL NOT NULL,
    payment_method TEXT
);

CREATE TABLE daily_summary (
    sale_date  TEXT NOT NULL,
    product_id TEXT NOT NULL REFERENCES products(product_id),
    units_sold INTEGER NOT NULL,
    revenue    REAL NOT NULL,
    PRIMARY KEY (sale_date, product_id)
);

CREATE INDEX idx_sales_date ON sales(sale_date);
CREATE INDEX idx_sales_product ON sales(product_id);
"""


def build_database(clean, products, db_path=DB_PATH):
    clean = clean.copy()
    id_lookup = products.set_index("product_name")["product_id"]
    clean["product_id"] = clean["product_name"].map(id_lookup)
    clean = clean.dropna(subset=["product_id"])

    discount = pd.to_numeric(clean.get("discount", 0), errors="coerce").fillna(0)
    clean["discount"] = discount
    clean["revenue"] = (clean["quantity"] * (clean["unit_price"] - discount)).round(2)
    clean["sale_date"] = pd.to_datetime(clean["date"]).dt.strftime("%Y-%m-%d")
    clean["sold_at"] = (pd.to_datetime(clean["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
                        if "timestamp" in clean.columns else None)
    if "payment_method" not in clean.columns:
        clean["payment_method"] = "Unknown"

    sales_cols = ["transaction_id", "sale_date", "sold_at", "product_id", "quantity",
                  "unit_price", "discount", "revenue", "payment_method"]
    if "transaction_id" not in clean.columns:
        clean["transaction_id"] = None

    with sqlite3.connect(db_path) as con:
        con.executescript(SCHEMA)
        products.to_sql("products", con, if_exists="append", index=False)
        clean[sales_cols].to_sql("sales", con, if_exists="append", index=False)
        con.execute("""
            INSERT INTO daily_summary (sale_date, product_id, units_sold, revenue)
            SELECT sale_date, product_id, SUM(quantity), ROUND(SUM(revenue), 2)
            FROM sales GROUP BY sale_date, product_id
        """)
        counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("products", "sales", "daily_summary")}
    return counts


if __name__ == "__main__":
    clean = pd.read_csv(DATA_DIR / "sales_clean.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    counts = build_database(clean, products)
    print("Database built at:", DB_PATH)
    for table, n in counts.items():
        print(f"  {table}: {n} rows")