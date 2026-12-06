import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "shop.db"

QUERIES = {
    "1. Top 10 sellers (units)": """
        SELECT p.product_name, SUM(s.quantity) AS units_sold
        FROM sales s JOIN products p ON p.product_id = s.product_id
        GROUP BY p.product_name ORDER BY units_sold DESC LIMIT 10
    """,
    "2. 10 slowest movers (units)": """
        SELECT p.product_name, SUM(s.quantity) AS units_sold
        FROM sales s JOIN products p ON p.product_id = s.product_id
        GROUP BY p.product_name ORDER BY units_sold ASC LIMIT 10
    """,
    "3. Sales by weekday": """
        SELECT CASE strftime('%w', sale_date)
                 WHEN '0' THEN 'Sunday'   WHEN '1' THEN 'Monday'
                 WHEN '2' THEN 'Tuesday'  WHEN '3' THEN 'Wednesday'
                 WHEN '4' THEN 'Thursday' WHEN '5' THEN 'Friday'
                 ELSE 'Saturday' END AS weekday,
               ROUND(SUM(revenue), 2) AS revenue,
               ROUND(SUM(revenue) / COUNT(DISTINCT sale_date), 2) AS avg_per_day
        FROM sales GROUP BY strftime('%w', sale_date)
        ORDER BY CASE strftime('%w', sale_date) WHEN '0' THEN 7 ELSE CAST(strftime('%w', sale_date) AS INTEGER) END
    """,
    "4. Sales by month": """
        SELECT strftime('%Y-%m', sale_date) AS month,
               SUM(quantity) AS units, ROUND(SUM(revenue), 2) AS revenue
        FROM sales GROUP BY month ORDER BY month
    """,
    "5. Revenue and profit per product": """
        SELECT p.product_name, ROUND(SUM(s.revenue), 2) AS revenue,
               ROUND(SUM(s.revenue - s.quantity * p.unit_cost), 2) AS profit
        FROM sales s JOIN products p ON p.product_id = s.product_id
        GROUP BY p.product_name ORDER BY revenue DESC
    """,
}


def run(name, con):
    return pd.read_sql_query(QUERIES[name], con)


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    with sqlite3.connect(DB_PATH) as con:
        for name in QUERIES:
            print("\n" + name)
            print(run(name, con).head(15).to_string(index=False))