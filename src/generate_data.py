import random
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# name, category, price, cost, shelf_life_days, reorder_level, lead_time_days, base_daily_demand
PRODUCTS = [
    ("Rice 2kg", "Staples", 3.50, 2.60, 365, 20, 3, 6),
    ("Maize meal 5kg", "Staples", 4.00, 3.00, 180, 25, 3, 9),
    ("Cooking oil 1L", "Staples", 2.80, 2.10, 365, 20, 3, 7),
    ("Sugar 1kg", "Staples", 1.60, 1.20, 365, 25, 3, 8),
    ("Salt 1kg", "Staples", 0.60, 0.40, 730, 15, 3, 4),
    ("Flour 2kg", "Staples", 2.20, 1.65, 180, 15, 3, 5),
    ("Pasta 500g", "Staples", 1.30, 0.95, 365, 15, 3, 5),
    ("Milk 1L", "Dairy and bakery", 1.50, 1.10, 7, 20, 2, 12),
    ("Eggs tray of 30", "Dairy and bakery", 4.50, 3.50, 21, 10, 2, 5),
    ("Butter 250g", "Dairy and bakery", 2.40, 1.80, 60, 8, 3, 3),
    ("Yoghurt 500ml", "Dairy and bakery", 1.80, 1.30, 14, 12, 2, 5),
    ("Bread loaf", "Dairy and bakery", 1.20, 0.80, 3, 30, 1, 25),
    ("Bottled water", "Drinks", 0.50, 0.30, 365, 40, 2, 20),
    ("Soft drink 2L", "Drinks", 2.00, 1.40, 180, 25, 2, 10),
    ("Orange juice 1L", "Drinks", 2.20, 1.60, 90, 10, 2, 4),
    ("Tea bags", "Drinks", 2.50, 1.80, 365, 10, 3, 3),
    ("Instant coffee", "Drinks", 3.80, 2.90, 365, 6, 3, 2),
    ("Tomatoes 1kg", "Fresh", 1.40, 0.90, 5, 20, 1, 14),
    ("Onions 1kg", "Fresh", 1.10, 0.70, 21, 20, 1, 10),
    ("Potatoes 1kg", "Fresh", 1.30, 0.85, 21, 20, 1, 9),
    ("Bananas 1kg", "Fresh", 1.50, 1.00, 5, 12, 1, 7),
    ("Chicken 1kg", "Fresh", 5.50, 4.30, 4, 10, 1, 8),
    ("Biscuits", "Snacks", 1.00, 0.65, 180, 20, 3, 8),
    ("Crisps", "Snacks", 0.90, 0.55, 120, 20, 3, 8),
    ("Laundry bar soap", "Household", 0.80, 0.50, 730, 20, 3, 6),
    ("Washing powder 1kg", "Household", 3.20, 2.40, 730, 10, 3, 4),
    ("Dish liquid", "Household", 2.10, 1.50, 730, 8, 3, 3),
    ("Toilet paper 4-pack", "Household", 2.60, 1.90, 730, 12, 3, 5),
    ("Toothpaste", "Household", 1.90, 1.30, 730, 8, 3, 3),
    ("Bath soap", "Household", 0.90, 0.55, 730, 15, 3, 5),
]

# 1. Products table
products = pd.DataFrame(
    [
        {
            "product_id": f"P{i+1:03d}",
            "product_name": p[0],
            "category": p[1],
            "selling_price": p[2],
            "unit_cost": p[3],
            "shelf_life_days": p[4],
            "reorder_level": p[5],
            "lead_time_days": p[6],
        }
        for i, p in enumerate(PRODUCTS)
    ]
)
products.to_csv(DATA_DIR / "products.csv", index=False)

# 2. Daily sales
start = date(2025, 12, 1)
end = date(2026, 11, 30)

# Patterns (change these numbers freely)
WEEKDAY_FACTOR = {0: 0.85, 1: 0.85, 2: 0.90, 3: 0.95, 4: 1.20, 5: 1.45, 6: 1.25}  # Mon..Sun
MONTH_FACTOR = {12: 1.35, 1: 0.90, 2: 0.95, 3: 1.00, 4: 1.00, 5: 1.00,
                6: 0.95, 7: 0.95, 8: 1.00, 9: 1.00, 10: 1.00, 11: 1.05}

def payday_factor(d):
    # Spike at month end and the first two days of the month
    last_day = (d.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    if d.day >= last_day.day - 1 or d.day <= 2:
        return 1.35
    return 1.0

# A few stockout windows: product index -> list of (start, end) dates with zero sales
STOCKOUTS = {
    11: [(date(2026, 3, 10), date(2026, 3, 12))],   # Bread loaf
    7:  [(date(2026, 6, 18), date(2026, 6, 20))],   # Milk 1L
    2:  [(date(2026, 9, 5), date(2026, 9, 9))],     # Cooking oil 1L
    17: [(date(2026, 1, 14), date(2026, 1, 15))],   # Tomatoes 1kg
}

def in_stockout(idx, d):
    return any(a <= d <= b for a, b in STOCKOUTS.get(idx, []))

HOUR_WEIGHTS = {7: 3, 8: 5, 9: 6, 10: 6, 11: 7, 12: 9, 13: 8, 14: 6,
                15: 6, 16: 8, 17: 10, 18: 9, 19: 6, 20: 3}
hours = list(HOUR_WEIGHTS.keys())
hour_probs = np.array(list(HOUR_WEIGHTS.values()), dtype=float)
hour_probs /= hour_probs.sum()

PAYMENTS = ["Cash", "Mobile money", "Card"]
PAYMENT_PROBS = [0.55, 0.30, 0.15]

rows = []
transaction_counter = 0
current_day = start
while current_day <= end:
    day_factor = (
        WEEKDAY_FACTOR[current_day.weekday()]
        * MONTH_FACTOR[current_day.month]
        * payday_factor(current_day)
    )
    for idx, p in enumerate(PRODUCTS):
        name, category, price, cost, shelf, reorder, lead, base = p
        if in_stockout(idx, current_day):
            continue
        expected = base * day_factor
        # December boost on a few items
        if current_day.month == 12 and name in ("Soft drink 2L", "Chicken 1kg", "Cooking oil 1L", "Sugar 1kg", "Flour 2kg"):
            expected *= 1.3
        qty_total = np.random.poisson(expected)
        # Split the day's quantity into separate customer purchases with timestamps
        remaining = qty_total
        while remaining > 0:
            qty = min(remaining, random.choice([1, 1, 1, 2, 2, 3]))
            remaining -= qty
            transaction_counter += 1
            hour = int(np.random.choice(hours, p=hour_probs))
            ts = datetime(current_day.year, current_day.month, current_day.day,
                          hour, random.randint(0, 59), random.randint(0, 59))
            promo = random.random() < 0.05
            discount = round(price * 0.10, 2) if promo else 0.0
            rows.append({
                "transaction_id": f"T{transaction_counter:06d}",
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "date": current_day.strftime("%Y-%m-%d"),
                "product_name": name,
                "quantity": qty,
                "unit_price": price,
                "discount": discount,
                "promo_flag": int(promo),
                "payment_method": np.random.choice(PAYMENTS, p=PAYMENT_PROBS),
            })
    current_day += timedelta(days=1)

sales = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
sales.to_csv(DATA_DIR / "sales_raw.csv", index=False)

print("Products:", len(products))
print("Sales rows:", len(sales))
print("Date range:", sales["date"].min(), "to", sales["date"].max())
print("Total revenue (USD):", round((sales["quantity"] * (sales["unit_price"] - sales["discount"])).sum(), 2))