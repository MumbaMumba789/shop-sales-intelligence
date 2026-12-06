import random
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(7)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
sales = pd.read_csv(DATA_DIR / "sales_raw.csv", dtype=object)

TYPOS = {
    "Bread loaf": ["Bred loaf", "bread loaf", "BREAD LOAF"],
    "Milk 1L": ["Milk 1l", "milk"],
    "Cooking oil 1L": ["Cooking oil", "Cookin oil 1L", "Oil 1L"],
    "Maize meal 5kg": ["Mealie meal 5kg", "Maizemeal 5kg"],
    "Sugar 1kg": ["Suger 1kg", "sugar 1kg"],
    "Eggs tray of 30": ["Eggs tray", "Egs tray of 30"],
    "Tomatoes 1kg": ["Tomatos 1kg", "Tomato 1kg"],
    "Bottled water": ["Water 500ml", "Bottld water"],
    "Soft drink 2L": ["Softdrink 2L", "Soft drink 2l"],
    "Washing powder 1kg": ["Washing powder", "Wash powder 1kg"],
    "Toilet paper 4-pack": ["Toilet paper", "Toilet paper 4pk"],
}

# 1. Misspelled product names (about 4% of rows)
for i in sales.sample(frac=0.04, random_state=1).index:
    name = sales.at[i, "product_name"]
    if name in TYPOS:
        sales.at[i, "product_name"] = random.choice(TYPOS[name])

# 2. Missing prices, quantities and payment methods
sales.loc[sales.sample(frac=0.025, random_state=2).index, "unit_price"] = np.nan
sales.loc[sales.sample(frac=0.003, random_state=3).index, "quantity"] = np.nan
sales.loc[sales.sample(frac=0.05, random_state=4).index, "payment_method"] = np.nan

# 3. Prices typed with a dollar sign
for i in sales.sample(frac=0.01, random_state=5).index:
    v = sales.at[i, "unit_price"]
    if pd.notna(v):
        sales.at[i, "unit_price"] = f"${float(v):.2f}"

# 4. Dates written in different formats
for i in sales.sample(frac=0.01, random_state=6).index:
    d = pd.to_datetime(sales.at[i, "date"])
    sales.at[i, "date"] = d.strftime(random.choice(["%d/%m/%Y", "%d-%b-%Y"]))

# 5. Impossible quantities (negatives and huge numbers)
bad = random.sample(list(sales.index), 15)
for i in bad[:8]:
    sales.at[i, "quantity"] = str(-random.choice([1, 2]))
for i in bad[8:]:
    sales.at[i, "quantity"] = str(random.choice([100, 250, 500]))

# 6. Duplicate lines
dups = sales.sample(frac=0.01, random_state=7)
sales = (
    pd.concat([sales, dups])
    .sort_values("timestamp", kind="stable")
    .reset_index(drop=True)
)

sales.to_csv(DATA_DIR / "sales_messy.csv", index=False)

print("Rows:", len(sales))
print("Missing values per column:")
print(sales.isna().sum())