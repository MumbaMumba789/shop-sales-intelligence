import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------
# 1. Column mapper: guess which of the user's columns is which
# ---------------------------------------------------------------
COLUMN_SYNONYMS = {
    "date": ["date", "day", "sale date", "transaction date", "sold on"],
    "product_name": ["product name", "product", "item", "item name", "description", "goods"],
    "quantity": ["quantity", "qty", "units", "units sold", "number sold"],
    "unit_price": ["unit price", "price", "selling price", "price each"],
    "timestamp": ["timestamp", "datetime", "date time"],
    "transaction_id": ["transaction id", "receipt", "receipt no", "invoice", "id"],
    "payment_method": ["payment method", "payment", "paid by"],
}


def _norm(name):
    return re.sub(r"\s+", " ", str(name).lower().replace("_", " ").replace("-", " ")).strip()


def auto_map_columns(df, mapping=None):
    """Rename the user's columns to our standard names.
    mapping (optional) = {"their column": "our column"} to override the guesses."""
    rename = {}
    if mapping:
        rename.update(mapping)
    for col in df.columns:
        if col in rename:
            continue
        for ours, synonyms in COLUMN_SYNONYMS.items():
            if _norm(col) in synonyms and ours not in rename.values():
                rename[col] = ours
                break
    return df.rename(columns=rename), rename


# ---------------------------------------------------------------
# 2. Parsers for messy real-world values
# ---------------------------------------------------------------
def to_number(series):
    """Handles $1.20, 1,200, ZMW 15, K15.50, ' 3 ' and blanks."""
    s = series.astype(str).str.strip()
    s = s.str.replace(r"(?i)zmw|usd|\s|\$", "", regex=True)
    s = s.str.replace(r"^(\d+),(\d{1,2})$", r"\1.\2", regex=True)  # 2,60 -> 2.60
    s = s.str.replace(",", "", regex=False)                          # 1,200 -> 1200
    s = s.str.replace(r"(?i)^k(?=[\d.])", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def parse_dates(series):
    """ISO dates first, then day-first formats such as 05/03/2026 or 05-Mar-2026."""
    s = series.astype(str).str.strip()
    result = pd.to_datetime(s, format="ISO8601", errors="coerce")
    rest = result.isna()
    if rest.any():
        result.loc[rest] = pd.to_datetime(s[rest], dayfirst=True, format="mixed", errors="coerce")
    return result


# ---------------------------------------------------------------
# 3. Product name matcher (fixes spelling against the catalogue)
# ---------------------------------------------------------------
ALIASES = {
    "oil 1l": "Cooking oil 1L",
    "water 500ml": "Bottled water",
    "mealie meal 5kg": "Maize meal 5kg",
}


def match_products(names, catalogue_names):
    lookup = {_norm(n): n for n in catalogue_names}
    for alias, official in ALIASES.items():
        if official in set(catalogue_names):
            lookup[alias] = official
    cache = {}

    def match(x):
        key = _norm(x)
        if key not in cache:
            if key in lookup:
                cache[key] = lookup[key]
            else:
                close = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.72)
                cache[key] = lookup[close[0]] if close else None
        return cache[key]

    return names.map(match)


def build_catalogue(names, prices):
    """For shops with no product list: build one from the sales data itself.
    Similar spellings are merged into the most common spelling."""
    df = pd.DataFrame({"raw": names.astype(str).str.strip(), "price": prices})
    df = df[df["raw"].str.lower().isin(["", "nan", "none"]) == False]
    df["key"] = df["raw"].map(_norm)
    counts = df["key"].value_counts()
    canonical = []                       # most common spellings first
    key_to_canonical = {}
    for key in counts.index:
        close = difflib.get_close_matches(key, canonical, n=1, cutoff=0.8)
        if close:
            key_to_canonical[key] = close[0]
        else:
            canonical.append(key)
            key_to_canonical[key] = key
    df["canonical"] = df["key"].map(key_to_canonical)
    display = df.groupby("canonical")["raw"].agg(lambda s: s.value_counts().index[0])
    price = df.groupby("canonical")["price"].median()
    cat = pd.DataFrame({"product_name": display, "selling_price": price}).reset_index(drop=True)
    cat.insert(0, "product_id", [f"P{i + 1:03d}" for i in range(len(cat))])
    return cat


# ---------------------------------------------------------------
# 4. The main cleaning function (the app will reuse this)
# ---------------------------------------------------------------
def clean_sales(raw, products=None, mapping=None):
    df, used_mapping = auto_map_columns(raw.copy(), mapping)
    report = {"rows_in": len(df), "column_mapping": used_mapping}

    missing = [c for c in ["product_name", "quantity"] if c not in df.columns]
    if missing or ("date" not in df.columns and "timestamp" not in df.columns):
        raise ValueError(f"Could not find these columns: {missing or ['date']}. "
                         "Pass a mapping like {'Item sold': 'product_name'}.")

    # Duplicates: only remove them when we can tell a copy from a genuine repeat sale
    report["dedupe_skipped"] = False
    if "transaction_id" in df.columns:
        df = df.drop_duplicates(subset="transaction_id", keep="first")
    elif "timestamp" in df.columns:
        df = df.drop_duplicates(keep="first")
    else:
        report["dedupe_skipped"] = True   # two customers can buy the same thing on the same day
    report["duplicates_removed"] = report["rows_in"] - len(df)

    # Dates
    if "date" in df.columns:
        dates = parse_dates(df["date"])
    else:
        dates = pd.Series(pd.NaT, index=df.index)
    if "timestamp" in df.columns:
        ts = parse_dates(df["timestamp"])
        dates = dates.fillna(ts.dt.normalize())
        df["timestamp"] = ts
    df["date"] = dates.dt.normalize()

    # Numbers
    df["quantity"] = to_number(df["quantity"])
    if "unit_price" in df.columns:
        df["unit_price"] = to_number(df["unit_price"])
    else:
        df["unit_price"] = np.nan

    # Product names (build a catalogue from the data if none was supplied)
    report["catalogue_built"] = products is None
    if products is None:
        products = build_catalogue(df["product_name"], df["unit_price"])
    if products is not None:
        df["product_name"] = match_products(df["product_name"], products["product_name"].tolist())
    else:
        df["product_name"] = df["product_name"].astype(str).str.strip().str.title()

    # Fill missing prices from the catalogue
    if products is not None:
        price_lookup = products.set_index("product_name")["selling_price"]
        before = df["unit_price"].isna().sum()
        df["unit_price"] = df["unit_price"].fillna(df["product_name"].map(price_lookup))
        report["prices_filled"] = int(before - df["unit_price"].isna().sum())

    if "payment_method" in df.columns:
        df["payment_method"] = df["payment_method"].fillna("Unknown")

    price_off = pd.Series(False, index=df.index)
    if products is not None:
        catalogue_price = df["product_name"].map(products.set_index("product_name")["selling_price"])
        ratio = df["unit_price"] / catalogue_price
        price_off = (ratio > 5) | (ratio < 0.2)

    # Reject rows we cannot trust (with a reason)
    positive = df[df["quantity"] > 0]
    global_median = positive["quantity"].median()
    grouped = positive.groupby("product_name")["quantity"]
    median_q = grouped.median().where(grouped.size() >= 10, global_median)
    limit = df["product_name"].map(median_q).fillna(global_median).mul(10).clip(lower=20)
    reason = pd.Series("", index=df.index)
    checks = [
        (df["product_name"].isna(), "unknown product"),
        (df["date"].isna(), "missing or unreadable date"),
        (df["quantity"].isna(), "missing quantity"),
        (df["quantity"] <= 0, "zero or negative quantity"),
        (df["quantity"] > limit, "implausibly large quantity"),
        (df["unit_price"].isna(), "missing price"),
        (price_off, "price far from catalogue price"),
    ]
    for mask, text in checks:
        reason = reason.mask((reason == "") & mask, text)

    rejected = df[reason != ""].copy()
    rejected["reject_reason"] = reason[reason != ""]
    clean = df[reason == ""].copy()
    clean["quantity"] = clean["quantity"].astype(int)
    clean["revenue"] = (clean["quantity"] * clean["unit_price"]).round(2)

    report["rows_clean"] = len(clean)
    report["rows_rejected"] = len(rejected)
    report["reject_reasons"] = rejected["reject_reason"].value_counts().to_dict()
    return clean.reset_index(drop=True), rejected.reset_index(drop=True), report


if __name__ == "__main__":
    raw = pd.read_csv(DATA_DIR / "sales_messy.csv", dtype=object)
    products = pd.read_csv(DATA_DIR / "products.csv")
    clean, rejected, report = clean_sales(raw, products)
    clean.to_csv(DATA_DIR / "sales_clean.csv", index=False)
    rejected.to_csv(DATA_DIR / "sales_rejected.csv", index=False)
    print("Rows in:", report["rows_in"])
    print("Duplicates removed:", report["duplicates_removed"])
    print("Prices filled from catalogue:", report.get("prices_filled", 0))
    print("Rows clean:", report["rows_clean"])
    print("Rows rejected:", report["rows_rejected"], report["reject_reasons"])