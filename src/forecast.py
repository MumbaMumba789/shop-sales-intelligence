import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "shop.db"

# Public holidays that fall on the same date every year (month, day)
HOLIDAYS = {(1, 1), (3, 8), (3, 12), (5, 1), (5, 25), (10, 18), (10, 24), (12, 25)}

FEATURES = ["product_code", "day_of_week", "is_december", "day_of_month",
            "week_of_month", "days_to_month_end", "is_payday", "is_holiday"]


def load_daily(db_path=DB_PATH):
    """One row per product per day. A day with no sales row means 0 units sold."""
    with sqlite3.connect(db_path) as con:
        daily = pd.read_sql_query(
            "SELECT sale_date, product_id, units_sold FROM daily_summary",
            con, parse_dates=["sale_date"])
        products = pd.read_sql_query("SELECT product_id, product_name FROM products", con)
    days = pd.date_range(daily["sale_date"].min(), daily["sale_date"].max())
    grid = pd.MultiIndex.from_product(
        [products["product_id"], days], names=["product_id", "sale_date"]).to_frame(index=False)
    full = grid.merge(daily, how="left", on=["product_id", "sale_date"])
    full["units_sold"] = full["units_sold"].fillna(0)
    full = full.merge(products, on="product_id")
    return full.sort_values(["product_id", "sale_date"]).reset_index(drop=True)


def add_features(df, product_ids):
    """Turn a date and a product into numbers the model can learn from."""
    d = df["sale_date"]
    df = df.copy()
    df["product_code"] = df["product_id"].map({p: i for i, p in enumerate(product_ids)})
    df["day_of_week"] = d.dt.day_of_week
    # A flag, not a month number: with one year of data the model cannot learn months it has never seen
    df["is_december"] = (d.dt.month == 12).astype(int)
    df["day_of_month"] = d.dt.day
    df["week_of_month"] = (d.dt.day - 1) // 7 + 1
    df["days_to_month_end"] = d.dt.days_in_month - d.dt.day
    df["is_payday"] = ((d.dt.day >= d.dt.days_in_month - 1) | (d.dt.day <= 2)).astype(int)
    df["is_holiday"] = [int((m, day) in HOLIDAYS) for m, day in zip(d.dt.month, d.dt.day)]
    return df


def time_split(daily, test_months=2):
    """Train on the past, test on the most recent months. Never split randomly."""
    last_day = daily["sale_date"].max()
    test_start = last_day - pd.DateOffset(months=test_months) + pd.Timedelta(days=1)
    return daily[daily["sale_date"] < test_start], daily[daily["sale_date"] >= test_start]


def baseline_forecast(train, test):
    """Simple rule: every future day = the product's average of the last 4 weeks."""
    last_28 = train[train["sale_date"] > train["sale_date"].max() - pd.Timedelta(days=28)]
    level = last_28.groupby("product_id")["units_sold"].mean()
    return test["product_id"].map(level).to_numpy()


def train_model(train):
    model = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.08, max_iter=300, max_depth=6,
        categorical_features=[FEATURES.index("product_code")], random_state=42)
    model.fit(train[FEATURES], train["units_sold"])
    return model


def mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


if __name__ == "__main__":
    daily = load_daily()
    product_ids = sorted(daily["product_id"].unique())
    daily = add_features(daily, product_ids)
    train, test = time_split(daily)
    print(f"Training: {train['sale_date'].min().date()} to {train['sale_date'].max().date()} ({len(train):,} rows)")
    print(f"Testing:  {test['sale_date'].min().date()} to {test['sale_date'].max().date()} ({len(test):,} rows)")

    base_pred = baseline_forecast(train, test)
    model = train_model(train)
    model_pred = np.clip(model.predict(test[FEATURES]), 0, None)

    base_mae = mae(test["units_sold"], base_pred)
    model_mae = mae(test["units_sold"], model_pred)
    gain = (base_mae - model_mae) / base_mae * 100
    print(f"\nAverage daily error per product (units):")
    print(f"  Baseline (last 4 weeks average): {base_mae:.3f}")
    print(f"  Model:                           {model_mae:.3f}")
    print(f"\nThe model {'beat' if gain > 0 else 'did NOT beat'} the baseline by {abs(gain):.1f}%.")
