import math
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from forecast import FEATURES, add_features, load_daily, train_model

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "shop.db"
MODEL_PATH = ROOT / "models" / "forecast_model.joblib"
HORIZON = 30
DEFAULT_LEAD_TIME = 2      # days a delivery takes, when we do not know


# ---------------------------------------------------------------
# 1. From any cleaned sales table to a forecast
# ---------------------------------------------------------------
def daily_from_clean(clean):
    """Cleaned sales (date, product_name, quantity) -> one row per product per day."""
    c = clean.copy()
    c["sale_date"] = pd.to_datetime(c["date"])
    daily = (c.groupby(["product_name", "sale_date"], as_index=False)["quantity"].sum()
               .rename(columns={"quantity": "units_sold"}))
    days = pd.date_range(daily["sale_date"].min(), daily["sale_date"].max())
    if len(days) < 28:
        raise ValueError("We need at least 4 weeks of sales to give useful advice.")
    grid = pd.MultiIndex.from_product(
        [daily["product_name"].unique(), days], names=["product_name", "sale_date"]).to_frame(index=False)
    full = grid.merge(daily, how="left", on=["product_name", "sale_date"])
    full["units_sold"] = full["units_sold"].fillna(0)
    full["product_id"] = full["product_name"]
    return full.sort_values(["product_id", "sale_date"]).reset_index(drop=True)


def fit_and_forecast(daily, horizon=HORIZON):
    """Learn from all the history, then forecast the next `horizon` days."""
    ids = sorted(daily["product_id"].unique())
    model = train_model(add_features(daily, ids))
    future_days = pd.date_range(daily["sale_date"].max() + pd.Timedelta(days=1), periods=horizon)
    future = pd.MultiIndex.from_product(
        [ids, future_days], names=["product_id", "sale_date"]).to_frame(index=False)
    future = add_features(future, ids)
    future["predicted_units"] = np.clip(model.predict(future[FEATURES]), 0, None)
    names = daily.drop_duplicates("product_id").set_index("product_id")["product_name"]
    future["product_name"] = future["product_id"].map(names)
    return model, ids, future[["product_id", "product_name", "sale_date", "predicted_units"]]


def save_model(model, product_ids, trained_to, path=MODEL_PATH):
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "product_ids": product_ids, "trained_to": str(trained_to)}, path)


def load_model(path=MODEL_PATH):
    return joblib.load(path)


# ---------------------------------------------------------------
# 2. Slow movers: selling much less than usual, for 3 weeks
# ---------------------------------------------------------------
def slow_movers(daily, recent_days=21, history_days=90, threshold=0.6):
    last = daily["sale_date"].max()
    cut = last - pd.Timedelta(days=recent_days)
    recent = daily[daily["sale_date"] > cut].groupby("product_name")["units_sold"].mean()
    earlier = daily[(daily["sale_date"] <= cut) &
                    (daily["sale_date"] > cut - pd.Timedelta(days=history_days))
                    ].groupby("product_name")["units_sold"].mean()
    out = pd.DataFrame({"recent_per_day": recent, "usual_per_day": earlier}).dropna()
    out = out[out["usual_per_day"] >= 1]            # ignore things that never sold much
    out["ratio"] = out["recent_per_day"] / out["usual_per_day"]
    slow = out[out["ratio"] < threshold].sort_values("ratio").reset_index()
    slow["message"] = [
        f"{r.product_name}: selling {round((1 - r.ratio) * 100)}% less than usual "
        f"({r.recent_per_day:.1f} a day, down from {r.usual_per_day:.1f}). "
        f"Do not reorder yet, and consider a small discount."
        for r in slow.itertuples()]
    return slow


# ---------------------------------------------------------------
# 3. Stock alerts: will the shelf last?
# ---------------------------------------------------------------
def stock_alerts(forecast, stock, products=None):
    """stock: table with product_name and stock_on_hand.
    products (optional): product_name, lead_time_days, shelf_life_days."""
    info = products.set_index("product_name") if products is not None else None
    on_hand = stock.set_index("product_name")["stock_on_hand"]
    rows = []
    for name, grp in forecast.groupby("product_name"):
        if name not in on_hand.index or pd.isna(on_hand[name]):
            continue
        s = float(on_hand[name])
        grp = grp.sort_values("sale_date")
        cum = np.cumsum(grp["predicted_units"].to_numpy())
        days_left = int((cum < s).sum())               # full days the stock covers
        lead = DEFAULT_LEAD_TIME
        shelf = None
        if info is not None and name in info.index:
            lead = int(info.loc[name].get("lead_time_days", lead))
            shelf = info.loc[name].get("shelf_life_days", None)
        has_shelf = shelf is not None and not pd.isna(shelf)
        cover_days = lead + 7
        if has_shelf:
            cover_days = min(cover_days, max(int(shelf), lead + 1))   # do not stock more than will sell before it spoils
        cover = min(cover_days, len(cum))
        order_qty = int(math.ceil(max(0.0, cum[cover - 1] - s)))
        run_out = grp["sale_date"].iloc[days_left] if days_left < len(grp) else None
        too_much = (has_shelf and shelf <= 14
                    and s > cum[min(int(shelf), len(cum)) - 1] * 1.3)

        if days_left <= lead:
            status = "Order now"
            msg = (f"{name}: you have {s:.0f} and will probably run out by {run_out:%A}. "
                   f"A delivery takes about {lead} day(s), so order about {order_qty} today.")
        elif too_much:
            status = "Too much"
            msg = (f"{name}: you have {s:.0f} but expect to sell only about "
                   f"{cum[min(int(shelf), len(cum)) - 1]:.0f} before it goes off. "
                   f"Do not reorder, and consider a discount.")
        elif days_left <= 7:
            status = "Order soon"
            msg = (f"{name}: you have {s:.0f}, enough until about {run_out:%A}. "
                   f"Plan to order about {order_qty} in the next day or two.")
        else:
            status = "OK"
            when = f"about {days_left} days" if run_out is not None else "more than a month"
            msg = f"{name}: you have {s:.0f}, enough for {when}."
        rows.append({"product_name": name, "stock_on_hand": s, "days_left": days_left,
                     "status": status, "order_qty": order_qty if status in ("Order now", "Order soon") else 0,
                     "message": msg})
    order = {"Order now": 0, "Order soon": 1, "Too much": 2, "OK": 3}
    out = pd.DataFrame(rows)
    return out.sort_values(["status", "days_left"], key=lambda c: c.map(order) if c.name == "status" else c
                           ).reset_index(drop=True)


def make_demo_stock(forecast, seed=1):
    """Pretend stock levels so the demo has something to compare against."""
    rng = np.random.default_rng(seed)
    week = forecast[forecast["sale_date"] < forecast["sale_date"].min() + pd.Timedelta(days=7)]
    need = week.groupby("product_name")["predicted_units"].sum()
    stock = (need * rng.uniform(0.3, 2.2, len(need))).round().astype(int)
    return stock.rename("stock_on_hand").reset_index()


# ---------------------------------------------------------------
# 4. What we learned, in plain words
# ---------------------------------------------------------------
def what_we_learned(daily):
    d = daily.copy()
    total = d.groupby("sale_date")["units_sold"].sum().reset_index()
    total["dow"] = total["sale_date"].dt.day_of_week
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_dow = total.groupby("dow")["units_sold"].mean()
    best, worst = by_dow.idxmax(), by_dow.idxmin()
    lines = [f"{names[best]} is your busiest day, with about "
             f"{round((by_dow[best] / by_dow[worst] - 1) * 100)}% more sales than {names[worst]}."]
    dim = total["sale_date"].dt.days_in_month
    payday = (total["sale_date"].dt.day >= dim - 1) | (total["sale_date"].dt.day <= 2)
    if payday.any() and (~payday).any():
        lift = total.loc[payday, "units_sold"].mean() / total.loc[~payday, "units_sold"].mean() - 1
        if lift > 0.05:
            lines.append(f"Sales jump about {round(lift * 100)}% around payday, "
                         f"the last two and first two days of each month.")
    dec = total["sale_date"].dt.month == 12
    if dec.any() and (~dec).any():
        lift = total.loc[dec, "units_sold"].mean() / total.loc[~dec, "units_sold"].mean() - 1
        if lift > 0.05:
            lines.append(f"December is your busiest month, about {round(lift * 100)}% above the rest of the year.")
    return lines


# ---------------------------------------------------------------
# 5. One call for the web app: any cleaned sales in, advice out
# ---------------------------------------------------------------
def advice_for_shop(clean, stock=None, products=None):
    daily = daily_from_clean(clean)
    model, ids, forecast = fit_and_forecast(daily)
    next_week = forecast[forecast["sale_date"] < forecast["sale_date"].min() + pd.Timedelta(days=7)]
    by_day = next_week.groupby("sale_date")["predicted_units"].sum()
    result = {
        "daily": daily, "forecast": forecast, "slow": slow_movers(daily),
        "learned": what_we_learned(daily),
        "busiest_day": by_day.idxmax(), "busiest_units": float(by_day.max()),
        "alerts": stock_alerts(forecast, stock, products) if stock is not None else None,
    }
    return result


if __name__ == "__main__":
    daily = load_daily()
    model, ids, forecast = fit_and_forecast(daily)
    save_model(model, ids, daily["sale_date"].max().date())
    with sqlite3.connect(DB_PATH) as con:
        products = pd.read_sql_query(
            "SELECT product_name, lead_time_days, shelf_life_days FROM products", con)
        stock = make_demo_stock(forecast)
        alerts = stock_alerts(forecast, stock, products)
        slow = slow_movers(daily)
        fc = forecast.assign(sale_date=forecast["sale_date"].dt.strftime("%Y-%m-%d"))
        fc.to_sql("forecast", con, if_exists="replace", index=False)
        alerts.to_sql("alerts", con, if_exists="replace", index=False)
    learned = what_we_learned(daily)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "what_the_model_learned.txt").write_text("\n".join(learned), encoding="utf-8")

    print(f"Model saved to {MODEL_PATH}")
    print(f"Forecast: {forecast['sale_date'].min().date()} to {forecast['sale_date'].max().date()} "
          f"({len(forecast):,} rows saved to the database)")
    print("\nWhat we learned:")
    for line in learned:
        print(" -", line)
    print("\nStock status (demo stock levels):", alerts["status"].value_counts().to_dict())
    for line in alerts[alerts["status"] != "OK"]["message"].head(6):
        print(" -", line)
    print("\nSlow movers:", "none right now" if slow.empty else "")
    for line in slow["message"]:
        print(" -", line)