from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forecast import (FEATURES, add_features, baseline_forecast, load_daily,
                      time_split, train_model)

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
DOCS_DIR.mkdir(exist_ok=True)

daily = load_daily()
product_ids = sorted(daily["product_id"].unique())
daily = add_features(daily, product_ids)
train, test = time_split(daily)

model = train_model(train)
test = test.assign(
    model=np.clip(model.predict(test[FEATURES]), 0, None),
    baseline=baseline_forecast(train, test),
)

# The 3 products that sold the most units
top3 = daily.groupby("product_name")["units_sold"].sum().nlargest(3).index.tolist()

fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
for ax, name in zip(axes, top3):
    sub = test[test["product_name"] == name]
    ax.plot(sub["sale_date"], sub["units_sold"], color="#9ca3af", marker="o", markersize=3,
            linewidth=1, label="What actually sold")
    ax.plot(sub["sale_date"], sub["model"], color="#2563eb", linewidth=2, label="Model forecast")
    ax.plot(sub["sale_date"], sub["baseline"], color="#dc2626", linestyle="--", linewidth=1.5,
            label="Simple 4-week average")
    ax.set_title(name, loc="left", fontweight="bold")
    ax.set_ylabel("Units per day")
    ax.grid(alpha=0.25)
axes[0].legend(loc="upper left", ncol=3, fontsize=9)
fig.suptitle("Forecast check: October and November 2026 (data the model never saw)", fontsize=13)
fig.tight_layout()
out = DOCS_DIR / "forecast_check.png"
fig.savefig(out, dpi=140)
print("Chart saved to", out)