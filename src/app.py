import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import advice  # noqa: E402
from clean import auto_map_columns, clean_sales  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CURRENCIES = {"US dollars ($)": "$", "Zambian kwacha (K)": "K"}

st.set_page_config(page_title="Shop Sales Assistant", page_icon="🛒", layout="wide")
st.title("🛒 Shop Sales Assistant")
st.caption("Turn your sales records into clear advice on what to stock and when.")


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------
def read_pasted(text):
    first_line = text.strip().splitlines()[0]
    if "\t" in first_line:
        sep = "\t"            # copied straight from Excel
    elif first_line.count(";") > first_line.count(","):
        sep = ";"
    else:
        sep = ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=object)


def read_upload(file):
    if file.name.lower().endswith((".xlsx", ".xls")):
        sheets = pd.ExcelFile(file).sheet_names
        sheet = st.selectbox("Which sheet has your sales?", sheets) if len(sheets) > 1 else sheets[0]
        return pd.read_excel(file, sheet_name=sheet, dtype=object)
    return pd.read_csv(file, dtype=object, encoding_errors="replace")


@st.cache_data(show_spinner="Studying your sales...")
def run_advice(clean):
    return advice.advice_for_shop(clean)


def money(value):
    return f"{SYMBOL}{value:,.2f}"


def set_result(raw, mapping, has_prices):
    data = raw
    if not has_prices:                      # a file with no prices: count items, not money
        data = raw.copy()
        data["__price"] = 1
        mapping = {**mapping, "__price": "unit_price"}
    st.session_state["result"] = clean_sales(data, None, mapping)
    st.session_state["has_prices"] = has_prices
    st.session_state.pop("stock_df", None)


# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    SYMBOL = CURRENCIES[st.selectbox("Show money in", list(CURRENCIES))]
    lead_days = st.number_input("Days a delivery usually takes", 1, 14, 2)
    st.divider()
    st.header("No file handy?")
    if st.button("Try demo data"):
        demo = DATA_DIR / "sales_messy.csv"
        if demo.exists():
            st.session_state["raw"] = pd.read_csv(demo, dtype=object)
            set_result(st.session_state["raw"], {}, True)
        else:
            st.warning("Run python src/run_pipeline.py first to create the demo data.")

tab_load, tab_shop, tab_advice = st.tabs(["1. Load your sales", "2. Your shop", "3. What to do"])


# ---------------------------------------------------------------
# Step 1: Load
# ---------------------------------------------------------------
with tab_load:
    sub_upload, sub_paste = st.tabs(["📁 Upload a file", "📋 Paste your data"])
    with sub_upload:
        uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
        if uploaded is not None:
            try:
                st.session_state["raw"] = read_upload(uploaded)
                st.session_state.pop("result", None)
            except Exception as error:
                st.error(f"We could not read that file: {error}")
    with sub_paste:
        pasted = st.text_area("Paste rows here, with the column names on the first line", height=160)
        if st.button("Use pasted data") and pasted.strip():
            try:
                st.session_state["raw"] = read_pasted(pasted)
                st.session_state.pop("result", None)
            except Exception as error:
                st.error(f"We could not read that text: {error}")

    raw = st.session_state.get("raw")
    if raw is None or raw.dropna(how="all").empty:
        st.info("Upload a file or paste your sales above to begin.")
    else:
        raw = raw.dropna(how="all")
        st.subheader(f"We received {len(raw):,} rows")
        st.dataframe(raw.head(8))

        st.subheader("Which column is which?")
        _, guessed_theirs_to_ours = auto_map_columns(raw)
        guessed = {ours: theirs for theirs, ours in guessed_theirs_to_ours.items()}
        choices = ["(none)"] + list(raw.columns)

        def pick(label, ours, container):
            default = choices.index(guessed[ours]) if ours in guessed and guessed[ours] in choices else 0
            return container.selectbox(label, choices, index=default, key=f"pick_{ours}")

        c1, c2, c3, c4 = st.columns(4)
        date_col = pick("Date", "date", c1)
        product_col = pick("Product", "product_name", c2)
        qty_col = pick("Quantity sold", "quantity", c3)
        price_col = pick("Price (optional)", "unit_price", c4)

        chosen = [c for c in [date_col, product_col, qty_col, price_col] if c != "(none)"]
        if "(none)" in (date_col, product_col, qty_col):
            st.warning("Please choose a column for Date, Product and Quantity.")
        elif len(chosen) != len(set(chosen)):
            st.warning("Each column can only be used once.")
        else:
            mapping = {date_col: "date", product_col: "product_name", qty_col: "quantity"}
            if price_col != "(none)":
                mapping[price_col] = "unit_price"
            if st.button("Check and clean my data", type="primary"):
                try:
                    set_result(raw, mapping, price_col != "(none)")
                except ValueError as error:
                    st.error(str(error))

    if "result" in st.session_state:
        clean, rejected, report = st.session_state["result"]
        st.success("Your sales are loaded. Open the next tabs to see your shop and your advice.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows received", f"{report['rows_in']:,}")
        m2.metric("Rows ready to use", f"{report['rows_clean']:,}")
        m3.metric("Duplicates removed", f"{report['duplicates_removed']:,}")
        m4.metric("Rows we could not use", f"{report['rows_rejected']:,}")
        if report["dedupe_skipped"]:
            st.info("Your file has no receipt number or time, so we kept repeated lines. "
                    "Two customers can buy the same thing on the same day.")
        if report["rows_rejected"]:
            with st.expander("Why some rows were left out"):
                for reason, n in report["reject_reasons"].items():
                    st.write(f"- {n:,} rows: {reason}")
                st.dataframe(rejected.head(200))
        st.download_button("Download cleaned data", clean.to_csv(index=False),
                           file_name="sales_clean.csv", mime="text/csv")

loaded = "result" in st.session_state
if loaded:
    clean, _, _ = st.session_state["result"]
    has_prices = st.session_state.get("has_prices", True)


# ---------------------------------------------------------------
# Step 2: Your shop
# ---------------------------------------------------------------
with tab_shop:
    if not loaded:
        st.info("Load your sales in step 1 first.")
    else:
        try:
            res = run_advice(clean)
        except ValueError as error:
            st.error(str(error))
            res = None
        if res is not None:
            last = clean["date"].max()
            week = clean[clean["date"] > last - pd.Timedelta(days=7)]
            before = clean[(clean["date"] > last - pd.Timedelta(days=14)) &
                           (clean["date"] <= last - pd.Timedelta(days=7))]
            month = clean[clean["date"] > last - pd.Timedelta(days=30)]
            st.caption(f"The last 7 days of your sales, ending {last:%A %d %B %Y}.")

            def change(now, then):
                return f"{(now / then - 1) * 100:+.0f}% vs the week before" if then else None

            k1, k2, k3 = st.columns(3)
            if has_prices:
                k1.metric("Money in this week", money(week["revenue"].sum()),
                          change(week["revenue"].sum(), before["revenue"].sum()))
            k2.metric("Items sold this week", f"{int(week['quantity'].sum()):,}",
                      change(week["quantity"].sum(), before["quantity"].sum()))
            measure = "revenue" if has_prices else "quantity"
            top = month.groupby("product_name")[measure].sum().sort_values(ascending=False)
            k3.metric("Best seller this month", top.index[0] if len(top) else "-")

            left, right = st.columns(2)
            with left:
                st.subheader("Your best sellers")
                st.caption("Last 30 days, by money in" if has_prices else "Last 30 days, by items sold")
                st.bar_chart(top.head(7))
            with right:
                st.subheader("Sales week by week")
                weekly = clean.set_index("date")[measure].resample("W").sum()
                st.line_chart(weekly)

            st.subheader("Slow movers")
            if res["slow"].empty:
                st.success("Nothing is selling much slower than usual.")
            else:
                for message in res["slow"]["message"]:
                    st.warning(message)

            st.subheader("What we noticed in your sales")
            for line in res["learned"]:
                st.write(f"- {line}")


# ---------------------------------------------------------------
# Step 3: What to do
# ---------------------------------------------------------------
with tab_advice:
    if not loaded:
        st.info("Load your sales in step 1 first.")
    else:
        try:
            res = run_advice(clean)
        except ValueError:
            res = None
        if res is not None:
            forecast = res["forecast"]
            next_week = forecast[forecast["sale_date"] < forecast["sale_date"].min() + pd.Timedelta(days=7)]
            expected = next_week["predicted_units"].sum()
            last_week = clean[clean["date"] > clean["date"].max() - pd.Timedelta(days=7)]["quantity"].sum()
            st.subheader("Next week")
            st.write(f"We expect you to sell about **{expected:,.0f} items**"
                     f" ({(expected / last_week - 1) * 100:+.0f}% compared with last week). "
                     f"The busiest day should be **{res['busiest_day']:%A}**, "
                     f"with about {res['busiest_units']:,.0f} items.")
            by_day = next_week.groupby("sale_date")["predicted_units"].sum()
            by_day.index = [d.strftime("%a %d") for d in by_day.index]
            st.bar_chart(by_day)

            st.subheader("What do you have on the shelf today?")
            st.caption("Type how many you have of each product. Leave blank anything you do not stock "
                       "or do not want advice on. Tick the box for things that go off within about a week.")
            names = sorted(res["daily"]["product_name"].unique())
            if "stock_df" not in st.session_state or list(st.session_state["stock_df"]["product_name"]) != names:
                st.session_state["stock_df"] = pd.DataFrame({
                    "product_name": names, "stock_on_hand": np.nan, "spoils_quickly": False})
                st.session_state["stock_ver"] = st.session_state.get("stock_ver", 0) + 1
            if st.button("Fill in example stock levels"):
                demo_stock = advice.make_demo_stock(forecast).set_index("product_name")["stock_on_hand"]
                st.session_state["stock_df"]["stock_on_hand"] = st.session_state["stock_df"]["product_name"].map(demo_stock)
                st.session_state["stock_ver"] += 1
            edited = st.data_editor(
                st.session_state["stock_df"], hide_index=True, height=300,
                disabled=["product_name"], key=f"stock_editor_{st.session_state['stock_ver']}",
                column_config={
                    "product_name": "Product",
                    "stock_on_hand": st.column_config.NumberColumn("How many do you have?", min_value=0, step=1),
                    "spoils_quickly": st.column_config.CheckboxColumn("Goes off within a week?"),
                })

            advice.DEFAULT_LEAD_TIME = int(lead_days)
            products_info = pd.DataFrame({
                "product_name": edited["product_name"], "lead_time_days": int(lead_days),
                "shelf_life_days": np.where(edited["spoils_quickly"], 5, np.nan)})
            stock = edited[edited["stock_on_hand"].notna()][["product_name", "stock_on_hand"]]

            st.subheader("What to do this week")
            if stock.empty:
                st.info("Enter your stock above to get your order advice.")
            else:
                alerts = advice.stock_alerts(forecast, stock, products_info)
                for status, show in (("Order now", st.error), ("Order soon", st.warning), ("Too much", st.info)):
                    for message in alerts.loc[alerts["status"] == status, "message"]:
                        show(message)
                if (alerts["status"] == "OK").any():
                    with st.expander("Everything else is fine"):
                        for message in alerts.loc[alerts["status"] == "OK", "message"]:
                            st.write(f"- {message}")
                orders = alerts[alerts["order_qty"] > 0][["product_name", "order_qty"]]
                if not orders.empty:
                    st.download_button("Download my order list", orders.to_csv(index=False),
                                       file_name="order_list.csv", mime="text/csv")

            st.subheader("What if...?")
            w1, w2, w3 = st.columns(3)
            what_product = w1.selectbox("Product", names, key="whatif_product")
            what_stock = w2.number_input("If I have this many", 0, 100000, 20, key="whatif_stock")
            what_more = w3.slider("and I get this much more (or fewer) customers than usual", -50, 100, 0,
                                  format="%d%%", key="whatif_more")
            scaled = forecast[forecast["product_name"] == what_product].copy()
            scaled["predicted_units"] *= 1 + what_more / 100
            row = advice.stock_alerts(
                scaled, pd.DataFrame({"product_name": [what_product], "stock_on_hand": [what_stock]}),
                products_info)
            if not row.empty:
                st.write("➡️ " + row.iloc[0]["message"])