import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import auto_map_columns, clean_sales  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.set_page_config(page_title="Shop Sales Assistant", page_icon="🛒", layout="wide")
st.title("🛒 Shop Sales Assistant")
st.caption("Step 1 of 3: Load your sales")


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


# ---------- Load ----------
with st.sidebar:
    st.header("No file handy?")
    if st.button("Try demo data"):
        demo = DATA_DIR / "sales_messy.csv"
        if demo.exists():
            st.session_state["raw"] = pd.read_csv(demo, dtype=object)
            st.session_state.pop("result", None)
        else:
            st.warning("Run python src/run_pipeline.py first to create the demo data.")

tab_upload, tab_paste = st.tabs(["📁 Upload a file", "📋 Paste your data"])
with tab_upload:
    uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        try:
            st.session_state["raw"] = read_upload(uploaded)
            st.session_state.pop("result", None)
        except Exception as error:
            st.error(f"We could not read that file: {error}")
with tab_paste:
    pasted = st.text_area("Paste rows here, with the column names on the first line", height=180)
    if st.button("Use pasted data") and pasted.strip():
        try:
            st.session_state["raw"] = read_pasted(pasted)
            st.session_state.pop("result", None)
        except Exception as error:
            st.error(f"We could not read that text: {error}")

raw = st.session_state.get("raw")
if raw is None or raw.dropna(how="all").empty:
    st.info("Upload a file or paste your sales above to begin.")
    st.stop()
raw = raw.dropna(how="all")

st.subheader(f"We received {len(raw):,} rows")
st.dataframe(raw.head(8))

# ---------- Match columns ----------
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

required = {"Date": date_col, "Product": product_col, "Quantity": qty_col}
chosen = [c for c in [date_col, product_col, qty_col, price_col] if c != "(none)"]
if any(v == "(none)" for v in required.values()):
    st.warning("Please choose a column for Date, Product and Quantity.")
    st.stop()
if len(chosen) != len(set(chosen)):
    st.warning("Each column can only be used once.")
    st.stop()

mapping = {date_col: "date", product_col: "product_name", qty_col: "quantity"}
if price_col != "(none)":
    mapping[price_col] = "unit_price"

# ---------- Clean ----------
if st.button("Check and clean my data", type="primary"):
    try:
        st.session_state["result"] = clean_sales(raw, None, mapping)
    except ValueError as error:
        st.error(str(error))

if "result" in st.session_state:
    clean, rejected, report = st.session_state["result"]
    st.success("Done. Here is what we found.")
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

    st.subheader("Your cleaned sales")
    show = [c for c in ["date", "product_name", "quantity", "unit_price", "revenue"] if c in clean.columns]
    st.dataframe(clean[show].head(200))
    st.download_button("Download cleaned data", clean.to_csv(index=False),
                       file_name="sales_clean.csv", mime="text/csv")
    st.caption("Next step: your shop overview and advice (coming soon).")