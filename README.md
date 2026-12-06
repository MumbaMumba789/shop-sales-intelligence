# Shop Sales Intelligence

Turn a shop's everyday sales records, whether a notebook, an Excel sheet or a POS export, into clear advice on what to stock, what to push, and when, so owners sell more and waste less.

## How to run

pip install -r requirements.txt
python src/run_pipeline.py     # builds demo data, cleans it, loads data/shop.db
python src/queries.py          # prints the five business queries

To use a real shop's data, put it in data/sales_messy.csv and data/products.csv, then run:
python src/run_pipeline.py --real
streamlit run src/app.py     # opens the web app
