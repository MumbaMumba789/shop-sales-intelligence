# Shop Sales Intelligence

Turn a shop's everyday sales records, whether a notebook, an Excel sheet or a POS export, into clear advice on what to stock, what to push, and when, so owners sell more and waste less.

## How to run

pip install -r requirements.txt
python src/run_pipeline.py     # builds demo data, cleans it, loads data/shop.db
python src/queries.py          # prints the five business queries

To use a real shop's data, put it in data/sales_messy.csv and data/products.csv, then run:
python src/run_pipeline.py --real
streamlit run src/app.py     # opens the web app

## Forecast results

The model forecasts daily sales for each product using weekday, payday and December patterns. On two months of sales it had never seen, it cut the average daily error from 2.87 to 2.34 units, which is 18% better than a simple 4-week average.

![Forecast check](docs/forecast_check.png)

## What the model learned

- Saturday is the busiest day, with about 65% more sales than Tuesday.
- Sales jump about 31% around payday, the last two and first two days of each month.
- December is the busiest month, about 39% above the rest of the year.

## Run the forecast

python src/forecast.py        # compares the model against a simple average
python src/plot_forecast.py   # draws docs/forecast_check.png
python src/advice.py          # forecasts next month, stock alerts, slow movers
