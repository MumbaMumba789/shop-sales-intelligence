# Shop Sales Intelligence

Turn a shop's everyday sales records, whether a notebook, an Excel sheet or a POS export, into clear advice on what to stock, what to push, and when, so owners sell more and waste less.

## The problem

Most small shops run on instinct. Sales live in a notebook, an Excel sheet or a basic till printout, and nobody has time to study them. The result is familiar: the bread runs out on the busiest Saturday, and a crate of tomatoes goes soft on the shelf.

This project reads those records, finds the pattern in them, and tells the owner in plain sentences what to do this week. There are no charts to decode and no machine learning words on screen.

## Who it is for

Owners of small groceries, mini supermarkets and kiosks who keep their sales in any tabular form and have no data skills.

## What it does

1. **Load your sales.** Paste rows or upload a CSV or Excel file. The app guesses which column is the date, product, quantity and price, and lets the owner correct it.
2. **See your shop.** Money in this week, best sellers, slow movers and the patterns found in the sales, in big simple numbers.
3. **Know what to do.** A forecast for next week, and a stock table where the owner types what is on the shelf. The app answers with sentences like:

   > Dish liquid: you have 12 and will probably run out by Thursday. A delivery takes about 3 day(s), so order about 34 today.

   There is also a "what if" box for questions like _what if I get 30% more customers than usual?_ and a downloadable order list.

![Load step](docs/load.png)
![Your shop](docs/dashboard.png)
![What to do](docs/stock.png)
![What to do](docs/warnings.png)

## Results

The model forecasts daily sales for every product from weekday, payday, holiday and December patterns. On two months of sales it had never seen, it cut the average daily error from **2.87 to 2.34 units, 18% better** than the usual rule of thumb of using the last four weeks' average.

![Forecast check](docs/forecast_check.png)

What it found in the demo data:

- Saturday is the busiest day, with about 65% more sales than Tuesday.
- Sales jump about 31% around payday, the last two and first two days of each month.
- December is the busiest month, about 39% above the rest of the year.

## How it works

```mermaid
flowchart LR
    A[Sales file: CSV, Excel or pasted] --> B[Column mapper and cleaning]
    B --> C[Clean sales]
    B --> R[Rejected rows with reasons]
    C --> D[Forecast model trained on the shop's own history]
    D --> E[Stock alerts, slow movers, what-if]
    E --> F[Streamlit app]
    C -.-> G[(SQLite database for reporting)]
```

**Cleaning.** Real records are messy, so the cleaner handles misspelled products ("Bred loaf"), missing prices, duplicate lines, impossible quantities such as negatives and 500 loaves, prices written as `$1.20`, `K15` or `2,60`, and dates in different formats. Rows it cannot trust are never silently dropped. They are saved with a plain-English reason.

**No product list needed.** If a shop has no catalogue, one is built from the sales themselves, merging similar spellings.

**Forecast.** A gradient boosting model learns each product's weekly and monthly pattern. It is always tested on the most recent months it has not seen, never on a random split, and compared with a simple baseline.

**Advice.** The forecast is compared with the stock on the shelf, the delivery time and how fast the product spoils, then turned into sentences from templates. No AI is used to write the advice, so it can never invent a number.

## Run it yourself

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/run_pipeline.py     # builds demo data, cleans it, loads data/shop.db
    streamlit run src/app.py       # opens the app, click "Try demo data"

Other scripts:

    python src/forecast.py         # model versus baseline
    python src/plot_forecast.py    # draws docs/forecast_check.png
    python src/advice.py           # forecast, stock alerts and slow movers for the demo shop
    python src/queries.py          # five business queries on the database

**Using a real shop's file:** it needs a date, a product and a quantity. A price column is optional. At least four weeks of sales are needed, and a year or more gives better results.

## Project structure

    src/generate_data.py   demo shop: 30 products, 12 months of daily sales
    src/make_messy.py      adds notebook-style errors on purpose
    src/clean.py           column mapper, cleaning, product matching
    src/build_db.py        SQLite database: products, sales, daily summary
    src/forecast.py        features, time-based split, model, baseline
    src/advice.py          stock alerts, slow movers, what-if, plain-language advice
    src/app.py             the Streamlit app
    src/run_pipeline.py    one command from raw data to database

## Honest limits

- The demo data is simulated. The patterns in it were put there on purpose, so the results show the method works, not how it will do in any particular shop.
- With one year of history the model has seen each month once, so its December boost is learned from a single December.
- Stock levels are typed in by the owner. The app does not track inventory.
- Slow-mover and stock alerts are rules on top of the forecast, so they are only as good as the sales records.

## Built with

Python, pandas, scikit-learn, SQLite, Streamlit.

## Next

Manual entry form, a notebook-page entry sheet, Google Sheets sync, reading photos of handwritten sales books, and a Power BI version of the dashboard.

## Author

Built by Mumba Mumba, a geomatics student learning data science by building. [GitHub](https://github.com/MumbaMumba789) · [LinkedIn](https://linkedin.com/in/mumba-mumba-393a2737a)
