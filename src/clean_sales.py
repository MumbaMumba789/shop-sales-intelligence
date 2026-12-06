from pathlib import Path

import pandas as pd


PRODUCT_ALIASES = {
    "water 500ml": "bottled water",
    "bottld water": "bottled water",
    "bred loaf": "bread loaf",
    "tomato 1kg": "tomatoes 1kg",
    "tomatos 1kg": "tomatoes 1kg",
    "milk": "milk 1l",
    "softdrink 2l": "soft drink 2l",
    "mealie meal 5kg": "maize meal 5kg",
    "maizemeal 5kg": "maize meal 5kg",
    "suger 1kg": "sugar 1kg",
    "toilet paper 4pk": "toilet paper 4-pack",
    "toilet paper": "toilet paper 4-pack",
    "washing powder": "washing powder 1kg",
    "wash powder 1kg": "washing powder 1kg",
    "cooking oil": "cooking oil 1l",
    "oil 1l": "cooking oil 1l",
    "cookin oil 1l": "cooking oil 1l",
    "eggs tray": "eggs tray of 30",
    "egs tray of 30": "eggs tray of 30",
}


def clean_sales(
    sales: pd.DataFrame, products: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean messy transaction rows and enrich them with the product catalog."""
    data = sales.copy()
    report = {"input_rows": len(data)}

    duplicate_ids = data["transaction_id"].duplicated(keep="first")
    report["duplicate_transaction_ids_removed"] = int(duplicate_ids.sum())
    data = data.loc[~duplicate_ids].copy()

    timestamps = pd.to_datetime(data["timestamp"], errors="coerce")
    valid_timestamps = timestamps.notna()
    report["invalid_timestamps_removed"] = int((~valid_timestamps).sum())
    data = data.loc[valid_timestamps].copy()
    timestamps = timestamps.loc[valid_timestamps]
    original_dates = data["date"].astype("string").str.strip()
    report["dates_rebuilt_from_timestamp"] = int(
        original_dates.ne(timestamps.dt.strftime("%Y-%m-%d")).sum()
    )
    data["timestamp"] = timestamps.dt.strftime("%Y-%m-%d %H:%M:%S")
    data["date"] = timestamps.dt.strftime("%Y-%m-%d")

    product_names = data["product_name"].astype("string").str.strip().str.casefold()
    product_names = product_names.replace(PRODUCT_ALIASES)
    catalog_names = products["product_name"].astype("string").str.strip()
    product_lookup = dict(
        zip(catalog_names.str.casefold(), catalog_names, strict=True)
    )
    data["product_name"] = product_names.map(product_lookup)
    unknown_products = data["product_name"].isna()
    if unknown_products.any():
        names = sorted(sales.loc[data.index[unknown_products], "product_name"].dropna().unique())
        raise ValueError(f"Product names not found in catalog: {names}")

    quantity = pd.to_numeric(data["quantity"], errors="coerce")
    report["missing_or_invalid_quantities_removed"] = int(quantity.isna().sum())
    valid_quantity = quantity.notna() & quantity.gt(0) & quantity.mod(1).eq(0)
    positive_quantity = quantity.loc[quantity.notna() & quantity.gt(0)]
    if not positive_quantity.empty:
        upper_fence = (
            positive_quantity.quantile(0.75)
            + 1.5
            * (
                positive_quantity.quantile(0.75)
                - positive_quantity.quantile(0.25)
            )
        )
        outliers = quantity.gt(upper_fence)
    else:
        outliers = pd.Series(False, index=data.index)
    report["nonpositive_or_fractional_quantities_removed"] = int(
        (quantity.notna() & ~valid_quantity & ~outliers).sum()
    )
    report["quantity_outliers_removed"] = int(
        (valid_quantity & outliers).sum()
    )
    data = data.loc[valid_quantity & ~outliers].copy()
    data["quantity"] = quantity.loc[data.index].astype("int64")

    price_text = data["unit_price"].astype("string").str.strip()
    parsed_prices = pd.to_numeric(
        price_text.str.replace(r"[$,]", "", regex=True), errors="coerce"
    )
    catalog_prices = products.assign(
        product_name=products["product_name"].astype("string").str.strip()
    ).set_index("product_name")["selling_price"]
    expected_prices = data["product_name"].map(catalog_prices)
    report["missing_or_invalid_prices_filled"] = int(parsed_prices.isna().sum())
    data["unit_price"] = parsed_prices.fillna(expected_prices)
    if data["unit_price"].isna().any():
        raise ValueError("Some unit prices could not be parsed or recovered from the catalog")

    data["discount"] = pd.to_numeric(data["discount"], errors="coerce")
    valid_discounts = (
        data["discount"].notna()
        & data["discount"].ge(0)
        & data["discount"].le(data["unit_price"])
    )
    report["invalid_discounts_removed"] = int((~valid_discounts).sum())
    data = data.loc[valid_discounts].copy()

    report["missing_payment_methods_filled"] = int(data["payment_method"].isna().sum())
    data["payment_method"] = data["payment_method"].fillna("Unknown").astype("string").str.strip()
    data["promo_flag"] = pd.to_numeric(data["promo_flag"], errors="raise").astype("int64")

    product_details = products[["product_name", "product_id", "category"]].copy()
    data = data.merge(product_details, on="product_name", how="left", validate="many_to_one")
    data["revenue"] = data["quantity"] * (data["unit_price"] - data["discount"])
    data = data[
        [
            "transaction_id",
            "timestamp",
            "date",
            "product_id",
            "product_name",
            "category",
            "quantity",
            "unit_price",
            "discount",
            "promo_flag",
            "payment_method",
            "revenue",
        ]
    ].sort_values(["timestamp", "transaction_id"], ignore_index=True)

    report["output_rows"] = len(data)
    return data, report


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    sales = pd.read_csv(data_dir / "sales_messy.csv")
    products = pd.read_csv(data_dir / "products.csv")
    cleaned, report = clean_sales(sales, products)
    output_path = data_dir / "sales_clean.csv"
    cleaned.to_csv(output_path, index=False)
    print(f"Saved cleaned sales: {output_path}")
    print(pd.Series(report).to_string())


if __name__ == "__main__":
    main()
