from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

DEFAULT_RETAIL_DATA = [
    {
        "Invoice": "489434",
        "StockCode": "85048",
        "Description": "15CM CHRISTMAS GLASS BALL 20 LIGHTS",
        "Quantity": 12,
        "Price": 6.95,
        "Country": "United Kingdom",
        "Status": "Delivered",
        "StockOnHand": 45,
    },
    {
        "Invoice": "489434",
        "StockCode": "79323P",
        "Description": "PINK CHERRY LIGHTS",
        "Quantity": 12,
        "Price": 6.75,
        "Country": "United Kingdom",
        "Status": "Delivered",
        "StockOnHand": 18,
    },
    {
        "Invoice": "489435",
        "StockCode": "22350",
        "Description": "CAT BOWL",
        "Quantity": 12,
        "Price": 2.55,
        "Country": "United Kingdom",
        "Status": "Shipped",
        "StockOnHand": 120,
    },
    {
        "Invoice": "489436",
        "StockCode": "21754",
        "Description": "HOME BUILDING BLOCK WORD",
        "Quantity": 3,
        "Price": 5.95,
        "Country": "France",
        "Status": "Processing",
        "StockOnHand": 0,
    },
    {
        "Invoice": "489437",
        "StockCode": "22111",
        "Description": "SCOTTIE DOG HOT WATER BOTTLE",
        "Quantity": 6,
        "Price": 4.95,
        "Country": "Germany",
        "Status": "Cancelled",
        "StockOnHand": 32,
    },
]

_RETAIL_DF: pd.DataFrame | None = None


def load_retail_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    global _RETAIL_DF
    if csv_path is not None:
        path = Path(csv_path)
        if path.exists():
            _RETAIL_DF = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str})
            return _RETAIL_DF
    if _RETAIL_DF is None:
        _RETAIL_DF = pd.DataFrame(DEFAULT_RETAIL_DATA)
    return _RETAIL_DF


def set_retail_data(df: pd.DataFrame) -> None:
    global _RETAIL_DF
    _RETAIL_DF = df.copy()


@tool
def check_order_status(order_id: str) -> str:
    """Look up the status and items of a customer order by its Invoice / order ID."""
    cleaned_id = str(order_id).strip()
    if not cleaned_id:
        return "Please provide a valid order ID."

    df = load_retail_data()
    matches = df[df["Invoice"].astype(str).str.strip().str.upper() == cleaned_id.upper()]
    if matches.empty:
        return f"No order found with ID '{cleaned_id}'."

    status = str(matches.iloc[0].get("Status", "Unknown"))
    country = str(matches.iloc[0].get("Country", "Unknown"))
    items = []
    for _, row in matches.iterrows():
        desc = row.get("Description", "Unknown item")
        qty = row.get("Quantity", 0)
        price = row.get("Price", 0.0)
        items.append(f"{desc} (qty: {qty}, price: {price})")

    items_text = "; ".join(items)
    return f"Order {cleaned_id} | Status: {status} | Country: {country} | Items: {items_text}"


@tool
def check_inventory(product_query: str) -> str:
    """Check current stock availability for a product by StockCode or product description."""
    cleaned_query = str(product_query).strip()
    if not cleaned_query:
        return "Please provide a product name or stock code."

    df = load_retail_data()
    upper_query = cleaned_query.upper()
    code_match = df[df["StockCode"].astype(str).str.strip().str.upper() == upper_query]
    if code_match.empty:
        desc_series = df["Description"].astype(str).str.upper()
        matches = df[desc_series.str.contains(upper_query, regex=False, na=False)]
    else:
        matches = code_match

    if matches.empty:
        return f"No inventory record found for '{cleaned_query}'."

    unique_items = matches.drop_duplicates(subset=["StockCode"])
    lines = []
    for _, row in unique_items.iterrows():
        code = row.get("StockCode", "N/A")
        desc = row.get("Description", "Unknown")
        stock = int(row.get("StockOnHand", 0))
        availability = "In stock" if stock > 0 else "Out of stock"
        lines.append(f"{desc} (StockCode: {code}) - {availability} ({stock} units)")

    return "\n".join(lines)


def get_retail_tools() -> list:
    return [check_order_status, check_inventory]
