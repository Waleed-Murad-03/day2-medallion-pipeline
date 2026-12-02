"""Silver: validate, type and join the Bronze rows (PROJECT_CONTEXT.md section 5.1).

Each source file is validated on its own first, so every bad row can be traced
to its file and row number. Bad rows go to quarantine with the reason. The valid
train rows are then joined with stores, holidays, oil and transactions.

To save Silver as a CSV from the local sample, without Blob or Cosmos:
    python -m pipeline.silver   -> data/sample/silver.csv
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from pipeline.bronze import SOURCE_FILES, make_bronze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"

TRAIN_FILE = "train_100k.csv"

SILVER_COLUMNS = [
    "id",
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion",
    "city",
    "state",
    "store_type",
    "cluster",
    "is_holiday",
    "oil_price",
    "transactions",
]

# Required columns of each source file and their types. "optional_float" may be
# empty: oil has missing prices, which are filled later.
SCHEMAS = {
    "train_100k.csv": {
        "date": "date",
        "store_nbr": "int",
        "family": "text",
        "sales": "float",
        "onpromotion": "int",
    },
    "stores.csv": {
        "store_nbr": "int",
        "city": "text",
        "state": "text",
        "type": "text",
        "cluster": "int",
    },
    "oil.csv": {"date": "date", "dcoilwtico": "optional_float"},
    "transactions.csv": {"date": "date", "store_nbr": "int", "transactions": "int"},
    "holidays_events.csv": {
        "date": "date",
        "type": "text",
        "locale": "text",
        "locale_name": "text",
        "transferred": "bool",
    },
}

# Columns that identify a row. A duplicate would double rows in the joins.
KEYS = {
    "train_100k.csv": ["date", "store_nbr", "family"],
    "stores.csv": ["store_nbr"],
    "oil.csv": ["date"],
    "transactions.csv": ["date", "store_nbr"],
}

NON_NEGATIVE = ["sales", "onpromotion", "transactions", "dcoilwtico"]

# Holiday types that make the day a day off. "Work Day" is a Saturday worked to
# make up a Bridge day, and "Event" (e.g. Black Friday) is a normal working day.
DAY_OFF_TYPES = ["Holiday", "Transfer", "Additional", "Bridge"]


def bronze_tables(bronze_items):
    """Rebuild each source file as a table of text values, keeping its row numbers."""
    rows_by_file = {}
    for item in bronze_items:
        row = {**item["row"], "row_number": item["row_number"]}
        rows_by_file.setdefault(item["source_file"], []).append(row)
    return {name: pd.DataFrame(rows) for name, rows in rows_by_file.items()}


def flag(errors, mask, code, detail):
    """Record an error on the rows in mask that have no error yet (the first error wins)."""
    new = mask & errors["error_code"].isna()
    errors.loc[new, "error_code"] = code
    errors.loc[new, "error_detail"] = detail[new] if isinstance(detail, pd.Series) else detail


def type_columns(table, schema, errors):
    """Convert the text columns to their types and flag values that cannot be converted."""
    missing = [column for column in schema if column not in table.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    typed = pd.DataFrame(index=table.index)
    for column, kind in schema.items():
        text = table[column].astype(str).str.strip()
        empty = text == ""
        bad_value = f"{column} has an invalid value: '" + text + "'"
        if kind != "optional_float":
            flag(errors, empty, "missing_value", f"{column} is empty")

        if kind == "date":
            typed[column] = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
            flag(errors, typed[column].isna(), "invalid_date", bad_value)
        elif kind in ("int", "float", "optional_float"):
            typed[column] = pd.to_numeric(text, errors="coerce")
            flag(errors, typed[column].isna() & ~empty, "invalid_number", bad_value)
            if kind == "int":
                flag(errors, typed[column] % 1 != 0, "invalid_number", bad_value)
        elif kind == "bool":
            typed[column] = text == "True"
            flag(errors, ~text.isin(["True", "False"]), "invalid_value", bad_value)
        else:
            typed[column] = text
    return typed


def validate(table, source_file, store_numbers=None):
    """Type one source table and check its rules. Return (valid typed rows, quarantine items)."""
    errors = pd.DataFrame({"error_code": None, "error_detail": None}, index=table.index)
    typed = type_columns(table, SCHEMAS[source_file], errors)

    for column in NON_NEGATIVE:
        if column in typed.columns:
            flag(errors, typed[column] < 0, "negative_value", f"{column} is negative")

    if store_numbers is not None and "store_nbr" in typed.columns:
        unknown = ~typed["store_nbr"].isin(store_numbers)
        flag(errors, unknown, "unknown_store", "store_nbr is not in stores.csv")

    if source_file in KEYS:
        still_valid = errors["error_code"].isna()
        key = KEYS[source_file]
        duplicate = typed[key].duplicated(keep=False) & still_valid
        flag(errors, duplicate, "duplicate_key", f"more than one row for {'+'.join(key)}")

    bad = errors["error_code"].notna()
    quarantine = [
        {
            "id": f"{source_file}-{row['row_number']}",
            "source_file": source_file,
            "error_code": errors.at[index, "error_code"],
            "error_detail": errors.at[index, "error_detail"],
            "original_row": row.drop(labels="row_number").to_dict(),
        }
        for index, row in table[bad].iterrows()
    ]

    valid = typed[~bad].copy()
    for column, kind in SCHEMAS[source_file].items():
        if kind == "int":
            valid[column] = valid[column].astype(int)
    return valid, quarantine


def holiday_days(holidays, stores):
    """Return the (date, store_nbr) pairs that are a day off for that store.

    National days off apply to every store, regional ones to stores in that
    state, local ones to stores in that city. Transferred holidays are skipped:
    that date was a normal day, and the day off is the matching "Transfer" row.
    """
    days_off = holidays[holidays["type"].isin(DAY_OFF_TYPES) & ~holidays["transferred"]]
    national = days_off[days_off["locale"] == "National"][["date"]].merge(
        stores[["store_nbr"]], how="cross"
    )
    regional = days_off[days_off["locale"] == "Regional"].merge(
        stores, left_on="locale_name", right_on="state"
    )
    local = days_off[days_off["locale"] == "Local"].merge(
        stores, left_on="locale_name", right_on="city"
    )
    pairs = [part[["date", "store_nbr"]] for part in (national, regional, local)]
    return pd.concat(pairs).drop_duplicates()


def daily_oil_prices(oil, dates):
    """Give every date an oil price: oil has weekdays only and some gaps, so forward-fill then back-fill."""
    all_dates = pd.date_range(min(oil["date"].min(), dates.min()), dates.max())
    prices = oil.set_index("date")["dcoilwtico"].reindex(all_dates).ffill().bfill()
    return prices.rename("oil_price").rename_axis("date").reset_index()


def family_id(family):
    """Make the family safe for a Cosmos id: BREAD/BAKERY -> BREAD-BAKERY."""
    return family.str.replace("/", "-").str.replace(" ", "-")


def join_tables(train, stores, holidays, oil, transactions):
    """Join the valid train rows with the other sources into the Silver columns."""
    table = train.merge(
        stores.rename(columns={"type": "store_type"}),
        on="store_nbr",
        how="left",
        validate="many_to_one",
    )

    holiday_pairs = holiday_days(holidays, stores).assign(is_holiday=True)
    table = table.merge(holiday_pairs, on=["date", "store_nbr"], how="left")
    table["is_holiday"] = table["is_holiday"].notna()

    table = table.merge(daily_oil_prices(oil, table["date"]), on="date", how="left")
    table = table.merge(
        transactions, on=["date", "store_nbr"], how="left", validate="many_to_one"
    )
    table["transactions"] = table["transactions"].astype("Int64")

    day = table["date"].dt.strftime("%Y-%m-%d")
    table["id"] = day + "_" + table["store_nbr"].astype(str) + "_" + family_id(table["family"])
    table["date"] = day
    return table[SILVER_COLUMNS]


def to_items(table):
    """Convert a table to JSON-ready dicts (missing values become null)."""
    return json.loads(table.to_json(orient="records"))


def make_silver(bronze_items):
    """Return (silver items, quarantine items) built from the Bronze items."""
    tables = bronze_tables(bronze_items)

    stores, quarantine = validate(tables["stores.csv"], "stores.csv")
    store_numbers = stores["store_nbr"]
    train, bad = validate(tables[TRAIN_FILE], TRAIN_FILE, store_numbers)
    quarantine += bad
    transactions, bad = validate(tables["transactions.csv"], "transactions.csv", store_numbers)
    quarantine += bad
    oil, bad = validate(tables["oil.csv"], "oil.csv")
    quarantine += bad
    holidays, bad = validate(tables["holidays_events.csv"], "holidays_events.csv")
    quarantine += bad

    silver = join_tables(train, stores, holidays, oil, transactions)
    return to_items(silver), quarantine


def main():
    """Build Silver from the local sample files and save it as data/sample/silver.csv."""
    sources = {}
    for name in SOURCE_FILES:
        with open(SAMPLE / name, encoding="utf-8-sig", newline="") as file:
            sources[name] = list(csv.DictReader(file))

    ingested_at = datetime.now(timezone.utc).isoformat()
    silver, quarantine = make_silver(make_bronze(sources, "local", ingested_at))
    pd.DataFrame(silver).to_csv(SAMPLE / "silver.csv", index=False, lineterminator="\n")
    print(f"silver.csv: {len(silver):,} rows ({len(quarantine):,} rows quarantined)")


if __name__ == "__main__":
    main()
