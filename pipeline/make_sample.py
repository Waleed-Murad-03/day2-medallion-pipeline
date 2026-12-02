"""Create the fixed ~300k sample in data/sample/ (PROJECT_CONTEXT.md section 4.1).

train.csv is sorted by date, store_nbr, family and cut to its last 168 full days
(168 x 1,782 = 299,376 rows), so no day is missing stores or families.
oil, transactions and holidays_events are cut to the same date range; stores is
kept whole. Values are read and written as text, so they stay exactly as in the
Kaggle files.

Run from the repo root: python pipeline/make_sample.py
"""

import shutil
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
SAMPLE = DATA / "sample"
SAMPLE_DAYS = 168
TRAIN_FILE = "train_300k.csv"
FILES_CUT_BY_DATE = ["oil.csv", "transactions.csv", "holidays_events.csv"]


def read_raw(name):
    """Read a raw CSV with every value as text."""
    return pd.read_csv(RAW / name, dtype=str, keep_default_na=False)


def write_sample(table, name):
    """Write one sample CSV and print its size."""
    table.to_csv(SAMPLE / name, index=False, lineterminator="\n")
    print(f"{name}: {len(table):,} rows")


def sort_key(column):
    """Sort store_nbr as a number (2 before 10) and every other column as text."""
    return column.astype(int) if column.name == "store_nbr" else column


def main():
    """Write the five sample files."""
    SAMPLE.mkdir(parents=True, exist_ok=True)

    train = read_raw("train.csv").sort_values(["date", "store_nbr", "family"], key=sort_key)
    first_date = train["date"].drop_duplicates().iloc[-SAMPLE_DAYS]
    train = train[train["date"] >= first_date]
    last_date = train["date"].iloc[-1]
    write_sample(train, TRAIN_FILE)
    print(f"   dates {first_date} to {last_date} ({SAMPLE_DAYS} days)")

    for name in FILES_CUT_BY_DATE:
        table = read_raw(name)
        write_sample(table[table["date"].between(first_date, last_date)], name)

    shutil.copy(RAW / "stores.csv", SAMPLE / "stores.csv")
    print("stores.csv: copied unchanged")


if __name__ == "__main__":
    main()
