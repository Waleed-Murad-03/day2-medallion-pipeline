"""Cut data/sample/ down to the small CSVs the tests use (data/ is not in git, so CI has none).

- train_small.csv: stores 1 and 2, the five pipeline FAMILIES, all 168 days
  (2 x 5 x 168 = 1,680 rows), so the train, validation and test periods all exist.
- transactions_small.csv: stores 1 and 2.
- stores.csv, holidays_events.csv: copied whole (the API needs every store).

Values are read and written as text, so they stay exactly as in the sample.
Run from the repo root after pipeline/make_sample.py: python tests/fixtures/make_fixtures.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample"
FIXTURES = Path(__file__).resolve().parent
STORES = ["1", "2"]
FAMILIES = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY"]  # pipeline.bronze.FAMILIES


def read_sample(name):
    """Read a sample CSV with every value as text."""
    return pd.read_csv(SAMPLE / name, dtype=str, keep_default_na=False)


def write_fixture(table, name):
    """Write one fixture CSV and print its size."""
    table.to_csv(FIXTURES / name, index=False, lineterminator="\n")
    print(f"{name}: {len(table):,} rows")


def main():
    """Write the four fixture files."""
    train = read_sample("train_300k.csv")
    keep = train["store_nbr"].isin(STORES) & train["family"].isin(FAMILIES)
    write_fixture(train[keep], "train_small.csv")

    transactions = read_sample("transactions.csv")
    write_fixture(transactions[transactions["store_nbr"].isin(STORES)], "transactions_small.csv")

    write_fixture(read_sample("stores.csv"), "stores.csv")
    write_fixture(read_sample("holidays_events.csv"), "holidays_events.csv")


if __name__ == "__main__":
    main()
