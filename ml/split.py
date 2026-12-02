"""Chronological train, validation, and test splitting."""

import pandas as pd

TRAIN_START = pd.Timestamp("2017-03-01")
TRAIN_END = pd.Timestamp("2017-06-26")
VALIDATION_START = pd.Timestamp("2017-06-27")
VALIDATION_END = pd.Timestamp("2017-07-30")
TEST_START = pd.Timestamp("2017-07-31")
TEST_END = pd.Timestamp("2017-08-15")


def chronological_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows into the specified chronological date ranges."""
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")

    train = data.loc[data["date"].between(TRAIN_START, TRAIN_END)].copy()
    validation = data.loc[
        data["date"].between(VALIDATION_START, VALIDATION_END)
    ].copy()
    test = data.loc[data["date"].between(TEST_START, TEST_END)].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Train, validation, and test splits must not be empty.")

    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()
    expected_ranges = (
        (train, TRAIN_START, TRAIN_END, 31_860),
        (validation, VALIDATION_START, VALIDATION_END, 9_180),
        (test, TEST_START, TEST_END, 4_320),
    )
    for split, expected_start, expected_end, expected_rows in expected_ranges:
        if (
            split["date"].min() != expected_start
            or split["date"].max() != expected_end
            or len(split) != expected_rows
        ):
            raise ValueError(
                "Unexpected split contents: expected "
                f"{expected_start.date()} to {expected_end.date()} "
                f"with {expected_rows} rows, got {len(split)} rows from "
                f"{split['date'].min().date()} to {split['date'].max().date()}."
            )

    return train, validation, test
