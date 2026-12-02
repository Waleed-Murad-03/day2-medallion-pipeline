"""Feature construction for the sales forecasting model."""

import pandas as pd

FEATURE_COLUMNS = (
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "is_payday",
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
    "cluster",
    "onpromotion",
    "is_holiday",
)

CATEGORICAL_COLUMNS = (
    "store_nbr",
    "family",
    "city",
    "state",
    "store_type",
)

NUMERIC_COLUMNS = (
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "is_payday",
    "cluster",
    "onpromotion",
    "is_holiday",
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build target-independent calendar and store features."""
    required_columns = {
        "date",
        "store_nbr",
        "family",
        "city",
        "state",
        "store_type",
        "cluster",
        "onpromotion",
        "is_holiday",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing feature columns: {sorted(missing_columns)}")

    dates = pd.to_datetime(df["date"], errors="raise")
    features = pd.DataFrame(index=df.index)
    features["day_of_week"] = dates.dt.dayofweek.astype("int8")
    features["day_of_month"] = dates.dt.day.astype("int8")
    features["is_weekend"] = dates.dt.dayofweek.isin((5, 6)).astype("int8")
    features["is_payday"] = (
        (dates.dt.day == 15) | dates.dt.is_month_end
    ).astype("int8")

    for column in CATEGORICAL_COLUMNS:
        features[column] = df[column]

    features["cluster"] = pd.to_numeric(df["cluster"], errors="raise")
    features["onpromotion"] = pd.to_numeric(df["onpromotion"], errors="raise")
    features["is_holiday"] = pd.to_numeric(
        df["is_holiday"], errors="raise"
    ).astype("int8")

    features = features.loc[:, FEATURE_COLUMNS]
    assert "sales" not in features.columns
    assert "transactions" not in features.columns
    assert "id" not in features.columns
    return features
