"""Baseline predictions fitted only from the supplied training rows."""

import numpy as np
import pandas as pd


def seasonal_naive_predictions(
    fit_df: pd.DataFrame, target_df: pd.DataFrame
) -> np.ndarray:
    """Predict from the latest fitted sales value with the same weekday."""
    if fit_df.empty:
        raise ValueError("Seasonal naive baseline requires fitting rows.")

    fit = fit_df.loc[:, ["date", "store_nbr", "family", "sales"]].copy()
    fit["date"] = pd.to_datetime(fit["date"], errors="raise")
    origin = fit["date"].max()
    fit = fit.loc[fit["date"] <= origin].copy()
    fit["weekday"] = fit["date"].dt.dayofweek
    latest = fit.sort_values("date").drop_duplicates(
        ["store_nbr", "family", "weekday"], keep="last"
    )
    lookup = {
        (row.store_nbr, row.family, row.weekday): float(row.sales)
        for row in latest.itertuples(index=False)
    }

    target_dates = pd.to_datetime(target_df["date"], errors="raise")
    keys = zip(
        target_df["store_nbr"],
        target_df["family"],
        target_dates.dt.dayofweek,
    )
    try:
        predictions = np.asarray([lookup[key] for key in keys], dtype=float)
    except KeyError as error:
        raise ValueError(
            f"No seasonal-naive history is available for key {error.args[0]}."
        ) from error
    return np.maximum(predictions, 0.0)


def store_family_median_predictions(
    fit_df: pd.DataFrame, target_df: pd.DataFrame
) -> np.ndarray:
    """Predict each series using its fitting-data median."""
    medians = fit_df.groupby(["store_nbr", "family"])["sales"].median()
    keys = pd.MultiIndex.from_frame(target_df[["store_nbr", "family"]])
    predictions = medians.reindex(keys)
    if predictions.isna().any():
        missing = keys[predictions.isna()].tolist()
        raise ValueError(f"Missing fitting medians for store-family keys: {missing}")
    return np.maximum(predictions.to_numpy(dtype=float), 0.0)


def global_median_predictions(
    fit_df: pd.DataFrame, target_df: pd.DataFrame
) -> np.ndarray:
    """Predict every row using the fitting-data global median."""
    if fit_df.empty:
        raise ValueError("Global median baseline requires fitting rows.")
    prediction = float(fit_df["sales"].median())
    return np.full(len(target_df), max(prediction, 0.0), dtype=float)
