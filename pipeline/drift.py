"""Drift: compare each pipeline run with the first run (the reference) and save a snapshot.

Data drift   PSI of sales, onpromotion and transactions, on 10 bins cut at the
             reference run's deciles. PSI < 0.10 OK, < 0.25 Warning, else Drift.
Model drift  MAE of the model the run just trained, on each week of the test period
             (rows with real sales), against the same week of the reference run.
             MAE change < +10% OK, < +25% Warning, else Drift.

The first run has nothing to compare with, so its statuses are NOT_ENOUGH_DATA.
Snapshots go to the Cosmos 'monitoring' container; the API's GET /metrics exports
the latest one for Prometheus. Nothing here trains or changes the model.
"""

import joblib
import numpy as np
import pandas as pd

from ml.features import build_features
from ml.split import TEST_END, TEST_START
from ml.train import ARTIFACTS_DIR
from pipeline.cosmos_client import MONITORING_CONTAINER, read_partition

RECORD_TYPE = "drift_snapshot"
FEATURES = ("sales", "onpromotion", "transactions")
BINS = 10
PSI_LIMITS = (0.10, 0.25)  # (warning from, drift from)
MAE_LIMITS = (0.10, 0.25)  # relative MAE increase: +10%, +25%
NOT_ENOUGH_DATA, OK, WARNING, DRIFT = -1, 0, 1, 2
EPSILON = 1e-4  # stands in for an empty bin, so PSI never divides by zero


def feature_values(data, feature):
    """Return the non-missing values of one feature; transactions once per store and day."""
    rows = data.drop_duplicates(["date", "store_nbr"]) if feature == "transactions" else data
    return pd.to_numeric(rows[feature], errors="coerce").dropna().to_numpy(dtype=float)


def bin_shares(values, edges):
    """Return the share of values in each bin: (-inf, e1], (e1, e2], ..., (e_last, inf)."""
    counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1)
    return (counts / max(len(values), 1)).tolist()


def profile(values):
    """Describe one feature (mean, decile cut points, bin shares) so later runs can compare."""
    if len(values) == 0:
        return {"mean": None, "edges": [], "shares": []}
    deciles = np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1])
    edges = np.unique(deciles).tolist()  # many equal values (zero promotions) merge bins
    return {"mean": float(values.mean()), "edges": edges, "shares": bin_shares(values, edges)}


def psi(expected, actual):
    """Population Stability Index between two lists of bin shares (0 = same distribution)."""
    expected = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(change, limits):
    """Map a PSI or a relative MAE change to OK / WARNING / DRIFT (NOT_ENOUGH_DATA if None)."""
    if change is None:
        return NOT_ENOUGH_DATA
    warning, drift = limits
    if change < warning:
        return OK
    return WARNING if change < drift else DRIFT


def relative_change(value, reference):
    """Return value / reference - 1, or None when there is no usable reference."""
    if value is None or not reference:
        return None
    return value / reference - 1


def weekly_mae(data, model):
    """Return the model's MAE on each week of the test period, using rows with real sales."""
    dates = pd.to_datetime(data["date"])
    rows = data.loc[dates.between(TEST_START, TEST_END) & data["sales"].notna()]
    if rows.empty:
        return []
    predicted = np.maximum(model.predict(build_features(rows)), 0.0)
    table = pd.DataFrame(
        {
            "date": pd.to_datetime(rows["date"]).to_numpy(),
            "error": np.abs(rows["sales"].to_numpy(dtype=float) - predicted),
        }
    )
    table["week"] = (table["date"] - TEST_START).dt.days // 7 + 1
    return [
        {
            "week": int(week),
            "start": group["date"].min().date().isoformat(),
            "end": group["date"].max().date().isoformat(),
            "rows": int(len(group)),
            "mae": float(group["error"].mean()),
        }
        for week, group in table.groupby("week")
    ]


def overall_mae(weeks):
    """Return the MAE over all test weeks (each week weighted by its rows), or None."""
    rows = sum(week["rows"] for week in weeks)
    return sum(week["mae"] * week["rows"] for week in weeks) / rows if rows else None


def compare_data(profiles, data, reference):
    """Return PSI, mean change and status per feature, against the reference run."""
    results = {}
    for feature in FEATURES:
        expected = reference["profiles"].get(feature) if reference else None
        current = profiles[feature]
        if not expected or expected["mean"] is None or current["mean"] is None:
            results[feature] = {"psi": None, "mean_change": None, "status": NOT_ENOUGH_DATA}
            continue
        shares = bin_shares(feature_values(data, feature), expected["edges"])
        value = psi(expected["shares"], shares)
        results[feature] = {
            "reference_mean": expected["mean"],
            "mean": current["mean"],
            "mean_change": relative_change(current["mean"], expected["mean"]),
            "psi": value,
            "status": status(value, PSI_LIMITS),
        }
    return results


def compare_model(weeks, test_mae, reference):
    """Return the MAE change and status, overall and per test week, against the reference run."""
    reference_weeks = {w["week"]: w["mae"] for w in reference["weekly_mae"]} if reference else {}
    baseline = reference["test_mae"] if reference else None
    per_week = []
    for week in weeks:
        change = relative_change(week["mae"], reference_weeks.get(week["week"]))
        per_week.append(
            {
                "week": week["week"],
                "mae": week["mae"],
                "baseline_mae": reference_weeks.get(week["week"]),
                "change": change,
                "status": status(change, MAE_LIMITS),
            }
        )
    change = relative_change(test_mae, baseline)
    return {
        "mae": test_mae,
        "baseline_mae": baseline,
        "change": change,
        "status": status(change, MAE_LIMITS),
        "weeks": per_week,
    }


def pick_reference(snapshots, batch_id):
    """Return the oldest snapshot from another run (the first run), or None."""
    earlier = [item for item in snapshots if item.get("batch_id") != batch_id]
    return min(earlier, key=lambda item: item["run_at"]) if earlier else None


def make_drift_snapshot(data, model, snapshots, batch_id, run_at):
    """Build this run's drift snapshot: its own profile plus the comparison with the first run.

    data is this run's Silver table, model the model this run trained, snapshots the
    snapshots already in Cosmos. The profile is kept so this run can be a reference.
    """
    reference = pick_reference(snapshots, batch_id)
    profiles = {feature: profile(feature_values(data, feature)) for feature in FEATURES}
    weeks = weekly_mae(data, model)
    test_mae = overall_mae(weeks)
    return {
        "id": f"drift_{batch_id}",
        "record_type": RECORD_TYPE,
        "batch_id": batch_id,
        "run_at": run_at,
        "reference_batch_id": reference["batch_id"] if reference else batch_id,
        "profiles": profiles,
        "weekly_mae": weeks,
        "test_mae": test_mae,
        "data_drift": compare_data(profiles, data, reference),
        "model_drift": compare_model(weeks, test_mae, reference),
    }


def read_drift_snapshots(database):
    """Return every drift snapshot saved by earlier runs ([] before the first run)."""
    return read_partition(database, MONITORING_CONTAINER, RECORD_TYPE)


def load_trained_model():
    """Load the model train_and_report() just saved (the one the API will serve)."""
    return joblib.load(ARTIFACTS_DIR / "model.joblib")