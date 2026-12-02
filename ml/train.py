"""Tune and evaluate a chronological sales forecasting model."""

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ml.baselines import (
    global_median_predictions,
    seasonal_naive_predictions,
    store_family_median_predictions,
)
from ml.features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    build_features,
)
from ml.load_silver import read_silver_from_cosmos
from ml.split import chronological_split

DEFAULT_INPUT = Path("ml/data/silver.csv")
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
TARGET_COLUMN = "sales"


def load_data(input_path: Path) -> pd.DataFrame:
    """Load the silver dataset from a CSV file, then validate it."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV was not found: {input_path}")
    return validate_data(pd.read_csv(input_path, parse_dates=["date"]))


def validate_data(data: pd.DataFrame) -> pd.DataFrame:
    """Check the silver table before training, wherever it came from."""
    required_columns = {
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
        "transactions",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing input columns: {sorted(missing_columns)}")
    if data.empty:
        raise ValueError("The silver dataset contains no rows.")
    if data.duplicated(["date", "store_nbr", "family"]).any():
        raise ValueError("Duplicate date/store_nbr/family keys were found.")
    if (
        data[TARGET_COLUMN].isna().any()
        or not np.isfinite(data[TARGET_COLUMN].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Sales targets must be present and finite.")
    if (data[TARGET_COLUMN] < 0).any():
        raise ValueError("Sales targets must be non-negative.")
    return data


def create_pipeline(params: dict[str, Any], max_iter: int) -> Pipeline:
    """Create the encoder, numeric imputer, and histogram gradient booster."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                ),
                list(CATEGORICAL_COLUMNS),
            ),
            (
                "numeric",
                SimpleImputer(strategy="median"),
                list(NUMERIC_COLUMNS),
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    categorical_mask = [True] * len(CATEGORICAL_COLUMNS) + [False] * len(
        NUMERIC_COLUMNS
    )
    regressor = HistGradientBoostingRegressor(
        **params,
        max_iter=max_iter,
        categorical_features=categorical_mask,
        early_stopping=False,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def search_parameters(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[dict[str, Any], int, float]:
    """Select model settings and iteration count using validation MAE."""
    choices = itertools.product(
        ("squared_error", "absolute_error", "poisson"),
        (0.03, 0.05, 0.1),
        (15, 31),
        (20, 50, 100),
        (1, 10),
    )
    combinations = list(choices)
    best_params: dict[str, Any] | None = None
    best_iteration = 0
    best_mae = float("inf")
    validation_values = y_validation.to_numpy(dtype=float)

    for index, values in enumerate(combinations, start=1):
        params = {
            "loss": values[0],
            "learning_rate": values[1],
            "max_leaf_nodes": values[2],
            "min_samples_leaf": values[3],
            "l2_regularization": values[4],
        }
        pipeline = create_pipeline(params, max_iter=1000)
        pipeline.fit(x_train, y_train)
        transformed_validation = pipeline.named_steps["preprocessor"].transform(
            x_validation
        )

        combo_best_mae = float("inf")
        combo_best_iteration = 0
        regressor = pipeline.named_steps["regressor"]
        for iteration, raw_prediction in enumerate(
            regressor.staged_predict(transformed_validation), start=1
        ):
            prediction = np.maximum(raw_prediction, 0.0)
            mae = float(np.mean(np.abs(validation_values - prediction)))
            if mae < combo_best_mae:
                combo_best_mae = mae
                combo_best_iteration = iteration

        if combo_best_mae < best_mae:
            best_params = params
            best_iteration = combo_best_iteration
            best_mae = combo_best_mae

        if index % 12 == 0 or index == len(combinations):
            print(
                f"  Completed {index}/{len(combinations)} combinations; "
                f"best validation MAE={best_mae:.4f}"
            )

    if best_params is None or best_iteration == 0:
        raise RuntimeError("Hyperparameter search did not produce a valid model.")
    return best_params, best_iteration, best_mae


def calculate_metrics(
    actual: pd.Series | np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """Calculate regression metrics for non-negative predictions."""
    actual_values = np.asarray(actual, dtype=float)
    predictions = np.maximum(np.asarray(predicted, dtype=float), 0.0)
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite.")
    total_sales = float(np.sum(actual_values))
    if total_sales == 0.0:
        raise ValueError("WAPE is undefined because total sales are zero.")
    return {
        "MAE": float(mean_absolute_error(actual_values, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predictions))),
        "R2": float(r2_score(actual_values, predictions)),
        "WAPE": float(np.sum(np.abs(actual_values - predictions)) / total_sales),
    }


def score_baselines(
    fit_df: pd.DataFrame, target_df: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Fit and score all baselines using the supplied fitting rows."""
    actual = target_df[TARGET_COLUMN]
    predictions = {
        "Seasonal naive": seasonal_naive_predictions(fit_df, target_df),
        "Store x family median": store_family_median_predictions(fit_df, target_df),
        "Global median": global_median_predictions(fit_df, target_df),
    }
    return {
        name: calculate_metrics(actual, prediction)
        for name, prediction in predictions.items()
    }


def make_comparison(
    validation_scores: dict[str, dict[str, float]],
    test_scores: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Build the final comparison sorted by validation and test MAE."""
    rows = []
    for name in validation_scores:
        validation = validation_scores[name]
        test = test_scores[name]
        rows.append(
            {
                "model": name,
                "val MAE": validation["MAE"],
                "val RMSE": validation["RMSE"],
                "val R2": validation["R2"],
                "test MAE": test["MAE"],
                "test RMSE": test["RMSE"],
                "test R2": test["R2"],
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["val MAE", "test MAE"], ascending=True, ignore_index=True
    )


def print_comparison(comparison: pd.DataFrame) -> None:
    """Print the requested final comparison table."""
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def main() -> None:
    """Run chronological tuning, evaluation, and artifact writing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("cosmos", "csv"),
        default="cosmos",
        help="Where to read Silver from (default: cosmos).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the silver CSV (default: ml/data/silver.csv).",
    )
    args = parser.parse_args()

    print(f"Step 1: Loading and validating silver data from {args.source}.")
    if args.source == "cosmos":
        data = validate_data(read_silver_from_cosmos())
    else:
        data = load_data(args.input)
    train_and_report(data)


def family_metrics(
    target_df: pd.DataFrame, prediction: np.ndarray
) -> dict[str, dict[str, float]]:
    """Return MAE, RMSE, R2, WAPE and accuracy (1 - WAPE) for each family."""
    scores = {}
    table = pd.DataFrame(
        {
            "family": target_df["family"].to_numpy(),
            "actual": target_df[TARGET_COLUMN].to_numpy(dtype=float),
            "predicted": prediction,
        }
    )
    for family, rows in table.groupby("family"):
        actual, predicted = rows["actual"].to_numpy(), rows["predicted"].to_numpy()
        total = float(actual.sum())
        wape = float(np.abs(actual - predicted).sum() / total) if total else None
        scores[str(family)] = {
            "rows": int(len(rows)),
            "MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": float(r2_score(actual, predicted)) if len(rows) > 1 else None,
            "WAPE": wape,
            "accuracy": None if wape is None else 1.0 - wape,
        }
    return scores


def train_and_report(data: pd.DataFrame) -> dict[str, Any]:
    """Split, tune, evaluate, save artifacts under ml/artifacts/ and return the metrics."""
    print("Step 2: Creating chronological train, validation, and test splits.")
    train_df, validation_df, test_df = chronological_split(data)
    train_features = build_features(train_df)
    validation_features = build_features(validation_df)
    y_train = train_df[TARGET_COLUMN]
    y_validation = validation_df[TARGET_COLUMN]

    print("Step 3: Searching validation settings using train-only fitting.")
    best_params, best_iteration, search_mae = search_parameters(
        train_features,
        y_train,
        validation_features,
        y_validation,
    )
    print(
        f"  Selected iteration={best_iteration}, "
        f"validation MAE={search_mae:.4f}, parameters={best_params}"
    )

    print("Step 4: Scoring validation with the selected model and baselines.")
    validation_model = create_pipeline(best_params, max_iter=best_iteration)
    validation_model.fit(train_features, y_train)
    validation_prediction = np.maximum(
        validation_model.predict(validation_features), 0.0
    )
    validation_scores = {
        "Model": calculate_metrics(y_validation, validation_prediction)
    }
    validation_scores.update(score_baselines(train_df, validation_df))

    print("Step 5: Fitting on train plus validation, then scoring test once.")
    fit_df = pd.concat([train_df, validation_df], ignore_index=True)
    fit_features = pd.concat([train_features, validation_features], ignore_index=True)
    final_model = create_pipeline(best_params, max_iter=best_iteration)
    final_model.fit(fit_features, fit_df[TARGET_COLUMN])
    test_features = build_features(test_df)
    test_prediction = np.maximum(final_model.predict(test_features), 0.0)
    test_scores = {"Model": calculate_metrics(test_df[TARGET_COLUMN], test_prediction)}
    test_scores.update(score_baselines(fit_df, test_df))

    comparison = make_comparison(validation_scores, test_scores)
    print("Step 6: Reporting validation and test results.")
    print_comparison(comparison)

    seasonal_mae = test_scores["Seasonal naive"]["MAE"]
    model_mae = test_scores["Model"]["MAE"]
    improvement = (seasonal_mae - model_mae) / seasonal_mae * 100.0
    if model_mae < seasonal_mae:
        print(
            "The model beats the seasonal naive baseline on test MAE "
            f"by {improvement:.2f}%."
        )
    else:
        print(
            "The model does not beat the seasonal naive baseline on test MAE "
            f"(difference: {improvement:.2f}%)."
        )

    family_mae = (
        pd.DataFrame(
            {
                "family": test_df["family"].to_numpy(),
                "absolute_error": np.abs(
                    test_df[TARGET_COLUMN].to_numpy(dtype=float) - test_prediction
                ),
            }
        )
        .groupby("family")["absolute_error"]
        .mean()
        .sort_index()
    )
    print("Model test MAE by family:")
    for family, mae in family_mae.items():
        print(f"  {family}: {mae:.4f}")

    print("Step 7: Saving the final model and reports under ml/artifacts/.")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, ARTIFACTS_DIR / "model.joblib")

    metrics = {
        "split_dates": {
            "train": {
                "start": train_df["date"].min().date().isoformat(),
                "end": train_df["date"].max().date().isoformat(),
                "rows": len(train_df),
            },
            "validation": {
                "start": validation_df["date"].min().date().isoformat(),
                "end": validation_df["date"].max().date().isoformat(),
                "rows": len(validation_df),
            },
            "test": {
                "start": test_df["date"].min().date().isoformat(),
                "end": test_df["date"].max().date().isoformat(),
                "rows": len(test_df),
            },
        },
        "features": list(FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_COLUMNS),
        "numeric_features": list(NUMERIC_COLUMNS),
        "best_params": best_params,
        "best_iteration": best_iteration,
        "scores": {
            "validation": validation_scores,
            "test": test_scores,
        },
        "validation_by_family": family_metrics(validation_df, validation_prediction),
        "test_by_family": family_metrics(test_df, test_prediction),
        "test_model_mae_by_family": {
            family: float(mae) for family, mae in family_mae.items()
        },
        "test_beats_seasonal_naive": model_mae < seasonal_mae,
        "test_seasonal_naive_mae_improvement_percent": float(improvement),
    }
    with (ARTIFACTS_DIR / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
        metrics_file.write("\n")
    comparison.to_csv(ARTIFACTS_DIR / "comparison.csv", index=False)
    print(f"  Saved model, metrics, and comparison to {ARTIFACTS_DIR}.")

    # Validation predictions go to the Gold layer (not into metrics.json, to keep it small).
    metrics["validation_predictions"] = [
        {
            "date": day.date().isoformat(),
            "store_nbr": int(store),
            "family": str(family),
            "actual": float(actual),
            "predicted": round(float(predicted), 2),
        }
        for day, store, family, actual, predicted in zip(
            validation_df["date"],
            validation_df["store_nbr"],
            validation_df["family"],
            validation_df[TARGET_COLUMN],
            validation_prediction,
        )
    ]
    return metrics


if __name__ == "__main__":
    main()
