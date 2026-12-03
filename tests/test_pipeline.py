"""Pipeline tests: Bronze, Silver and Gold built in memory from the fixture CSVs (no Cosmos, no Blob)."""

from collections import Counter

import pandas as pd
import pytest

import pipeline.cosmos_client as cosmos_client
import pipeline.run_pipeline as run_pipeline
from pipeline.bronze import FAMILIES, KEEP_COLUMNS, TRAIN_FILE, make_bronze, select_rows
from pipeline.gold import make_gold, make_model_gold
from pipeline.silver import make_silver

BATCH_ID = "20170816T000000Z"
INGESTED_AT = "2017-08-16T00:00:00+00:00"
METADATA = {"id", "source_file", "row_number", "batch_id", "ingested_at", "row"}


def fake_metrics():
    """A tiny metrics dict with the shape ml.train.train_and_report returns."""
    scores = {"MAE": 10.0, "RMSE": 12.0, "R2": 0.9, "WAPE": 0.1, "accuracy": 0.9}
    by_family = {"BEVERAGES": {"rows": 2, **scores}, "BREAD/BAKERY": {"rows": 2, **scores}}
    split = {"start": "2017-06-27", "end": "2017-07-30", "rows": 4}
    return {
        "split_dates": {"train": split, "validation": split, "test": split},
        "best_params": {"learning_rate": 0.05},
        "best_iteration": 100,
        "scores": {"validation": {"Model": scores}, "test": {"Model": scores}},
        "validation_by_family": by_family,
        "test_by_family": by_family,
        "test_beats_seasonal_naive": True,
        "validation_predictions": [
            {"date": "2017-06-27", "store_nbr": 1, "family": "BREAD/BAKERY", "actual": 100.0, "predicted": 110.5},
            {"date": "2017-06-27", "store_nbr": 2, "family": "DAIRY", "actual": 50.0, "predicted": 40.0},
        ],
    }


# --- Bronze ---


def test_bronze_keeps_only_the_five_families(sources):
    # Arrange: one train row of a family the pipeline does not use
    sources[TRAIN_FILE].append({**sources[TRAIN_FILE][0], "family": "AUTOMOTIVE"})

    # Act
    items = make_bronze(sources, BATCH_ID, INGESTED_AT)

    # Assert
    train_families = {item["row"]["family"] for item in items if item["source_file"] == TRAIN_FILE}
    assert train_families == set(FAMILIES)


def test_bronze_items_carry_metadata_and_the_original_text_values(sources):
    # Act
    items = make_bronze(sources, BATCH_ID, INGESTED_AT)

    # Assert: metadata on every item, and row_number points back to the unchanged source row
    for item in items:
        assert set(item) == METADATA
        assert item["batch_id"] == BATCH_ID and item["ingested_at"] == INGESTED_AT
        assert item["id"] == f"{item['source_file']}-{item['row_number']}"
        source_row = sources[item["source_file"]][item["row_number"] - 1]
        expected = {column: source_row[column] for column in KEEP_COLUMNS[item["source_file"]]}
        assert item["row"] == expected
        assert all(isinstance(value, str) for value in item["row"].values())


def test_bronze_rejects_a_source_file_with_a_missing_column(sources):
    # Arrange: drop the sales column from every train row
    rows = [{k: v for k, v in row.items() if k != "sales"} for row in sources[TRAIN_FILE]]

    # Act + Assert
    with pytest.raises(ValueError, match="missing columns"):
        list(select_rows(TRAIN_FILE, rows))


# --- Silver ---


def test_bronze_and_silver_give_identical_ids_when_run_twice(sources):
    # Act: two runs on the same input, as two different batches
    bronze_1 = make_bronze(sources, BATCH_ID, INGESTED_AT)
    bronze_2 = make_bronze(sources, "another-batch", "2017-08-17T00:00:00+00:00")
    silver_1, _ = make_silver(bronze_1)
    silver_2, _ = make_silver(bronze_2)

    # Assert: same ids, so an upsert overwrites instead of duplicating
    assert [item["id"] for item in bronze_1] == [item["id"] for item in bronze_2]
    assert silver_1 == silver_2


def test_silver_has_one_row_per_valid_train_row(sources):
    # Act
    silver, quarantine = make_silver(make_bronze(sources, BATCH_ID, INGESTED_AT))

    # Assert: the joins did not multiply or drop rows
    assert quarantine == []
    assert len(silver) == len(sources[TRAIN_FILE])
    assert len({item["id"] for item in silver}) == len(silver)


# --- Gold ---


def test_gold_has_one_item_per_date_and_store_with_correct_totals(sources):
    # Arrange
    silver, _ = make_silver(make_bronze(sources, BATCH_ID, INGESTED_AT))
    table = pd.DataFrame(silver)

    # Act
    gold = make_gold(silver)

    # Assert
    assert len(gold) == len(table[["date", "store_nbr"]].drop_duplicates())
    assert len({item["id"] for item in gold}) == len(gold)
    groups = table.groupby(["date", "store_nbr"])
    for item in gold:
        rows = groups.get_group((item["date"], item["store_nbr"]))
        assert item["record_type"] == "daily_store_totals"
        assert item["id"] == f"{item['date']}_{item['store_nbr']}"
        assert item["total_sales"] == pytest.approx(rows["sales"].sum(), abs=0.01)
        assert item["total_promotions"] == rows["onpromotion"].sum()
        assert item["families_sold"] == (rows["sales"] > 0).sum()


def test_model_gold_has_metrics_summary_and_predictions_with_cosmos_safe_ids():
    # Arrange
    metrics = fake_metrics()

    # Act
    items = make_model_gold(metrics, BATCH_ID)

    # Assert: 2 splits x 2 families, 1 summary, 1 item per validation prediction
    counts = Counter(item["record_type"] for item in items)
    assert counts == {"model_family_metrics": 4, "model_summary": 1, "validation_prediction": 2}
    assert all("/" not in item["id"] for item in items)
    assert len({item["id"] for item in items}) == len(items)
    predictions = [item for item in items if item["record_type"] == "validation_prediction"]
    assert [item["error"] for item in predictions] == [10.5, -10.0]


# --- Cosmos client and pipeline wiring ---


def test_read_items_strips_the_fields_cosmos_adds(monkeypatch):
    # Arrange: a fake container returning an item with Cosmos system fields
    class FakeContainer:
        def read_all_items(self, max_item_count):
            """Return one item as Cosmos would."""
            return [{"id": "a", "sales": 1.0, "_rid": "x", "_etag": "y", "_ts": 1}]

    monkeypatch.setattr(cosmos_client, "get_container", lambda database, name: FakeContainer())

    # Act
    items = cosmos_client.read_items(database=None, name="silver")

    # Assert
    assert items == [{"id": "a", "sales": 1.0}]


class ZeroModel:
    """Stands in for the trained model: predicts 0 for every row."""

    def predict(self, features):
        """Return one zero per row."""
        return [0.0] * len(features)


def fake_cosmos(monkeypatch, sources):
    """Run the pipeline against an in-memory "Cosmos" with no real training.

    Returns (store, events): what each container holds, and every save, read and stage.
    """
    store, events = {}, []

    def save_items(database, name, items):
        """Keep the items in memory instead of Cosmos."""
        events.append(("save", name))
        store[name] = list(items)

    def read_items(database, name):
        """Return what was saved before, like Cosmos would."""
        events.append(("read", name))
        return store.get(name, [])

    def set_stage(database, stage, **fields):
        """Record the stage instead of saving it."""
        events.append(("stage", stage))

    monkeypatch.setattr(run_pipeline, "get_database", lambda: None)
    monkeypatch.setattr(run_pipeline, "read_source_files", lambda: sources)
    monkeypatch.setattr(run_pipeline, "save_items", save_items)
    monkeypatch.setattr(run_pipeline, "read_items", read_items)
    monkeypatch.setattr(run_pipeline, "set_stage", set_stage)
    monkeypatch.setattr(run_pipeline, "train_and_report", lambda data: fake_metrics())
    monkeypatch.setattr(run_pipeline, "read_drift_snapshots", lambda database: [])
    monkeypatch.setattr(run_pipeline, "load_trained_model", ZeroModel)
    return store, events


def test_run_pipeline_saves_each_layer_after_reading_the_previous_one(sources, monkeypatch):
    # Arrange
    store, events = fake_cosmos(monkeypatch, sources)

    # Act
    run_pipeline.main()

    # Assert: each layer is read back only after it was saved, and each step reports its stage
    assert events == [
        ("stage", "bronze"),
        ("save", "bronze"),
        ("stage", "silver"),
        ("read", "bronze"),
        ("save", "silver"),
        ("save", "quarantine"),
        ("stage", "training"),
        ("read", "silver"),
        ("stage", "gold"),
        ("save", "gold"),
        ("stage", "drift"),
        ("save", "monitoring"),
        ("stage", "complete"),
    ]
    assert len(store["silver"]) == len(sources[TRAIN_FILE])
    record_types = {item["record_type"] for item in store["gold"]}
    assert {"daily_store_totals", "model_summary"} <= record_types
    [snapshot] = store["monitoring"]
    assert snapshot["record_type"] == "drift_snapshot"


def test_run_pipeline_reports_failed_and_reraises(sources, monkeypatch):
    # Arrange: training breaks
    _, events = fake_cosmos(monkeypatch, sources)

    def broken_training(data):
        """Fail like a real training error would."""
        raise RuntimeError("boom")

    monkeypatch.setattr(run_pipeline, "train_and_report", broken_training)
    failures = []
    monkeypatch.setattr(run_pipeline, "set_failed", lambda database, error: failures.append(error))

    # Act / Assert
    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline.main()
    assert [str(error) for error in failures] == ["boom"]
    assert ("stage", "complete") not in events
