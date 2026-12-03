"""GET /metrics tests: API traffic, and the Cosmos state with Cosmos faked (no Docker)."""

import pytest
from prometheus_client.parser import text_string_to_metric_families

import app.monitoring as monitoring
from pipeline import drift

STATUS_ITEM = {
    "id": "pipeline_status",
    "record_type": "pipeline_status",
    "stage": "complete",
    "updated_at": "2026-12-03T10:30:00+00:00",
    "last_success_at": "2026-12-03T10:30:00+00:00",
    "last_duration_seconds": 900.0,
}


def summary(version, mae):
    """A gold model_summary item with the shape pipeline/gold.py writes."""
    scores = {"MAE": mae, "RMSE": mae * 1.5, "R2": 0.9, "WAPE": 0.16}
    return {
        "record_type": "model_summary",
        "model_version": version,
        "validation_scores": {"Model": scores, "Seasonal naive": {**scores, "MAE": 380.0}},
        "test_scores": {"Model": scores, "Seasonal naive": {**scores, "MAE": 490.0}},
    }


def family(version, mae):
    """A gold model_family_metrics item for BEVERAGES on the test split."""
    return {
        "record_type": "model_family_metrics",
        "model_version": version,
        "family": "BEVERAGES",
        "split": "test",
        "MAE": mae,
        "RMSE": 1.0,
        "R2": None,
        "WAPE": 0.2,
        "accuracy": 0.8,
    }


def drift_snapshot(run_at, status, psi=None, change=None):
    """A drift snapshot with one feature and one test week."""
    return {
        "record_type": "drift_snapshot",
        "run_at": run_at,
        "data_drift": {"sales": {"psi": psi, "mean_change": change, "status": status}},
        "model_drift": {
            "mae": 400.0,
            "baseline_mae": None if change is None else 400.0 / (1 + change),
            "change": change,
            "status": status,
            "weeks": [{"week": 1, "mae": 390.0, "change": change, "status": status}],
        },
    }


@pytest.fixture
def cosmos(monkeypatch):
    """A fake Cosmos for /metrics: fill its dicts in a test; empty means "pipeline never ran"."""
    fake = {"counts": {}, "partitions": {}}
    monkeypatch.setattr(monitoring, "_reading", None)  # no read left over from another test
    monkeypatch.setattr(monitoring, "cosmos_database", lambda: "database")
    monkeypatch.setattr(monitoring, "count_items", lambda db, name: fake["counts"].get(name))
    monkeypatch.setattr(
        monitoring, "read_partition", lambda db, name, key: fake["partitions"].get((name, key), [])
    )
    return fake


def scrape(client):
    """GET /metrics and return {(metric name, sorted labels): value} for every sample."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family_ in text_string_to_metric_families(response.text)
        for sample in family_.samples
    }


def names(samples):
    """The metric names present in a scrape."""
    return {name for name, _ in samples}


# --- API traffic ---


def test_metrics_needs_no_token_and_counts_requests_per_route(client, cosmos):
    # Arrange
    before = scrape(client)
    labels = (("method", "GET"), ("route", "/health"), ("status", "200"))
    key = ("favorita_api_requests_total", labels)

    # Act
    client.get("/health")
    client.get("/silver/1")  # no token -> 401, counted under the route template
    client.get("/no-such-page")
    samples = scrape(client)

    # Assert
    assert samples[key] == before.get(key, 0) + 1
    assert ("favorita_api_requests_total",
            (("method", "GET"), ("route", "/silver/{store_nbr}"), ("status", "401"))) in samples
    assert ("favorita_api_requests_total",
            (("method", "GET"), ("route", "unmatched"), ("status", "404"))) in samples
    assert not any(dict(labels).get("route") == "/metrics" for _, labels in samples)
    assert ("favorita_api_request_duration_seconds_count",
            (("method", "GET"), ("route", "/health"))) in samples


# --- Cosmos state ---


def test_cosmos_down_still_answers_with_cosmos_up_0(client, cosmos, monkeypatch):
    # Arrange
    def unreachable():
        """Fail like the Cosmos client does when the emulator is down."""
        raise ConnectionError("emulator is down")

    monkeypatch.setattr(monitoring, "cosmos_database", unreachable)

    # Act
    samples = scrape(client)

    # Assert
    assert samples[("favorita_cosmos_up", ())] == 0
    assert "favorita_layer_items" not in names(samples)


def test_empty_cosmos_gives_no_data_instead_of_errors(client, cosmos):
    # Act
    samples = scrape(client)

    # Assert: Cosmos answered, but there is nothing to show yet
    assert samples[("favorita_cosmos_up", ())] == 1
    assert not {name for name in names(samples) if name.startswith("favorita_")} - {
        "favorita_cosmos_up",
        "favorita_api_requests_total",
        "favorita_api_requests_created",
        "favorita_api_request_duration_seconds_bucket",
        "favorita_api_request_duration_seconds_count",
        "favorita_api_request_duration_seconds_sum",
        "favorita_api_request_duration_seconds_created",
    }


def test_layer_counts_and_pipeline_stage(client, cosmos):
    # Arrange
    cosmos["counts"].update(bronze=54462, silver=45360, quarantine=0, gold=18263)
    cosmos["partitions"][("monitoring", "pipeline_status")] = [STATUS_ITEM]

    # Act
    samples = scrape(client)

    # Assert
    assert samples[("favorita_layer_items", (("layer", "bronze"),))] == 54462
    assert samples[("favorita_layer_items", (("layer", "quarantine"),))] == 0
    assert samples[("favorita_pipeline_stage", ())] == 6  # "complete" in status.STAGES
    assert samples[("favorita_pipeline_last_duration_seconds", ())] == 900.0
    assert samples[("favorita_pipeline_last_success_timestamp_seconds", ())] > 0


def test_model_scores_come_from_the_latest_model_only(client, cosmos):
    # Arrange: two model runs
    cosmos["partitions"][("gold", "model")] = [
        summary("20261201T100000Z", 500.0),
        family("20261201T100000Z", 500.0),
        summary("20261202T100000Z", 400.0),
        family("20261202T100000Z", 400.0),
    ]

    # Act
    samples = scrape(client)

    # Assert
    model_mae = (("metric", "MAE"), ("model", "Model"), ("split", "test"))
    baseline_mae = (("metric", "MAE"), ("model", "Seasonal naive"), ("split", "test"))
    assert samples[("favorita_model_score", model_mae)] == 400.0
    assert samples[("favorita_model_score", baseline_mae)] == 490.0
    family_mae = (("family", "BEVERAGES"), ("metric", "MAE"), ("split", "test"))
    assert samples[("favorita_model_family_score", family_mae)] == 400.0
    family_r2 = (("family", "BEVERAGES"), ("metric", "R2"), ("split", "test"))
    assert ("favorita_model_family_score", family_r2) not in samples  # R2 None is left out
    assert samples[("favorita_model_trained_timestamp_seconds", ())] == 1796205600.0


def test_one_run_shows_not_enough_data_yet(client, cosmos):
    # Arrange
    cosmos["partitions"][("monitoring", "drift_snapshot")] = [
        drift_snapshot("2026-12-01T10:00:00+00:00", drift.NOT_ENOUGH_DATA)
    ]

    # Act
    samples = scrape(client)

    # Assert: statuses are -1 and the values that need a reference are left out
    assert samples[("favorita_drift_runs", ())] == 1
    assert samples[("favorita_data_drift_status", (("feature", "sales"),))] == -1
    assert samples[("favorita_model_drift_status", ())] == -1
    assert samples[("favorita_model_drift_week_status", (("week", "1"),))] == -1
    assert "favorita_data_drift_psi" not in names(samples)
    assert "favorita_model_drift_change" not in names(samples)


def test_drift_comes_from_the_latest_snapshot(client, cosmos):
    # Arrange: the first run, then a drifted run
    cosmos["partitions"][("monitoring", "drift_snapshot")] = [
        drift_snapshot("2026-12-02T10:00:00+00:00", drift.DRIFT, psi=0.8, change=0.5),
        drift_snapshot("2026-12-01T10:00:00+00:00", drift.NOT_ENOUGH_DATA),
    ]

    # Act
    samples = scrape(client)

    # Assert
    assert samples[("favorita_drift_runs", ())] == 2
    assert samples[("favorita_data_drift_status", (("feature", "sales"),))] == drift.DRIFT
    assert samples[("favorita_data_drift_psi", (("feature", "sales"),))] == 0.8
    assert samples[("favorita_model_drift_status", ())] == drift.DRIFT
    assert samples[("favorita_model_drift_change", ())] == 0.5
    assert samples[("favorita_model_drift_week_change", (("week", "1"),))] == 0.5