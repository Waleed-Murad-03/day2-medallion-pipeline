"""Prometheus metrics for GET /metrics: API traffic, plus pipeline, model and drift state.

API traffic is counted in memory by the middleware in app/main.py. The rest is read from
Cosmos DB on every scrape (Prometheus scrapes every 10 s), so it always shows the live state:

  favorita_api_requests_total{method,route,status}   requests answered, per route and status code
  favorita_api_request_duration_seconds{method,route} response time histogram
  favorita_cosmos_up                                 1 if Cosmos answered this scrape, else 0
  favorita_layer_items{layer}                        items in bronze, silver, quarantine, gold
  favorita_pipeline_stage                            index of the current stage in status.STAGES
  favorita_pipeline_*_timestamp_seconds, favorita_pipeline_last_duration_seconds
  favorita_model_trained_timestamp_seconds           when the latest model was trained
  favorita_model_score{model,split,metric}           latest model and baselines: MAE RMSE R2 WAPE
  favorita_model_family_score{family,split,metric}   latest model per family (+ accuracy)
  favorita_drift_runs, favorita_drift_last_run_timestamp_seconds
  favorita_data_drift_status / _psi / _mean_change{feature}
  favorita_model_drift_status / _mae / _baseline_mae / _change
  favorita_model_drift_week_status / _week_mae / _week_change{week}

Drift statuses: -1 not enough data yet, 0 OK, 1 Warning, 2 Drift (pipeline/drift.py).
Values that do not exist yet (empty Cosmos, first run) are left out, so Grafana
shows "No data" instead of an error.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache

from azure.cosmos import CosmosClient
from azure.cosmos.exceptions import CosmosResourceNotFoundError
from prometheus_client import REGISTRY, Counter, Histogram
from prometheus_client.core import GaugeMetricFamily

from pipeline import drift, status
from pipeline.cosmos_client import (
    COSMOS_DATABASE,
    COSMOS_ENDPOINT,
    COSMOS_KEY,
    MONITORING_CONTAINER,
    read_partition,
)

LAYERS = ("bronze", "silver", "quarantine", "gold")
SCORES = ("MAE", "RMSE", "R2", "WAPE")
FAMILY_SCORES = (*SCORES, "accuracy")
COSMOS_TIMEOUT_SECONDS = 5  # well under Prometheus' scrape timeout
STATUS_HELP = "-1 not enough data yet, 0 OK, 1 Warning, 2 Drift"

logger = logging.getLogger(__name__)

REQUESTS = Counter(
    "favorita_api_requests", "API requests answered", ["method", "route", "status"]
)
LATENCY = Histogram(
    "favorita_api_request_duration_seconds",
    "API response time",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)


def record_request(method, route, status_code, seconds):
    """Count one answered request and its response time."""
    REQUESTS.labels(method, route, str(status_code)).inc()
    LATENCY.labels(method, route).observe(seconds)


# --- Cosmos state, read on every scrape ---


@lru_cache(maxsize=1)
def cosmos_database():
    """Connect to Cosmos once. Unlike get_database, never creates the database."""
    client = CosmosClient(COSMOS_ENDPOINT, credential=COSMOS_KEY, enable_endpoint_discovery=False)
    return client.get_database_client(COSMOS_DATABASE)


def count_items(database, name):
    """Return how many items a container holds, or None if it does not exist yet."""
    query = "SELECT VALUE COUNT(1) FROM c"
    container = database.get_container_client(name)
    try:
        return next(iter(container.query_items(query, enable_cross_partition_query=True)))
    except CosmosResourceNotFoundError:
        return None


def timestamp(iso_text):
    """Turn an ISO date-time string into Unix seconds."""
    return datetime.fromisoformat(iso_text).timestamp()


def gauge(name, documentation, value):
    """Return a one-value gauge, or None when the value does not exist yet."""
    return None if value is None else GaugeMetricFamily(name, documentation, value=value)


def labelled(name, documentation, labels, samples):
    """Return a gauge with one sample per (label values, value), skipping missing values."""
    family = GaugeMetricFamily(name, documentation, labels=labels)
    for label_values, value in samples:
        if value is not None:
            family.add_metric([str(v) for v in label_values], value)
    return family


def layer_metrics(database):
    """Items in each medallion layer."""
    counts = [((layer,), count_items(database, layer)) for layer in LAYERS]
    return [labelled("favorita_layer_items", "Items in each Cosmos layer", ["layer"], counts)]


def pipeline_metrics(items):
    """Current stage of the pipeline and its last successful run."""
    if not items:
        return []
    item = items[0]
    stages = ", ".join(f"{i} {name}" for i, name in enumerate(status.STAGES))
    last_success = item.get("last_success_at")
    return [
        gauge("favorita_pipeline_stage", f"Current pipeline stage: {stages}",
              status.STAGES.index(item["stage"])),
        gauge("favorita_pipeline_stage_updated_timestamp_seconds", "When the stage last changed",
              timestamp(item["updated_at"])),
        gauge("favorita_pipeline_last_success_timestamp_seconds", "When a run last completed",
              timestamp(last_success) if last_success else None),
        gauge("favorita_pipeline_last_duration_seconds", "How long the last completed run took",
              item.get("last_duration_seconds")),
    ]


def model_metrics(items):
    """Scores of the latest model run (gold items with store_nbr "model")."""
    summaries = [item for item in items if item.get("record_type") == "model_summary"]
    if not summaries:
        return []
    latest = max(summaries, key=lambda item: item["model_version"])
    version = latest["model_version"]
    trained = datetime.strptime(version, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    scores = [
        ((model, split, metric), values.get(metric))
        for split in ("validation", "test")
        for model, values in latest[f"{split}_scores"].items()
        for metric in SCORES
    ]
    family_scores = [
        ((item["family"], item["split"], metric), item.get(metric))
        for item in items
        if item.get("record_type") == "model_family_metrics" and item["model_version"] == version
        for metric in FAMILY_SCORES
    ]
    return [
        gauge("favorita_model_trained_timestamp_seconds", "When the latest model was trained",
              trained.timestamp()),
        labelled("favorita_model_score", "Latest model and baselines, overall",
                 ["model", "split", "metric"], scores),
        labelled("favorita_model_family_score", "Latest model, per product family",
                 ["family", "split", "metric"], family_scores),
    ]


def drift_metrics(snapshots):
    """Drift of the latest run against the first run (pipeline/drift.py)."""
    if not snapshots:
        return []
    latest = max(snapshots, key=lambda item: item["run_at"])
    data = latest["data_drift"].items()
    model = latest["model_drift"]
    weeks = model["weeks"]
    return [
        gauge("favorita_drift_runs", "Pipeline runs with a drift snapshot", len(snapshots)),
        gauge("favorita_drift_last_run_timestamp_seconds", "When the latest snapshot was taken",
              timestamp(latest["run_at"])),
        labelled("favorita_data_drift_status", f"Data drift: {STATUS_HELP}", ["feature"],
                 [((f,), r["status"]) for f, r in data]),
        labelled("favorita_data_drift_psi", "PSI of the latest run against the first run",
                 ["feature"], [((f,), r["psi"]) for f, r in data]),
        labelled("favorita_data_drift_mean_change", "Mean of the latest run / first run - 1",
                 ["feature"], [((f,), r["mean_change"]) for f, r in data]),
        gauge("favorita_model_drift_status", f"Model drift: {STATUS_HELP}", model["status"]),
        gauge("favorita_model_drift_mae", "Test MAE of the latest model", model["mae"]),
        gauge("favorita_model_drift_baseline_mae", "Test MAE of the first run's model",
              model["baseline_mae"]),
        gauge("favorita_model_drift_change", "Test MAE / first run's test MAE - 1",
              model["change"]),
        labelled("favorita_model_drift_week_status", f"Model drift per test week: {STATUS_HELP}",
                 ["week"], [((w["week"],), w["status"]) for w in weeks]),
        labelled("favorita_model_drift_week_mae", "MAE per test week", ["week"],
                 [((w["week"],), w["mae"]) for w in weeks]),
        labelled("favorita_model_drift_week_change", "MAE per test week / first run's - 1",
                 ["week"], [((w["week"],), w["change"]) for w in weeks]),
    ]


def cosmos_metrics(database):
    """Return every metric family read from Cosmos."""
    families = (
        layer_metrics(database)
        + pipeline_metrics(read_partition(database, MONITORING_CONTAINER, status.RECORD_TYPE))
        + model_metrics(read_partition(database, "gold", "model"))
        + drift_metrics(read_partition(database, MONITORING_CONTAINER, drift.RECORD_TYPE))
    )
    return [family for family in families if family is not None]


_pool = ThreadPoolExecutor(max_workers=1)
_reading = None


def read_cosmos_metrics():
    """Read Cosmos in a worker thread, waiting at most COSMOS_TIMEOUT_SECONDS.

    The Cosmos client takes ~16 s to give up on an unreachable emulator. A slow read
    keeps running; the next scrape waits for it instead of starting another one.
    """
    global _reading
    if _reading is None or _reading.done():
        _reading = _pool.submit(lambda: cosmos_metrics(cosmos_database()))
    return _reading.result(timeout=COSMOS_TIMEOUT_SECONDS)


class CosmosCollector:
    """Adds the Cosmos state to every scrape; never makes /metrics fail."""

    def describe(self):
        """Nothing to describe up front (stops prometheus_client reading Cosmos on register)."""
        return []

    def collect(self):
        """Yield favorita_cosmos_up and, when Cosmos answered, the state read from it."""
        try:
            families, up = read_cosmos_metrics(), 1
        except Exception as error:  # down, starting or slow: report it, keep API metrics
            logger.warning("Cosmos metrics unavailable: %s: %s", type(error).__name__, error)
            families, up = [], 0
        yield GaugeMetricFamily("favorita_cosmos_up", "1 if Cosmos answered this scrape", value=up)
        yield from families


REGISTRY.register(CosmosCollector())