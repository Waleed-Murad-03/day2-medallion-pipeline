"""Pipeline progress for monitoring: one item in the Cosmos 'monitoring' container.

The pipeline calls set_stage() when each step starts, then "complete" or "failed".
GET /metrics on the API reads this item, so Prometheus and Grafana show the stage live.
"""

from datetime import datetime, timezone

from azure.cosmos.exceptions import CosmosResourceNotFoundError

from pipeline.cosmos_client import MONITORING_CONTAINER, get_container

RECORD_TYPE = "pipeline_status"
# The order matters: /metrics exports the stage as its index in this list.
STAGES = ["upload_raw", "bronze", "silver", "training", "gold", "drift", "complete", "failed"]


def set_stage(database, stage, **fields):
    """Save the pipeline's current stage, keeping the other fields of the status item.

    Pass run_started_at with the first stage of a run, and error with "failed".
    "complete" also records when the run finished and how long it took.
    """
    if stage not in STAGES:
        raise ValueError(f"Unknown pipeline stage {stage!r}")
    container = get_container(database, MONITORING_CONTAINER)
    try:
        saved = container.read_item(RECORD_TYPE, partition_key=RECORD_TYPE)
        item = {key: value for key, value in saved.items() if not key.startswith("_")}
    except CosmosResourceNotFoundError:
        item = {"id": RECORD_TYPE, "record_type": RECORD_TYPE}

    now = datetime.now(timezone.utc)
    item.update(fields)
    item.update(stage=stage, updated_at=now.isoformat(), error=fields.get("error"))
    if stage == "complete":
        item["last_success_at"] = now.isoformat()
        if item.get("run_started_at"):
            started = datetime.fromisoformat(item["run_started_at"])
            item["last_duration_seconds"] = (now - started).total_seconds()
    container.upsert_item(item)


def set_failed(database, error):
    """Record that the run stopped because of this exception."""
    set_stage(database, "failed", error=f"{type(error).__name__}: {error}"[:500])
