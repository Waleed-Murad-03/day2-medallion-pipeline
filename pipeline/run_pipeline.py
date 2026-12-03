"""Run the pipeline one layer at a time, each layer read back from Cosmos DB:

  1. Blob lakehouse/raw/          -> bronze            (saved to Cosmos)
  2. Cosmos bronze                -> silver+quarantine (saved to Cosmos)
  3. Cosmos silver -> train model -> gold: daily store totals + per-family
                                     validation/test accuracy (saved to Cosmos)
  4. silver + the trained model   -> drift snapshot vs the first run (saved to Cosmos)

Each step records its stage in the 'monitoring' container (pipeline/status.py), so the
Grafana dashboard can follow the run.

Upload the files in bronze.SOURCE_FILES from data/sample/ with POST /upload first.
Run from the repo root: python -m pipeline.run_pipeline
"""

from datetime import datetime, timezone

import pandas as pd

from ml.train import train_and_report, validate_data
from pipeline.bronze import make_bronze, read_source_files
from pipeline.cosmos_client import MONITORING_CONTAINER, get_database, read_items, save_items
from pipeline.drift import load_trained_model, make_drift_snapshot, read_drift_snapshots
from pipeline.gold import make_gold, make_model_gold
from pipeline.silver import SILVER_COLUMNS, make_silver
from pipeline.status import set_failed, set_stage


def main():
    """Build each layer from the previous layer as stored in Cosmos DB."""
    started = datetime.now(timezone.utc)
    batch_id = started.strftime("%Y%m%dT%H%M%SZ")
    database = get_database()
    try:
        run_steps(database, started, batch_id)
    except Exception as error:
        set_failed(database, error)
        raise
    set_stage(database, "complete")


def run_steps(database, started, batch_id):
    """Run steps 1 to 4 for one batch."""
    print("Step 1: Blob Storage -> bronze")
    set_stage(database, "bronze", batch_id=batch_id, run_started_at=started.isoformat())
    sources = read_source_files()
    total_rows = sum(len(rows) for rows in sources.values())
    print(f"   downloaded {total_rows:,} rows from {len(sources)} files")
    save_items(database, "bronze", make_bronze(sources, batch_id, started.isoformat()))

    print("Step 2: Cosmos bronze -> silver + quarantine")
    set_stage(database, "silver")
    bronze = [item for item in read_items(database, "bronze") if item["batch_id"] == batch_id]
    silver, quarantine = make_silver(bronze)
    save_items(database, "silver", silver)
    save_items(database, "quarantine", quarantine)

    print("Step 3: Cosmos silver -> model training -> gold")
    set_stage(database, "training")
    silver_ids = {item["id"] for item in silver}
    silver = [item for item in read_items(database, "silver") if item["id"] in silver_ids]
    data = pd.DataFrame(silver)[SILVER_COLUMNS]
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values(["date", "store_nbr", "family"], ignore_index=True)
    metrics = train_and_report(validate_data(data))
    set_stage(database, "gold")
    gold = make_gold(silver) + make_model_gold(metrics, batch_id)
    save_items(database, "gold", gold)

    print("Step 4: silver + trained model -> drift snapshot")
    set_stage(database, "drift")
    snapshot = make_drift_snapshot(
        data, load_trained_model(), read_drift_snapshots(database), batch_id, started.isoformat()
    )
    save_items(database, MONITORING_CONTAINER, [snapshot])

    print(f"Done! Batch {batch_id}: bronze -> silver -> gold, model version {batch_id}.")


if __name__ == "__main__":
    main()
