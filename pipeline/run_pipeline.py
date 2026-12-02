"""Run the pipeline: Blob lakehouse/raw/ -> bronze -> silver + quarantine -> gold in Cosmos DB.

Upload the files in bronze.SOURCE_FILES from data/sample/ with POST /upload first.
Run from the repo root: python -m pipeline.run_pipeline
"""

from datetime import datetime, timezone

from pipeline.bronze import make_bronze, read_source_files
from pipeline.cosmos_client import get_database, save_items
from pipeline.gold import make_gold
from pipeline.silver import make_silver


def main():
    """Build every layer, then save them all to Cosmos DB."""
    started = datetime.now(timezone.utc)
    batch_id = started.strftime("%Y%m%dT%H%M%SZ")

    sources = read_source_files()
    total_rows = sum(len(rows) for rows in sources.values())
    print(f"Step 1: downloaded {total_rows:,} rows from {len(sources)} files in Blob Storage")

    bronze = make_bronze(sources, batch_id, started.isoformat())
    silver, quarantine = make_silver(bronze)
    gold = make_gold(silver)
    print(
        f"Step 2-4: bronze={len(bronze):,}, silver={len(silver):,}, "
        f"quarantine={len(quarantine):,}, gold={len(gold):,}"
    )

    print("Step 5: saving to Cosmos DB (this can take a few minutes)...")
    database = get_database()
    layers = {"bronze": bronze, "silver": silver, "quarantine": quarantine, "gold": gold}
    for name, items in layers.items():
        save_items(database, name, items)

    print(f"Done! Batch {batch_id} is in Cosmos DB.")


if __name__ == "__main__":
    main()
