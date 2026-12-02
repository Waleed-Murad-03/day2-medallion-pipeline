"""Read the Silver layer from Cosmos DB, so the model trains on the pipeline's output.

Run the pipeline first (python -m pipeline.run_pipeline) so the 'silver'
container is filled. Then: python -m ml.train --source cosmos
"""

import pandas as pd

from pipeline.cosmos_client import get_container, get_database

SILVER_CONTAINER = "silver"
SILVER_COLUMNS = [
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
]


def read_silver_from_cosmos() -> pd.DataFrame:
    """Download every Silver item from Cosmos DB and return it as a table.

    Cosmos adds its own fields to each item (_rid, _etag, _ts...). Only the
    Silver columns are kept, in the same order as the pipeline writes them.
    """
    container = get_container(get_database(), SILVER_CONTAINER)
    items = list(container.read_all_items(max_item_count=1000))
    if not items:
        raise ValueError(
            "The Cosmos 'silver' container is empty: run python -m pipeline.run_pipeline first."
        )

    data = pd.DataFrame(items)
    missing = [column for column in SILVER_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Silver items are missing columns: {missing}")

    data = data[SILVER_COLUMNS]
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values(["date", "store_nbr", "family"], ignore_index=True)
    print(f"  Read {len(data):,} rows from the Cosmos '{SILVER_CONTAINER}' container.")
    return data
