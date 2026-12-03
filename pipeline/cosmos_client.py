"""Connect to Cosmos DB and save items (PROJECT_CONTEXT.md section 5.3)."""

import os
from concurrent.futures import ThreadPoolExecutor

from azure.cosmos import CosmosClient, PartitionKey
from azure.cosmos.exceptions import CosmosResourceNotFoundError

COSMOS_ENDPOINT = os.getenv("COSMOS_ENDPOINT", "http://localhost:8081")
COSMOS_KEY = os.getenv(
    "COSMOS_KEY",
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw==",
)
COSMOS_DATABASE = os.getenv("COSMOS_DATABASE", "favorita")
# Pipeline status and drift snapshots, partitioned by record_type (see pipeline/status.py)
MONITORING_CONTAINER = "monitoring"

# Container name -> partition key path
PARTITION_KEYS = {
    "bronze": "/source_file",
    "silver": "/store_nbr",
    "quarantine": "/source_file",
    "gold": "/store_nbr",
    "forecasts": "/store_nbr",
    "model_metrics": "/model_version",
    MONITORING_CONTAINER: "/record_type",
}


def get_database():
    """Return the Cosmos database, creating it if needed."""
    client = CosmosClient(
        COSMOS_ENDPOINT, credential=COSMOS_KEY, enable_endpoint_discovery=False
    )
    return client.create_database_if_not_exists(id=COSMOS_DATABASE)


def get_container(database, name):
    """Return one of the contract containers, creating it if needed."""
    return database.create_container_if_not_exists(
        id=name, partition_key=PartitionKey(path=PARTITION_KEYS[name])
    )


def save_items(database, name, items):
    """Upsert items in parallel, so running the pipeline again is safe."""
    container = get_container(database, name)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(container.upsert_item, items))
    print(f"   saved {len(items):,} items into '{name}'")


def read_items(database, name):
    """Return every item of a container, without the fields Cosmos adds (_rid, _etag...)."""
    container = get_container(database, name)
    items = [
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in container.read_all_items(max_item_count=1000)
    ]
    print(f"   read {len(items):,} items from '{name}'")
    return items


def read_partition(database, name, key):
    """Return every item of one partition, without Cosmos fields; [] if the container is missing.

    Unlike get_container, this never creates the container, so read-only callers
    (the API's /metrics) leave Cosmos as they found it.
    """
    container = database.get_container_client(name)
    try:
        items = list(container.query_items("SELECT * FROM c", partition_key=key))
    except CosmosResourceNotFoundError:
        return []
    return [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]
