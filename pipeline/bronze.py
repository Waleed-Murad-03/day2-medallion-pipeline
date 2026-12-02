"""Bronze: the sample CSVs from Blob Storage, row by row, unchanged, plus metadata."""

import csv
import io
import os

from azure.storage.blob import BlobServiceClient

CONNECTION_STRING = os.getenv(
    "AZURE_STORAGE_CONNECTION_STRING",
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;",
)
LAKEHOUSE_CONTAINER = "lakehouse"
RAW_PREFIX = "raw/"
SOURCE_FILES = [
    "train_100k.csv",
    "stores.csv",
    "oil.csv",
    "transactions.csv",
    "holidays_events.csv",
]


def read_source_files():
    """Download each source CSV from lakehouse/raw/ and return {file name: rows as text}."""
    service = BlobServiceClient.from_connection_string(CONNECTION_STRING)
    container = service.get_container_client(LAKEHOUSE_CONTAINER)
    sources = {}
    for name in SOURCE_FILES:
        blob = container.get_blob_client(RAW_PREFIX + name)
        if not blob.exists():
            raise FileNotFoundError(
                f"{LAKEHOUSE_CONTAINER}/{RAW_PREFIX}{name} is missing: upload it with POST /upload"
            )
        text = blob.download_blob().readall().decode("utf-8-sig")
        sources[name] = list(csv.DictReader(io.StringIO(text)))
    return sources


def make_bronze(sources, batch_id, ingested_at):
    """Build one item per source row: the row exactly as received, plus ingestion metadata.

    The row is kept under "row" because train.csv has its own `id` column, which
    would otherwise clash with the Cosmos item id.
    """
    items = []
    for source_file, rows in sources.items():
        for row_number, row in enumerate(rows, start=1):
            items.append(
                {
                    "id": f"{source_file}-{row_number}",
                    "source_file": source_file,
                    "row_number": row_number,
                    "batch_id": batch_id,
                    "ingested_at": ingested_at,
                    "row": row,
                }
            )
    return items
