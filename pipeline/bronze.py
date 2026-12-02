"""Bronze: the source CSVs from Blob Storage, cut to the columns and rows we use, plus metadata.

Bronze only selects: values stay exactly as received (text). Typing and cleaning
happen in Silver. What is dropped, and why:
- oil.csv: the EDA found a low correlation between oil price and sales.
- train rows of every family except the five top sellers in FAMILIES.
- columns no later layer uses: train `id` (Silver builds its own id) and
  holidays `description`.
"""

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
TRAIN_FILE = "train_300k.csv"
KEEP_COLUMNS = {
    TRAIN_FILE: ["date", "store_nbr", "family", "sales", "onpromotion"],
    "stores.csv": ["store_nbr", "city", "state", "type", "cluster"],
    "transactions.csv": ["date", "store_nbr", "transactions"],
    "holidays_events.csv": ["date", "type", "locale", "locale_name", "transferred"],
}
SOURCE_FILES = list(KEEP_COLUMNS)
FAMILIES = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY"]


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


def select_rows(source_file, rows):
    """Yield (row number in the source file, row cut to KEEP_COLUMNS) for the rows we keep."""
    columns = KEEP_COLUMNS[source_file]
    missing = [column for column in columns if rows and column not in rows[0]]
    if missing:
        raise ValueError(f"{source_file} is missing columns: {missing}")
    for row_number, row in enumerate(rows, start=1):
        if source_file == TRAIN_FILE and row["family"] not in FAMILIES:
            continue
        yield row_number, {column: row[column] for column in columns}


def make_bronze(sources, batch_id, ingested_at):
    """Build one item per kept source row: its kept columns as received, plus ingestion metadata.

    row_number is the row's position in the source file, so a row can still be
    traced back after the rows before it were dropped. The row is kept under
    "row" so its columns cannot clash with the Cosmos item fields.
    """
    items = []
    for source_file in SOURCE_FILES:
        for row_number, row in select_rows(source_file, sources[source_file]):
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
