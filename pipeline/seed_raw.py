"""Wait for the emulators, then upload the source CSVs from data/sample/ to lakehouse/raw/.

This does the same thing as calling POST /upload for each file in bronze.SOURCE_FILES,
so the Docker pipeline can run end to end without anyone clicking through the API.
Run from the repo root: python -m pipeline.seed_raw
"""

import os
import time
from pathlib import Path

from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient

from pipeline.bronze import CONNECTION_STRING, LAKEHOUSE_CONTAINER, RAW_PREFIX, SOURCE_FILES
from pipeline.cosmos_client import get_database
from pipeline.status import set_failed, set_stage

SAMPLE = Path(os.getenv("SAMPLE_DIR", Path(__file__).resolve().parent.parent / "data" / "sample"))
WAIT_SECONDS = int(os.getenv("WAIT_SECONDS", "300"))


def wait_for(name, check):
    """Call check() until it works or WAIT_SECONDS have passed."""
    deadline = time.time() + WAIT_SECONDS
    while True:
        try:
            result = check()
            print(f"   {name} is ready")
            return result
        except Exception as error:  # the emulators refuse connections while starting
            if time.time() > deadline:
                raise RuntimeError(f"{name} was not ready after {WAIT_SECONDS}s") from error
            print(f"   waiting for {name}... ({type(error).__name__})")
            time.sleep(5)


def main():
    """Upload every source file to Blob Storage, after both emulators answer."""
    missing = [name for name in SOURCE_FILES if not (SAMPLE / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing in {SAMPLE}: {missing}. Run python pipeline/make_sample.py first."
        )

    service = BlobServiceClient.from_connection_string(CONNECTION_STRING)
    container = service.get_container_client(LAKEHOUSE_CONTAINER)
    wait_for("Azurite", lambda: list(service.list_containers(results_per_page=1)))
    database = wait_for("Cosmos DB", get_database)
    set_stage(database, "upload_raw")

    try:
        upload_sources(container)
    except Exception as error:
        set_failed(database, error)
        raise


def upload_sources(container):
    """Upload each file of SOURCE_FILES from SAMPLE to lakehouse/raw/."""
    try:
        container.create_container()
    except ResourceExistsError:
        pass
    for name in SOURCE_FILES:
        with open(SAMPLE / name, "rb") as file:
            container.upload_blob(RAW_PREFIX + name, file, overwrite=True)
        print(f"   uploaded {LAKEHOUSE_CONTAINER}/{RAW_PREFIX}{name}")


if __name__ == "__main__":
    main()
