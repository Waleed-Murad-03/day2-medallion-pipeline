"""Shared test setup. Tests run with no Docker, Cosmos, Azurite or data/ folder."""

import csv
import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"

# app.main reads STORES_PATH when it is imported, and data/ is not in git:
# point it at the fixture before anything imports the app.
os.environ["STORES_PATH"] = str(FIXTURES / "stores.csv")

from fastapi.testclient import TestClient  # noqa: E402

import app.main  # noqa: E402
from pipeline.bronze import TRAIN_FILE  # noqa: E402

# Pipeline source file name -> fixture file holding a small cut of it
FIXTURE_FILES = {
    TRAIN_FILE: "train_small.csv",
    "stores.csv": "stores.csv",
    "transactions.csv": "transactions_small.csv",
    "holidays_events.csv": "holidays_events.csv",
}


@pytest.fixture
def sources():
    """The fixture CSVs as {source file name: rows as text}, the shape make_bronze expects."""
    result = {}
    for source_file, fixture in FIXTURE_FILES.items():
        with open(FIXTURES / fixture, encoding="utf-8-sig", newline="") as file:
            result[source_file] = list(csv.DictReader(file))
    return result


@pytest.fixture
def client():
    """A FastAPI test client: requests go straight to the app, no server needed."""
    return TestClient(app.main.app)


@pytest.fixture
def auth_header(client):
    """Return a function that logs a demo user in and gives back their Bearer header."""

    def login(username):
        password = app.main.USERS[username]["password"]
        response = client.post("/token", json={"username": username, "password": password})
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return login


@pytest.fixture
def layer_reads(monkeypatch):
    """Replace app.main.read_layer with a fake (no Cosmos); return the list of its calls."""
    calls = []

    def fake_read_layer(name, store_nbr):
        """Return two fake items for any layer and store."""
        calls.append((name, store_nbr))
        return [{"id": f"{name}-{store_nbr}-{n}", "store_nbr": store_nbr} for n in (1, 2)]

    monkeypatch.setattr(app.main, "read_layer", fake_read_layer)
    return calls
