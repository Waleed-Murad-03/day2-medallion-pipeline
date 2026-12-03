"""API tests: login, the RBAC matrix, token checks, /predict and /upload (no Cosmos, no Blob)."""

import time
from unittest.mock import MagicMock

import pytest

import app.main

VALID_PREDICTION = {"store_nbr": 1, "family": "BEVERAGES", "date": "2017-08-10", "onpromotion": 5}

# (method, path, body) for each protected read/predict endpoint
ENDPOINTS = {
    "silver": ("get", "/silver/1", None),
    "gold": ("get", "/gold/1", None),
    "gold_model": ("get", "/gold/model", None),
    "predict": ("post", "/predict", VALID_PREDICTION),
}

# Expected status per endpoint for: admin, engineer, analyst, viewer, no token, fake token
MATRIX = {
    "silver": (200, 200, 200, 403, 401, 401),
    "gold": (200, 403, 200, 403, 401, 401),
    "gold_model": (200, 403, 200, 403, 401, 401),
    "predict": (200, 403, 403, 200, 401, 401),
}
CALLERS = ("admin", "engineer", "analyst", "viewer", "no token", "fake token")


def headers_for(caller, auth_header):
    """Return the request headers for a demo user, no token, or a made-up token."""
    if caller == "no token":
        return {}
    if caller == "fake token":
        return {"Authorization": "Bearer not.a.token"}
    return auth_header(caller)


def call(client, endpoint, headers):
    """Send the request for one endpoint of ENDPOINTS."""
    method, path, body = ENDPOINTS[endpoint]
    return client.request(method, path, json=body, headers=headers)


@pytest.mark.parametrize(
    ("endpoint", "caller", "expected"),
    [(e, c, s) for e, statuses in MATRIX.items() for c, s in zip(CALLERS, statuses)],
)
def test_rbac_matrix(client, auth_header, layer_reads, endpoint, caller, expected):
    # Arrange
    headers = headers_for(caller, auth_header)

    # Act
    response = call(client, endpoint, headers)

    # Assert
    assert response.status_code == expected, response.text


# --- Login and tokens ---


def test_health_needs_no_token(client):
    # Act
    response = client.get("/health")

    # Assert
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("username", "password"), [("viewer", "wrong-password"), ("nobody", "viewer123")]
)
def test_login_with_wrong_credentials_returns_401(client, username, password):
    # Act
    response = client.post("/token", json={"username": username, "password": password})

    # Assert
    assert response.status_code == 401


def test_token_carries_the_users_role(client, auth_header):
    # Act
    response = client.get("/me", headers=auth_header("engineer"))

    # Assert
    assert response.status_code == 200
    assert response.json() == {"username": "engineer", "role": "data_engineer"}


def test_expired_token_returns_401(client, monkeypatch):
    # Arrange: a token created two lifetimes ago
    with monkeypatch.context() as past:
        past.setattr(time, "time", lambda: 1_000_000_000.0)
        token = app.main.create_jwt("viewer", "viewer")

    # Act
    response = client.post("/predict", json=VALID_PREDICTION, headers={"Authorization": f"Bearer {token}"})

    # Assert
    assert response.status_code == 401


def test_token_with_edited_payload_returns_401(client, auth_header):
    # Arrange: keep a viewer's signature but swap in a payload that claims admin
    header, _, signature = auth_header("viewer")["Authorization"].removeprefix("Bearer ").split(".")
    admin_payload = app.main.encode_part({"sub": "viewer", "role": "admin", "exp": int(time.time()) + 3600})
    forged = f"{header}.{admin_payload}.{signature}"

    # Act
    response = client.get("/gold/model", headers={"Authorization": f"Bearer {forged}"})

    # Assert
    assert response.status_code == 401


# --- Layers ---


@pytest.mark.parametrize(
    ("path", "expected_call"),
    [("/silver/1", ("silver", 1)), ("/gold/2", ("gold", 2)), ("/gold/model", ("gold", "model"))],
)
def test_layer_endpoints_read_the_right_layer_and_partition(client, auth_header, layer_reads, path, expected_call):
    # Act
    response = client.get(path, headers=auth_header("admin"))

    # Assert
    assert response.status_code == 200
    assert layer_reads == [expected_call]
    assert response.json()["count"] == 2


# --- /predict ---


def test_predict_returns_a_non_negative_number_and_echoes_the_request(client, auth_header):
    # Act
    response = client.post("/predict", json=VALID_PREDICTION, headers=auth_header("viewer"))

    # Assert
    body = response.json()
    assert response.status_code == 200
    assert isinstance(body["prediction"], float) and body["prediction"] >= 0
    assert body["store_nbr"] == 1 and body["family"] == "BEVERAGES" and body["date"] == "2017-08-10"


@pytest.mark.parametrize(
    "body",
    [
        {k: v for k, v in VALID_PREDICTION.items() if k != "family"},  # missing field
        {**VALID_PREDICTION, "date": "not-a-date"},  # wrong type
        {**VALID_PREDICTION, "onpromotion": -1},  # out of range
        {**VALID_PREDICTION, "is_holiday": 2},  # out of range
        {**VALID_PREDICTION, "store_nbr": 999},  # unknown store
    ],
    ids=["missing-field", "bad-date", "negative-promotion", "bad-holiday-flag", "unknown-store"],
)
def test_predict_rejects_invalid_requests_with_422(client, auth_header, body):
    # Act
    response = client.post("/predict", json=body, headers=auth_header("viewer"))

    # Assert
    assert response.status_code == 422


# --- /upload ---


@pytest.fixture
def blob_service(monkeypatch):
    """Replace the Blob client with a mock, so nothing is uploaded; return the mock."""
    service = MagicMock()
    monkeypatch.setattr(app.main.BlobServiceClient, "from_connection_string", lambda _: service)
    return service


@pytest.mark.parametrize(("username", "expected"), [("admin", 200), ("engineer", 200), ("analyst", 403), ("viewer", 403)])
def test_upload_is_allowed_only_for_admin_and_engineer(client, auth_header, blob_service, username, expected):
    # Act
    response = client.post(
        "/upload", files={"file": ("stores.csv", b"store_nbr\n1\n")}, headers=auth_header(username)
    )

    # Assert
    assert response.status_code == expected


def test_upload_saves_the_csv_under_raw(client, auth_header, blob_service):
    # Act
    response = client.post(
        "/upload", files={"file": ("stores.csv", b"store_nbr\n1\n")}, headers=auth_header("engineer")
    )

    # Assert
    assert response.json()["blob"] == "raw/stores.csv"
    container = blob_service.get_container_client.return_value
    container.get_blob_client.assert_called_once_with("raw/stores.csv")
    container.get_blob_client.return_value.upload_blob.assert_called_once()


def test_upload_rejects_a_non_csv_file_with_400(client, auth_header, blob_service):
    # Act
    response = client.post(
        "/upload", files={"file": ("notes.txt", b"hello")}, headers=auth_header("engineer")
    )

    # Assert: rejected before any Blob call
    assert response.status_code == 400
    blob_service.get_container_client.assert_not_called()


def test_upload_without_a_token_returns_401(client, blob_service):
    # Act
    response = client.post("/upload", files={"file": ("stores.csv", b"store_nbr\n1\n")})

    # Assert
    assert response.status_code == 401
