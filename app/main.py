"""Sales API with role-based access control (RBAC).

Log in with POST /token to get a JWT that carries your role, then send it as
"Authorization: Bearer <token>". Each endpoint only lets some roles in:

    endpoint                 admin  data_engineer  analyst  viewer
    GET  /silver/{store}       x          x            x
    GET  /gold/{store}         x                       x
    GET  /gold/model           x                       x
    POST /predict              x                                  x
    POST /upload               x          x

401 = missing, wrong or expired token. 403 = valid token, role not allowed.
GET /health and GET /metrics (Prometheus, see app/monitoring.py) need no token.
Run from the repo root: fastapi dev app/main.py
"""

import base64
import hashlib
import hmac
import json
import os
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app.monitoring import record_request
from ml.features import build_features
from pipeline.cosmos_client import get_container, get_database

ROOT = Path(__file__).resolve().parent.parent

# --- Settings ---
JWT_SECRET = os.getenv("JWT_SECRET", "day-2-demo-secret").encode()
TOKEN_LIFETIME_SECONDS = 3600
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "ml" / "artifacts" / "model.joblib"))
STORES_PATH = Path(os.getenv("STORES_PATH", ROOT / "data" / "sample" / "stores.csv"))

# --- Blob Storage settings (same connection as azurite_crud.py) ---
CONNECTION_STRING = os.getenv(
    "AZURE_STORAGE_CONNECTION_STRING",
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;",
)
LAKEHOUSE_CONTAINER = "lakehouse"

# --- RBAC: demo users (PROJECT_CONTEXT.md 5.4) and the roles each endpoint allows ---
USERS = {
    "admin": {"password": "admin123", "role": "admin"},
    "engineer": {"password": "engineer123", "role": "data_engineer"},
    "analyst": {"password": "analyst123", "role": "analyst"},
    "viewer": {"password": "viewer123", "role": "viewer"},
}
SILVER_ROLES = {"admin", "data_engineer", "analyst"}
GOLD_ROLES = {"admin", "analyst"}
PREDICT_ROLES = {"admin", "viewer"}
UPLOAD_ROLES = {"admin", "data_engineer"}

# --- Load the model and store lookup once; the app does not start without them ---
if not MODEL_PATH.is_file():
    raise RuntimeError(f"Model not found at {MODEL_PATH}: run python -m ml.train first.")
MODEL = joblib.load(MODEL_PATH)
STORES = (
    pd.read_csv(STORES_PATH).rename(columns={"type": "store_type"}).set_index("store_nbr")
)


class Login(BaseModel):
    username: str
    password: str


class PredictRequest(BaseModel):
    store_nbr: int
    family: str
    date: date
    onpromotion: int = Field(ge=0)
    is_holiday: int = Field(default=0, ge=0, le=1)


app = FastAPI(title="Favorita sales API")
bearer = HTTPBearer(auto_error=False)


@app.middleware("http")
async def measure_requests(request: Request, call_next):
    """Count and time every request per route for GET /metrics; the response is unchanged."""
    started = time.perf_counter()
    status_code = 500  # if the endpoint raises, the client gets a 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        if route != "/metrics":
            record_request(request.method, route, status_code, time.perf_counter() - started)


# --- Helper functions: build and check tokens ---


def encode_part(value):
    """Pack a dict or bytes into URL-safe base64 text (no '=' padding, like real JWTs)."""
    if isinstance(value, dict):
        value = json.dumps(value).encode()

    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def decode_payload(payload):
    """Unpack base64 text back into a dict."""
    padding = "=" * (-len(payload) % 4)
    decoded_bytes = base64.urlsafe_b64decode(payload + padding)
    return json.loads(decoded_bytes)


def create_signature(message):
    """Seal the message with our secret key."""
    signature = hmac.new(JWT_SECRET, message.encode(), hashlib.sha256).digest()
    return encode_part(signature)


def create_jwt(username, role):
    """Build a token: header.payload.signature"""
    header = encode_part({"alg": "HS256", "typ": "JWT"})
    payload = encode_part(
        {"sub": username, "role": role, "exp": int(time.time()) + TOKEN_LIFETIME_SECONDS}
    )
    message = f"{header}.{payload}"
    signature = create_signature(message)

    return f"{message}.{signature}"


def read_jwt(token):
    """Return the user data if the token is genuine and not expired, else None."""
    try:
        header, payload, signature = token.split(".")
        message = f"{header}.{payload}"
        correct_signature = create_signature(message)

        if not hmac.compare_digest(signature, correct_signature):
            return None

        user_data = decode_payload(payload)

        if user_data["exp"] < time.time() or "role" not in user_data:
            return None

        return user_data
    except (ValueError, KeyError, TypeError):
        # Wrong number of parts, bad base64/JSON, or missing "exp"
        return None


# --- RBAC dependencies ---


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    """Return the token's user data, or answer 401."""
    user = read_jwt(credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid, missing or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_roles(allowed):
    """Return a dependency that lets in only users with one of the allowed roles (else 403)."""

    def check(user=Depends(current_user)):
        if user["role"] not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user['role']}' is not allowed to use this endpoint",
            )
        return user

    return check


def read_layer(name, store_nbr):
    """Return every item of a Cosmos layer in one partition (store_nbr)."""
    container = get_container(get_database(), name)
    items = container.query_items(
        query="SELECT * FROM c", partition_key=store_nbr, max_item_count=1000
    )
    return [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]


# --- Endpoints ---


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Prometheus metrics: API traffic plus pipeline, model and drift state (no data rows)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/token")
def create_token(login: Login):
    user = USERS.get(login.username)
    if user is None or not hmac.compare_digest(user["password"], login.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")

    return {
        "access_token": create_jwt(login.username, user["role"]),
        "token_type": "bearer",
        "role": user["role"],
    }


@app.get("/me")
def me(user=Depends(current_user)):
    return {"username": user["sub"], "role": user["role"]}


@app.get("/silver/{store_nbr}")
def silver(store_nbr: int, user=Depends(require_roles(SILVER_ROLES))):
    """Silver: cleaned daily sales per family for one store."""
    items = read_layer("silver", store_nbr)
    return {"store_nbr": store_nbr, "count": len(items), "items": items}


@app.get("/gold/model")
def gold_model(user=Depends(require_roles(GOLD_ROLES))):
    """Gold: model results, per-family validation/test accuracy and run summaries."""
    items = read_layer("gold", "model")
    return {"count": len(items), "items": items}


@app.get("/gold/{store_nbr}")
def gold(store_nbr: int, user=Depends(require_roles(GOLD_ROLES))):
    """Gold: daily sales totals for one store."""
    items = read_layer("gold", store_nbr)
    return {"store_nbr": store_nbr, "count": len(items), "items": items}


@app.post("/predict")
def predict(request: PredictRequest, user=Depends(require_roles(PREDICT_ROLES))):
    """Predict sales for one store, product family and date."""
    if request.store_nbr not in STORES.index:
        raise HTTPException(status_code=422, detail=f"Unknown store_nbr {request.store_nbr}")
    store = STORES.loc[request.store_nbr]
    row = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(request.date),
                "store_nbr": request.store_nbr,
                "family": request.family,
                "city": store["city"],
                "state": store["state"],
                "store_type": store["store_type"],
                "cluster": int(store["cluster"]),
                "onpromotion": request.onpromotion,
                "is_holiday": request.is_holiday,
            }
        ]
    )
    prediction = float(np.maximum(MODEL.predict(build_features(row))[0], 0.0))
    return {"prediction": round(prediction, 2), **request.model_dump(mode="json")}


@app.post("/upload")
def upload(file: UploadFile = File(...), user=Depends(require_roles(UPLOAD_ROLES))):
    # 1. Only accept CSV files
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    # 2. Connect to Blob Storage (Azurite, door 10000)
    blob_service = BlobServiceClient.from_connection_string(CONNECTION_STRING)
    container = blob_service.get_container_client(LAKEHOUSE_CONTAINER)

    # 3. Create the "lakehouse" folder if it doesn't exist yet
    try:
        container.create_container()
    except ResourceExistsError:
        pass

    # 4. Save the file inside lakehouse/raw/
    blob_name = f"raw/{file.filename}"
    blob = container.get_blob_client(blob_name)
    blob.upload_blob(file.file, overwrite=True)

    return {"message": "File uploaded to Blob Storage", "blob": blob_name}
