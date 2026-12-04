"""Sales API with role-based access control (RBAC).

Log in with POST /token to get a JWT that carries your role, then send it as
"Authorization: Bearer <token>". Each endpoint only lets some roles in:

    endpoint                 admin  data_engineer  analyst  viewer
    GET  /silver/{store}       x          x            x
    GET  /gold/{store}         x                       x
    GET  /gold/model           x                       x
    POST /predict              x                                  x
    POST /upload               x          x

POST /upload is the only thing that starts the pipeline: once all four source files
(pipeline.bronze.SOURCE_FILES) are in lakehouse/raw/, each upload of one of them starts
python -m pipeline.run_pipeline in a child process, and /predict serves the model that
run trains as soon as it succeeds. One run at a time: uploads during a run get 409.
Idempotent: each file's SHA-256 is saved with it, and a run is skipped when the four
files are the same as the last successful run's (pipeline/status.py read_built_from).

401 = missing, wrong or expired token. 403 = valid token, role not allowed.
GET /health and GET /metrics (Prometheus, see app/monitoring.py) need no token.
Run from the repo root: fastapi dev app/main.py
"""

import base64
import hashlib
import hmac
import json
import os
import subprocess
import sys
import threading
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
from pipeline.bronze import CONNECTION_STRING, LAKEHOUSE_CONTAINER, RAW_PREFIX, SOURCE_FILES
from pipeline.cosmos_client import get_container, get_database
from pipeline.status import read_built_from, save_built_from

ROOT = Path(__file__).resolve().parent.parent

# --- Settings ---
JWT_SECRET = os.getenv("JWT_SECRET", "day-2-demo-secret").encode()
TOKEN_LIFETIME_SECONDS = 3600
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "ml" / "artifacts" / "model.joblib"))
STORES_PATH = Path(os.getenv("STORES_PATH", ROOT / "data" / "sample" / "stores.csv"))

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


# --- Pipeline runs started by /upload ---

pipeline_lock = threading.Lock()  # held while a pipeline run is going


def raw_fingerprint(container):
    """Return {source file: SHA-256} of lakehouse/raw/, None for a missing file."""
    blobs = container.list_blobs(name_starts_with=RAW_PREFIX, include=["metadata"])
    in_raw = {blob.name: blob for blob in blobs}
    fingerprint = {}
    for name in SOURCE_FILES:
        blob = in_raw.get(RAW_PREFIX + name)
        if blob is None:
            fingerprint[name] = None
        elif (blob.metadata or {}).get("sha256"):
            fingerprint[name] = blob.metadata["sha256"]
        else:  # saved without a hash (before this check existed, or by another tool)
            data = container.download_blob(blob.name).readall()
            fingerprint[name] = hashlib.sha256(data).hexdigest()
    return fingerprint


def run_pipeline_then_reload_model(fingerprint):
    """Run the pipeline in a child process; on success, serve its model and record its files."""
    global MODEL
    try:
        # The layers are being rewritten: until this run succeeds they match no set of files
        save_built_from(get_database(), None)
        # Its output goes to the API's log (docker compose logs -f api)
        result = subprocess.run([sys.executable, "-m", "pipeline.run_pipeline"], cwd=ROOT)
        if result.returncode == 0:
            MODEL = joblib.load(MODEL_PATH)
            save_built_from(get_database(), fingerprint)
    finally:
        pipeline_lock.release()


def start_pipeline(fingerprint):
    """Start a pipeline run in the background; return False if one is already going."""
    if not pipeline_lock.acquire(blocking=False):
        return False
    threading.Thread(
        target=run_pipeline_then_reload_model, args=(fingerprint,), daemon=True
    ).start()
    return True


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
    """Save a CSV to lakehouse/raw/; start the pipeline when all its source files are there."""
    # 1. Only accept CSV files, and do not swap files under a running pipeline
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")
    if pipeline_lock.locked():
        raise HTTPException(
            status_code=409, detail="The pipeline is running: upload again when it has finished"
        )

    # 2. Connect to Blob Storage (Azurite, door 10000)
    blob_service = BlobServiceClient.from_connection_string(CONNECTION_STRING)
    container = blob_service.get_container_client(LAKEHOUSE_CONTAINER)

    # 3. Create the "lakehouse" folder if it doesn't exist yet
    try:
        container.create_container()
    except ResourceExistsError:
        pass

    # 4. Save the file inside lakehouse/raw/, with the SHA-256 of its content
    data = file.file.read()
    blob_name = f"{RAW_PREFIX}{file.filename}"
    blob = container.get_blob_client(blob_name)
    blob.upload_blob(data, overwrite=True, metadata={"sha256": hashlib.sha256(data).hexdigest()})

    # 5. Start the pipeline once every file it reads is in lakehouse/raw/,
    #    unless the layers were already built from exactly these files
    fingerprint = raw_fingerprint(container)
    missing = [name for name, sha256 in fingerprint.items() if sha256 is None]
    if file.filename not in SOURCE_FILES:
        pipeline = f"not started: it only reads {', '.join(SOURCE_FILES)}"
    elif missing:
        pipeline = f"not started: still missing {', '.join(missing)}"
    elif fingerprint == read_built_from(get_database()):
        pipeline = "not started: same files as the last successful run"
    elif start_pipeline(fingerprint):
        pipeline = "started"
    else:
        pipeline = "not started: a run is already going"

    return {"message": "File uploaded to Blob Storage", "blob": blob_name, "pipeline": pipeline}
