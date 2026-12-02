import base64
import hashlib
import hmac
import json
import os
import time

from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

# --- Settings (in a real app, load these from environment variables) ---
USERNAME = "admin"
PASSWORD = "admin123"
JWT_SECRET = b"day-2-demo-secret"
TOKEN_LIFETIME_SECONDS = 3600

# --- Blob Storage settings (same connection as azurite_crud.py) ---
CONNECTION_STRING = os.getenv(
    "AZURE_STORAGE_CONNECTION_STRING",
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;",
)
LAKEHOUSE_CONTAINER = "lakehouse"


class Login(BaseModel):
    username: str
    password: str


app = FastAPI()
bearer = HTTPBearer()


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


def create_jwt(username):
    """Build a token: header.payload.signature"""
    header = encode_part({"alg": "HS256", "typ": "JWT"})
    payload = encode_part(
        {"sub": username, "exp": int(time.time()) + TOKEN_LIFETIME_SECONDS}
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

        if user_data["exp"] < time.time():
            return None

        return user_data
    except (ValueError, KeyError):
        # Wrong number of parts, bad base64/JSON, or missing "exp"
        return None


# --- Endpoints ---


@app.post("/token")
def create_token(login: Login):
    if login.username != USERNAME or login.password != PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    return {"access_token": create_jwt(login.username), "token_type": "bearer"}


@app.get("/protected")
def protected(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    user = read_jwt(credentials.credentials)

    if user is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    return {"message": f"Hello, {user['sub']}"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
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
