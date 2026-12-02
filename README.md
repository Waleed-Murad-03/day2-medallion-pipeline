# 🏅 Demand Forecasting Data Pipeline: Medallion Architecture on Azure (Local)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Emulators-2496ED?logo=docker&logoColor=white)
![Azure Blob](https://img.shields.io/badge/Azure-Blob%20Storage-0078D4?logo=microsoftazure&logoColor=white)
![Cosmos DB](https://img.shields.io/badge/Azure-Cosmos%20DB-0078D4?logo=microsoftazure&logoColor=white)

An end-to-end **data ingestion pipeline** that takes a raw CSV, lands it in an **Azure Blob Storage data lake**, and refines it into **Bronze → Silver → Gold** layers in **Azure Cosmos DB**.

Everything runs **locally and for free** using Microsoft's official emulators (**Azurite** and the **Cosmos DB Emulator**) in Docker. The same code works against real Azure by changing only the environment variables.

---

## ✨ What it does

1. **Upload**: a FastAPI endpoint (`POST /upload`) receives a CSV file.
2. **Land**: the file is stored in the data lake at `lakehouse/raw/<file>.csv` (Azure Blob Storage).
3. **Ingest**: `ingestion.py` pulls the file from the lake and builds three layers.
4. **Refine**: the layers are written to Cosmos DB (database `day2_lab`):

| Layer         | Container | Items  | What it holds                                                                                           |
| ------------- | --------- | ------ | ------------------------------------------------------------------------------------------------------- |
| 🥉 **Bronze** | `bronze`  | 35,000 | Raw rows exactly as they arrived (plus a unique `id`)                                                   |
| 🥈 **Silver** | `silver`  | 35,000 | Cleaned rows: proper numbers and booleans, missing campaigns filled, snake_case names, a `month` column |
| 🥇 **Gold**   | `gold`    | 180    | Business summary: total and average demand, price and discount **per product per month**                |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U[👤 User] -->|POST /upload<br/>CSV files| A[⚡ FastAPI]
    A -->|upload| L[(🗄️ Blob Storage<br/>lakehouse/raw/*.csv)]

    L -->|Bronze pipeline<br/>join all CSVs into one table<br/>drop unneeded rows and columns| B
    B -->|Silver pipeline<br/>remove NaN, fix mistakes,<br/>cast types| S
    S -->|train| M[🤖 ML model]
    M -->|forecasts| G
    S -->|aggregate metrics| G

    subgraph LAYERS["Medallion layers · Cosmos DB"]
        B[(🥉 Bronze<br/>one table, still dirty)]
        S[(🥈 Silver<br/>clean data)]
        G[(🥇 Gold<br/>forecasts + metrics)]
    end

    subgraph API["⚡ FastAPI serving endpoints"]
        EB[GET /bronze]
        ES[GET /silver]
        EG[GET /gold]
    end

    B --> EB
    S --> ES
    G --> EG
    EB --> E[👥 Employees]
    ES --> E
    EG --> E
```

---

## 📁 Project structure

```
.
├── main.py               # FastAPI app: /token, /protected (JWT auth), /upload (CSV -> Blob)
├── ingestion.py          # Pipeline: Blob -> Bronze -> Silver -> Gold -> Cosmos DB
├── azurite_crud.py       # Smoke test: CRUD on Blob Storage
├── cosmos_crud.py        # Smoke test: CRUD on Cosmos DB
├── docker-compose.yml    # Starts both emulators with one command
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variables the app reads
├── data/
│   └── demand_forecasting_data.csv   # Sample dataset (35,000 rows, 5 products, 2023-2025)
└── README.md
```

---

## 🚀 Getting started

### 1. Prerequisites

- Python 3.12+
- Docker Desktop (running)

### 2. Start the Azure emulators

**Option A: Docker Compose (one command)**

```bash
docker compose up -d
```

**Option B: individual containers**

```bash
docker run -d --name azurite-blob -p 127.0.0.1:10000:10000 -v azurite_data:/data mcr.microsoft.com/azure-storage/azurite azurite-blob --blobHost 0.0.0.0 --blobPort 10000

docker run -d --name cosmos-emulator -p 8081:8081 -p 1234:1234 mcr.microsoft.com/cosmosdb/linux/azure-cosmos-emulator:vnext-preview
```

Wait about a minute for Cosmos DB to start. Its data explorer is at **http://localhost:1234**.

### 3. Set up Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

### 4. Configure environment variables

All settings are read from environment variables (see `.env.example`). Every script also has **emulator defaults built in**, so this step is optional when running locally.

```powershell
$env:AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=<emulator key>;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
$env:COSMOS_ENDPOINT="http://localhost:8081"
$env:COSMOS_KEY="<emulator key>"
$env:COSMOS_DATABASE="day2_lab"
```

> The emulator keys are Microsoft's public, well-known development keys. They only work against the local emulators. Never commit real Azure keys.

### 5. (Optional) Verify the connections

```bash
python azurite_crud.py   # Written / Updated / Deleted: True
python cosmos_crud.py    # quantity 10 -> 20 -> Deleted
```

### 6. Run the API and upload the CSV

```bash
fastapi dev main.py
```

Open **http://127.0.0.1:8000/docs**, go to **POST /upload**, choose `data/demand_forecasting_data.csv` and click **Execute**.

### 7. Run the ingestion pipeline

```bash
python ingestion.py
```

Expected output:

```
Step 1: downloaded 35000 rows from lakehouse/raw/demand_forecasting_data.csv
Step 2-4: bronze=35000, silver=35000, gold=180
Step 5: saving to Cosmos DB (this can take a few minutes)...
   saved 35000 items into 'bronze'
   saved 35000 items into 'silver'
   saved 180 items into 'gold'
Done! Bronze, silver and gold are in Cosmos DB.
```

Open **http://localhost:1234** to browse `day2_lab` → `bronze`, `silver`, `gold`.

---

## 🔌 API endpoints

| Method | Endpoint     | Auth       | Description                                        | Success                | Errors                              |
| ------ | ------------ | ---------- | -------------------------------------------------- | ---------------------- | ----------------------------------- |
| `POST` | `/token`     | none       | Log in with username/password, receive a JWT       | `200` + `access_token` | `401` wrong credentials             |
| `GET`  | `/protected` | Bearer JWT | Example protected route                            | `200` `Hello, admin`   | `401` missing/invalid/expired token |
| `POST` | `/upload`    | none       | Upload a CSV into `lakehouse/raw/` in Blob Storage | `200` + blob path      | `400` not a `.csv` file             |

### Tested scenarios

- ✅ `/token` with correct credentials → `200`; wrong password → `401`
- ✅ `/protected` with a valid token (Swagger **Authorize**) → `200`
- ✅ `/upload` with the CSV → `200`; with a non-CSV file → `400`

---

## 🧹 Transformations in detail

**Bronze**: no changes, only `id = "row-<n>"` added (Cosmos requires a unique id). Partition key: `/Product_ID`.

**Silver**: partition key `/product_id`
| Issue in raw data | Fix |
|---|---|
| All values arrive as text | Cast to `int` / `float` |
| `Public_Holiday` is the text `"True"`/`"False"` | Real boolean |
| ~7,000 empty `Marketing_Campaign` values | Filled with `"None"` |
| Long noisy decimals | Rounded (2 decimals) |
| Mixed column naming | snake_case (`product_id`, `season`, ...) |
| No time grouping column | Added `month` (`YYYY-MM`) |

**Gold**: grouped by `(product_id, month)`: `records`, `total_demand`, `average_demand`, `average_price`, `average_discount`. id = `"<product>-<month>"`, e.g. `P001-2023-01`.

Writes use **upsert**, so the pipeline is **idempotent**: you can run it again without duplicates or errors.

---

## 📊 Dataset

`demand_forecasting_data.csv`: 35,000 daily records for 5 products (P001 to P005), Jan 2023 to Dec 2025.

| Column                                    | Description                              |
| ----------------------------------------- | ---------------------------------------- |
| `Date`                                    | Day of the record                        |
| `Product_ID`                              | Product identifier                       |
| `Base_Sales`                              | Baseline sales level                     |
| `Marketing_Campaign`                      | Social Media, Radio, TV, Email (or none) |
| `Marketing_Effect`                        | Campaign multiplier                      |
| `Seasonal_Trend` / `Seasonal_Effect`      | Season and its multiplier                |
| `Price` / `Discount` / `Competitor_Price` | Pricing information                      |
| `Stock_Availability`                      | Units in stock                           |
| `Public_Holiday`                          | Whether the day was a holiday            |
| `Demand`                                  | **Target**: the demand to forecast       |

---

## 🛠️ Tech stack

| Tool                                  | Role                                          |
| ------------------------------------- | --------------------------------------------- |
| **FastAPI**                           | REST API, file upload, JWT auth, Swagger docs |
| **Azure Blob Storage** (Azurite)      | Data lake for raw files                       |
| **Azure Cosmos DB** (Emulator)        | NoSQL store for the medallion layers          |
| **Docker**                            | Runs both emulators locally                   |
| **azure-storage-blob / azure-cosmos** | Official Azure Python SDKs                    |

---

## 🔭 Possible next steps

- Protect `/upload` with the JWT bearer token
- Expose ingestion as an endpoint (`POST /ingest`)
- Store silver and gold as **Parquet** files in the lake as well
- Train a demand forecasting model on the silver layer
- Deploy to real Azure by switching the environment variables

---

_Built as part of the AI/ML Advanced Technical Training, DevOps Day 2._
