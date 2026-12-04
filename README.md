# 🏅 Favorita Demand Forecast: Medallion Pipeline on Azure + FastAPI

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-RBAC%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Azure%20emulators-2496ED?logo=docker&logoColor=white)
![Azure Blob](https://img.shields.io/badge/Azure-Blob%20Storage-0078D4?logo=microsoftazure&logoColor=white)
![Cosmos DB](https://img.shields.io/badge/Azure-Cosmos%20DB-0078D4?logo=microsoftazure&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-model-F7931E?logo=scikitlearn&logoColor=white)

**Goal:** predict how many units of each product family a store will sell on a given day, so an inventory manager knows how much stock to order.

We built a complete pipeline: a raw CSV goes into **Azure Blob Storage**, then through a **Bronze → Silver → Gold** medallion architecture in **Azure Cosmos DB**, a **machine learning model** is trained on the clean Silver data, and a **FastAPI** backend with **role-based access control (RBAC)** serves Silver data, Gold results and real-time predictions.

Everything runs **locally and for free** with Microsoft's official Azure emulators (**Azurite** for Blob Storage, the **Cosmos DB Emulator**) in Docker. The same code works against real Azure by changing only the environment variables.

**Team:** Waleed Murad · Lorenzo Trombetta · Diya Madhusudan · Sreedevi

---

## 🗺️ The whole flow

```mermaid
flowchart TD
    A["📄 Kaggle CSVs (Favorita)"] --> B["✂️ make_sample.py: last 300k rows"]
    B -->|"POST /upload"| C[("🗄️ Blob Storage: lakehouse/raw/")]
    C -->|"read files"| D[("🥉 Bronze: Cosmos")]
    D -->|"read Bronze back + clean"| E[("🥈 Silver: Cosmos")]
    D -.->|"bad rows"| Q[("🚫 Quarantine: Cosmos")]
    E -->|"read Silver back + train"| M["🤖 ML model"]
    M --> G[("🥇 Gold: Cosmos")]
    E --> G
    G --> API["⚡ FastAPI with RBAC"]
    E --> API
    M -->|"model.joblib"| API
```

**Each layer reads the layer before it back from Cosmos DB.** Nothing is passed along in memory, so every layer is a real checkpoint that can be inspected or re-run.

---

## ✅ How each requirement is met

| Assignment requirement     | Where it happens                                       | What we did                                                                                                                                                                                                                                                    |
| -------------------------- | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Raw → Blob → Bronze** | `app/main.py` (`/upload`), `pipeline/bronze.py`        | The CSVs are uploaded through the API into Blob container `lakehouse/raw/`. The ingestion step reads them **from Blob** and writes the raw records into the Cosmos `bronze` container, with metadata (`batch_id`, `ingested_at`, `source_file`, `row_number`). |
| **2. Bronze → Silver**     | `pipeline/silver.py`                                   | Pulls Bronze **from Cosmos**, validates every row (bad rows go to `quarantine` with a reason), converts types, fills missing values, joins stores, holidays and transactions, builds an `is_holiday` flag, and pushes the result into `silver`.                |
| **3. Silver → ML → Gold**  | `ml/load_silver.py`, `ml/train.py`, `pipeline/gold.py` | Pulls Silver **from Cosmos**, engineers features, encodes categories, trains and evaluates the model, then pushes into `gold`: the **evaluation metrics** (overall and per family) **and every validation prediction** (actual vs predicted).                  |
| **4. FastAPI**             | `app/main.py`                                          | Endpoints to upload data, query Silver, query Gold and model results, and get **real-time predictions**, all protected by JWT login + RBAC.                                                                                                                    |

---

## 🔍 Step 0: Exploratory Data Analysis (EDA)

We started with EDA (`notebooks/eda.ipynb`) to decide **what data to keep** before building the pipeline:

- **Sample size:** the full `train.csv` has 3 million rows, so we use the **last 168 full days** (1 Mar → 15 Aug 2017) = **299,376 rows**.
- **Top 5 product families:** GROCERY I, BEVERAGES, PRODUCE, CLEANING and DAIRY make up about **81% of all sales**, so we focus on them (45,360 rows).
- **Oil price dropped:** low correlation with sales.
- **No leakage:** `transactions` and same-day sales are **not** used as model features, because they are unknown on the day you want to predict.
- **Feature selection:** each candidate feature was checked for redundancy and for how much it helps the model, overall and per product family.

---

## 🥉🥈🥇 The three layers

| Layer             | Cosmos container | Items  | What it holds                                                                                                                      |
| ----------------- | ---------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| 🥉 **Bronze**     | `bronze`         | 54,462 | The rows we kept (top-5 families + stores, transactions, holidays), **values exactly as received** (text), plus ingestion metadata |
| 🚫 **Quarantine** | `quarantine`     | 0      | Rows that failed validation, with an error code. The data was clean, so it is empty, but the check exists and runs every time      |
| 🥈 **Silver**     | `silver`         | 45,360 | One row per **date + store + family**: real numbers and booleans, store info, `is_holiday`, transactions                           |
| 🥇 **Gold**       | `gold`           | 18,263 | `daily_store_totals` (9,072) + `model_family_metrics` and `model_summary` (11) + **`validation_prediction`** (9,180)               |

### What "cleaning" means in Silver

- Text becomes real types: `"65"` → `65`, `"False"` → `False`, dates become real dates
- Validation: required columns, no missing or negative sales, valid dates, known stores, no duplicates
- Missing transactions are kept as empty (null), never guessed
- Holidays: national ones count for every store, regional ones only for that state, local ones only for that city; transferred holidays are ignored
- Joins: each sales row gets its store's city, state, type and cluster

### Database: `favorita` (Cosmos DB)

| Container          | Partition key                                    |
| ------------------ | ------------------------------------------------ |
| bronze, quarantine | `/source_file`                                   |
| silver, gold       | `/store_nbr` (model summary items use `"model"`) |
| monitoring         | `/record_type`: `pipeline_status` (current stage), `drift_snapshot` (one per run) |

---

## 🤖 The model

- **Target:** `sales` (regression)
- **Features:** day of week, day of month, weekend, payday (15th and month end), store number, family, city, state, store type, cluster, number of items on promotion, holiday flag
- **Feature engineering + encoding:** calendar features are built in `ml/features.py`; categories are encoded with `OrdinalEncoder` inside one scikit-learn `Pipeline`, so training and the API use exactly the same steps
- **Model:** `HistGradientBoostingRegressor`, tuned over 108 settings on the validation set
- **Split by time, never random** (the future must never leak into training):

| Set        | Dates                | Rows   |
| ---------- | -------------------- | ------ |
| Train      | 1 Mar → 26 Jun 2017  | 31,860 |
| Validation | 27 Jun → 30 Jul 2017 | 9,180  |
| Test       | 31 Jul → 15 Aug 2017 | 4,320  |

### Results

| Model                                   | Validation MAE | Test MAE  | Test R²   |
| --------------------------------------- | -------------- | --------- | --------- |
| **Our model**                           | **316.1**      | **400.4** | **0.903** |
| Seasonal naive (same weekday last week) | 383.9          | 496.9     | 0.852     |
| Store × family median                   | 574.0          | 488.1     | 0.871     |
| Global median                           | 1,654.7        | 1,600.5   | −0.104    |

✅ The model **beats the best simple baseline by 19.4%** on test MAE.
Test accuracy (1 − WAPE) by family: PRODUCE 87%, GROCERY I 86%, DAIRY 82%, BEVERAGES 81%, CLEANING 79% (**84% overall**).

Saved to `ml/artifacts/`: `model.joblib`, `metrics.json`, `comparison.csv`.

---

## 🔐 API + RBAC

Log in with `POST /token` to get a JWT that carries your **role**, then send it as `Authorization: Bearer <token>` (in `/docs`, use the **Authorize** button).

**Demo users**

| Username   | Password      | Role                   |
| ---------- | ------------- | ---------------------- |
| `admin`    | `admin123`    | admin                  |
| `engineer` | `engineer123` | data_engineer          |
| `analyst`  | `analyst123`  | analyst                |
| `viewer`   | `viewer123`   | viewer (store manager) |

**Who can open which door**

| Endpoint                  | What it does                                           | admin  | engineer | analyst | viewer |
| ------------------------- | ------------------------------------------------------ | :----: | :------: | :-----: | :----: |
| `GET /health`             | API is alive                                           | public |  public  | public  | public |
| `GET /metrics`            | Prometheus metrics (counts and scores, no data rows)   | public |  public  | public  | public |
| `POST /token`             | Log in                                                 | public |  public  | public  | public |
| `GET /me`                 | Who am I                                               |   ✅   |    ✅    |   ✅    |   ✅   |
| `POST /upload`            | Upload a CSV to Blob                                   |   ✅   |    ✅    |   ❌    |   ❌   |
| `GET /silver/{store_nbr}` | Clean Silver rows for a store                          |   ✅   |    ✅    |   ✅    |   ❌   |
| `GET /gold/{store_nbr}`   | Gold daily totals + validation predictions for a store |   ✅   |    ❌    |   ✅    |   ❌   |
| `GET /gold/model`         | Model metrics per family + summary                     |   ✅   |    ❌    |   ✅    |   ❌   |
| `POST /predict`           | Real-time prediction                                   |   ✅   |    ❌    |   ❌    |   ✅   |

**Status codes:** `200` OK · `401` missing, wrong or expired token · `403` valid token but role not allowed · `422` invalid request body

**Example `/predict` body:**

```json
{
  "store_nbr": 12,
  "family": "BEVERAGES",
  "date": "2017-08-10",
  "onpromotion": 5
}
```

→ `{"prediction": 1242.79, ...}`

---

## 🚀 How to run it

### 🐳 Option A: everything in Docker (recommended)

```powershell
# 1. Put the Kaggle CSVs in data\raw\ and make the 300k sample (data\sample\), once
python pipeline/make_sample.py

# 2. Build and start the stack (this does NOT run the pipeline)
docker compose up -d --build
```

3. Open **http://127.0.0.1:8000/docs** → log in as `engineer` → **Authorize** → `POST /upload` these 4 files from `data\sample\`: `train_300k.csv`, `stores.csv`, `transactions.csv`, `holidays_events.csv`. The upload that completes the set **starts the pipeline** (its answer says `"pipeline": "started"`); follow it with `docker compose logs -f api` (bronze → silver → train → gold → drift, 10–30 min). When it succeeds, `/predict` serves the new model.

| Service | What it does |
|---|---|
| `azurite-blob`, `cosmos-emulator` | Blob lakehouse + Cosmos medallion layers |
| `api` | **http://127.0.0.1:8000/docs**. Serves the model in the `model_artifacts` volume (the committed one until the first run). `POST /upload` is the only pipeline trigger: once the 4 files are in `lakehouse/raw/`, each upload of one of them runs the pipeline inside this container. Uploads during a run get **409** |
| `prometheus`, `grafana` | Live developer dashboard: see [📈 Monitoring](#-monitoring-prometheus--grafana) |

- Retrain: upload a changed version of any of the 4 files (for example a newer `train_300k.csv`). Re-uploading the same content does nothing (`"pipeline": "not started: same files as the last successful run"`): `/upload` saves each file's SHA-256 with it and compares the 4 with the last successful run's. After a failed run the same files start a new run.

### 🐍 Option B: run locally with Python

**Needs:** Python 3.12, Docker Desktop, and the Kaggle "Store Sales – Time Series Forecasting" files.

```powershell
# 1. Python environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Start the Azure emulators (Azurite + Cosmos DB), then wait about 1 minute
docker compose up -d

# 3. Put the Kaggle CSVs in data\raw\ and make the 300k sample (data\sample\)
python pipeline/make_sample.py

# 4. Start the API
fastapi dev app/main.py
```

5. Open **http://127.0.0.1:8000/docs** → log in as `engineer` → **Authorize** → `POST /upload` these 4 files from `data\sample\`: `train_300k.csv`, `stores.csv`, `transactions.csv`, `holidays_events.csv`. The last one starts the whole pipeline (Blob → Bronze → Silver → model → Gold → drift); it prints to the `fastapi dev` terminal.

Training tries 108 settings, so this takes about 10–30 minutes. Expected end:

```
saved 54,462 items into 'bronze'
saved 45,360 items into 'silver'
saved 0 items into 'quarantine'
saved 18,263 items into 'gold'
saved 1 items into 'monitoring'
Done!
```

7. Browse the layers at **http://localhost:1234** (database `favorita`), and try the API in `/docs`.

**Tests** need none of the above (no Docker, no `data/`): `pip install -r requirements-dev.txt`, then `pytest`. GitHub Actions runs them on every pull request; see [docs/TESTING.md](docs/TESTING.md).

> `data/` is in `.gitignore`: the Kaggle files are too big for GitHub. The emulator keys in the code and `.env.example` are Microsoft's public development keys; never commit real Azure keys.

---

## 📈 Monitoring: Prometheus + Grafana

A live dashboard for developers, started by `docker compose up` with everything else. It shows what is happening **now**: no sales data goes to Prometheus.

```
Cosmos DB ──read on each scrape──► API GET /metrics ◄──every 10 s── Prometheus ◄── Grafana
```

| What | Where |
| --- | --- |
| **Grafana** dashboard | **http://127.0.0.1:3000**, user `admin`, password `GRAFANA_ADMIN_PASSWORD` from `.env` (copy `.env.example`), default `favorita-grafana` |
| Prometheus (queries, targets) | http://127.0.0.1:9090 |
| Raw metrics | http://127.0.0.1:8000/metrics (what each metric means: `app/monitoring.py`) |

Grafana reads the password **only on its first start** (then it is kept in the `grafana_data` volume); to change it later: `docker compose exec grafana grafana cli admin reset-admin-password <new password>`. The data source and the dashboard are provisioned from `monitoring/`, so edit the JSON in the repo, not in the UI.

**Panels:** pipeline status and stage over time · items per layer · model accuracy, R², MAE/RMSE vs the seasonal-naive baseline, scores per family · API request rate, p95 latency, error responses, `/predict` outcomes · drift.

The pipeline, layer and model panels show **No data** until the first pipeline run (started by `POST /upload`); during a run the stage panel follows it live.

### Drift

At the end of every run, the pipeline saves a **drift snapshot** to the Cosmos `monitoring` container (step 4, `pipeline/drift.py`), compared with the **first run**:

| Check | Method | 🟢 OK | 🟡 Warning | 🔴 Drift |
| --- | --- | --- | --- | --- |
| Data drift: `sales`, `onpromotion`, `transactions` | PSI on 10 bins cut at the first run's deciles | < 0.10 | 0.10–0.25 | ≥ 0.25 |
| Model drift | MAE on each test week (rows with real sales) vs the same week of the first run | < +10% | +10–25% | ≥ +25% |

With only one run there is nothing to compare: the drift panels show **Not enough data yet**. The model is never retrained by this step; it uses the model that run trained.

**Try it:** make a changed copy of the train file and upload it; the upload re-runs the pipeline:

```powershell
# 1. 50% more sales and more promotions. Keep the file name and the rows: the time split checks the row counts.
New-Item -ItemType Directory -Force data\drift
python -c "import pandas as pd; d = pd.read_csv('data/sample/train_300k.csv'); d['sales'] *= 1.5; d['onpromotion'] = d['onpromotion'] * 2 + 3; d.to_csv('data/drift/train_300k.csv', index=False)"

# 2. Upload it with POST /upload: replaces lakehouse/raw/train_300k.csv and starts the pipeline
$token = (Invoke-RestMethod -Method Post http://127.0.0.1:8000/token -ContentType application/json -Body '{"username":"engineer","password":"engineer123"}').access_token
curl.exe -H "Authorization: Bearer $token" -F "file=@data/drift/train_300k.csv" http://127.0.0.1:8000/upload
```

While it runs, the stage panel moves through bronze → silver → training → gold → drift → complete. Then the drift row changes colour: `onpromotion` turns red (PSI ≈ 0.78), `sales` yellow (PSI ≈ 0.18: ×1.5 moves each value only about one decile bin, though its mean is +50%), the model red (its error grows with the sales), and `transactions` stays green. To go back to green, upload the original `data/sample/train_300k.csv`.

---

## 📁 Project structure

```
.
├── app/
│   ├── main.py              # FastAPI: login, RBAC, /upload (starts the pipeline), /silver, /gold, /predict, /metrics
│   └── monitoring.py        # Prometheus metrics: API traffic + pipeline, model and drift state
├── pipeline/
│   ├── make_sample.py       # Kaggle files → 300k sample in data/sample/
│   ├── bronze.py            # Blob → Bronze
│   ├── silver.py            # Bronze → Silver + Quarantine (cleaning, validation, joins)
│   ├── gold.py              # Silver + model results → Gold
│   ├── cosmos_client.py     # Cosmos helpers: save and read containers
│   ├── status.py            # Current pipeline stage, for the dashboard
│   ├── drift.py             # Drift snapshot: this run vs the first run
│   └── run_pipeline.py      # Runs every layer in order, each reading the one before
├── ml/
│   ├── load_silver.py       # Reads Silver from Cosmos
│   ├── features.py          # Feature engineering (shared by training and the API)
│   ├── split.py             # Chronological train / validation / test split
│   ├── baselines.py         # Simple baselines the model must beat
│   ├── train.py             # Tuning, evaluation, artifacts
│   └── artifacts/           # model.joblib, metrics.json, comparison.csv
├── monitoring/              # prometheus.yml + Grafana data source and dashboard (provisioned)
├── notebooks/eda.ipynb      # Exploratory data analysis
├── scripts/                 # Blob and Cosmos smoke tests
├── docker-compose.yml       # Emulators + API (runs the pipeline on upload) + monitoring
├── Dockerfile               # One image for the API and the pipeline it runs
├── tests/                   # pytest suite + small fixture CSVs (see docs/TESTING.md)
├── docs/                    # Topic docs (testing and CI)
├── .github/workflows/ci.yml # CI: runs pytest on every pull request and push to main
├── requirements.txt         # Pinned runtime packages
├── requirements-dev.txt     # + test tools (pytest, httpx)
├── pytest.ini
├── .env.example
└── PROJECT_CONTEXT.md       # Team rules and contracts
```

---

## 💡 Key design decision

**Each layer reads the previous layer back from Cosmos DB instead of passing data in memory.** It is slower, but it makes every layer a real checkpoint: if Silver fails, it can be rebuilt from the saved Bronze without downloading anything again, and anyone can open Cosmos and see exactly what each layer produced.

## 🔭 What we would improve with more time

- Forecast **all 33 product families** and a longer history (yearly seasonality, Christmas)
- Add **sales lag features** (for example last month's sales) shifted far enough to avoid leakage
- Store real users and hashed passwords instead of demo users
- **Build the Docker image in CI**
- Deploy to **real Azure** by switching the environment variables

## ⚠️ Known limitations

- Only 5 product families and 168 days, so no yearly seasonality
- Holiday and payday effects have few dates to learn from in this window
- The demo users and secret key are hard-coded for the class demo
