# PROJECT CONTEXT: Favorita Demand Forecast (Team Project)

> **Give this whole file to your AI assistant before asking it to write any code.**
> It is the single source of truth for the team. If your AI suggests something that
> breaks a rule or contract here, reject it and raise it with the team first.
>
> Suggested first message to your AI:
> *"Read PROJECT_CONTEXT.md.
> Follow every contract and rule in it exactly. Do not invent column names, endpoints,
> container names or file paths that are not in this document."*

---

## 1. The goal in one sentence

Build a secure API that **predicts how many units of each product family each store will sell on a given date**, so an inventory manager knows how much stock to order.

Example: *Store 12, BEVERAGES, 2017-08-10 → predicted 2,430 units.*

**Success conditions (from the trainer):**
1. The model beats a simple baseline (lower MAE).
2. The secure API returns a forecast.
3. If data or model checks fail, GitHub blocks the merge.

---

## 3. The flow (architecture)

```
data/raw/*.csv  (Kaggle Favorita files, NOT in git)
      │  pipeline/make_sample.py  → last 100,000 rows of train.csv
      ▼
data/sample/*.csv
      │  FastAPI POST /upload
      ▼
Azure Blob Storage (Azurite)   container: lakehouse   prefix: raw/
      │  pipeline/run_pipeline.py
      ▼
Cosmos DB (emulator)   database: favorita
   bronze      → rows exactly as received + metadata
   silver      → cleaned, typed, joined rows
   quarantine  → rows that failed validation + error reason
   gold        → daily summaries per store and family
   forecasts   → model predictions
   model_metrics → metrics of each trained model
      │
      ▼
ml/train.py → models/model.joblib + models/metrics.json
      │
      ▼
FastAPI (JWT + RBAC) → POST /predict
      │
      ▼
Docker image  +  pytest  +  GitHub Actions (red check blocks merge)
```

---

## 4. The data

Source: Kaggle "Store Sales – Time Series Forecasting" (Corporación Favorita, Ecuador). 7 CSV files.

| File | Use |
|---|---|
| `train.csv` | Main table: `id, date, store_nbr, family, sales, onpromotion`. **We only use the LAST 100,000 rows.** |
| `stores.csv` | `store_nbr, city, state, type, cluster` (54 stores, keep all) |
| `holidays_events.csv` | `date, type, locale, locale_name, description, transferred` |
| `oil.csv` | `date, dcoilwtico` (has missing values) |
| `transactions.csv` | `date, store_nbr, transactions` |
| `test.csv`, `sample_submission.csv` | Kaggle files. Not used for training |

### 4.1 The 100k sample (fixed, everyone uses the same one)
- Sort `train.csv` by `date, store_nbr, family`, take the **last 100,000 rows**.
- Date range: **2017-06-20 → 2017-08-15** (57 days, 1,782 rows per day = 54 stores × 33 families).
- Filter `oil`, `transactions` and `holidays_events` to the same date range. Keep all of `stores`.
- Output folder: `data/sample/` with names `train_100k.csv`, `stores.csv`, `oil.csv`, `transactions.csv`, `holidays_events.csv`.

### 4.2 The time split (fixed dates, never random)

| Set | Share | Dates (inclusive) | Days |
|---|---|---|---|
| **train** | 70% | 2017-06-20 → 2017-07-29 | 40 |
| **validation** | 10% | 2017-07-30 → 2017-08-04 | 6 |
| **test** | 20% | 2017-08-05 → 2017-08-15 | 11 |

Required check: `max(train.date) < min(validation.date)` and `max(validation.date) < min(test.date)`.
Validation is for tuning. Test is used **once** at the end.

---

## 5. Shared contracts (DO NOT CHANGE without team agreement)

### 5.1 Silver column names (snake_case, exact)

| Column | Type | Source |
|---|---|---|
| `id` | str | `"{date}_{store_nbr}_{family_id}"` (see 5.3) |
| `date` | str `YYYY-MM-DD` | train |
| `store_nbr` | int | train |
| `family` | str (UPPERCASE, as in source) | train |
| `sales` | float | train (**the target**) |
| `onpromotion` | int | train |
| `city`, `state` | str | stores |
| `store_type` | str (A–E) | stores.type |
| `cluster` | int | stores |
| `is_holiday` | bool | holidays (national holiday or a local/regional holiday matching the store's city/state, and `transferred == False`) |
| `oil_price` | float | oil, missing values forward-filled then back-filled |
| `transactions` | int or null | transactions |

### 5.2 Model contract
- **Target:** `sales` (numeric → regression).
- **Grain:** one row = one store + one family + one date (Silver grain, NOT monthly Gold).
- **Allowed features** (known before the prediction date):
  `store_nbr, family, onpromotion, store_type, cluster, city, is_holiday, day_of_week, day_of_month, is_weekend, is_payday`
  - `is_payday` = day 15 or the last day of the month (public-sector paydays in Ecuador).
- **Forbidden features (leakage):** `sales`, anything calculated from `sales` on the same or future dates, `transactions`, `oil_price` (unknown on a future date; EDA only).
- `ml/features.py` has ONE function `build_features(df) -> DataFrame` used by BOTH training and the API.
- **Baseline:** `DummyRegressor(strategy="median")` trained on the train set.
- **Model:** one scikit-learn `Pipeline`: numeric → median imputation; categorical → most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`; then a regressor (start with `HistGradientBoostingRegressor` or `RandomForestRegressor`, `random_state=42`).
- **Metrics:** MAE (primary), RMSE, R² for baseline AND model, on validation and test.
- **Gate:** model test MAE < baseline test MAE, otherwise `train.py` exits with an error.
- **Outputs:** `models/model.joblib` (the whole fitted Pipeline), `models/metrics.json`, `models/lookups.json` (stores info + holiday dates the API needs to build features).

`metrics.json` format:
```json
{
  "model_version": "v1",
  "trained_at": "ISO timestamp",
  "train_dates": ["2017-06-20", "2017-07-29"],
  "validation_dates": ["2017-07-30", "2017-08-04"],
  "test_dates": ["2017-08-05", "2017-08-15"],
  "features": ["..."],
  "baseline": {"mae": 0, "rmse": 0, "r2": 0},
  "model": {"mae": 0, "rmse": 0, "r2": 0},
  "beats_baseline": true
}
```

### 5.3 Cosmos DB contract
Database: **`favorita`**

| Container | Partition key | Item `id` format |
|---|---|---|
| `bronze` | `/source_file` | `"{source_file}-{row_number}"` |
| `silver` | `/store_nbr` | `"{date}_{store_nbr}_{family_id}"` |
| `quarantine` | `/source_file` | `"{source_file}-{row_number}"` |
| `gold` | `/store_nbr` | `"{date}_{store_nbr}"` |
| `forecasts` | `/store_nbr` | `"{date}_{store_nbr}_{family_id}"` |
| `model_metrics` | `/model_version` | `"{model_version}"` |
| `monitoring` | `/record_type` | `"pipeline_status"` (one item) · `"pipeline_sources"` (one item: SHA-256 of the source files of the last successful run, `null` during a run) · `"drift_{batch_id}"` (one per run) |

- `family_id` = family with `/` and spaces replaced by `-` (e.g. `BREAD/BAKERY` → `BREAD-BAKERY`). **Cosmos ids cannot contain `/`.**
- Every Bronze item also has: `batch_id`, `ingested_at` (ISO time), `source_file`.
- Quarantine items also have: `error_code`, `error_detail`, `original_row`.
- Gold daily items (`record_type` `daily_store_totals`) have `total_sales`, `total_promotions`, `families_sold`.
- Always use `upsert_item` so the pipeline can run again safely.
- Save in parallel (`ThreadPoolExecutor`, about 16 workers), like Day 2.

### 5.4 API contract

**Users for the demo** (hard-coded in `app/auth.py`):

| Username | Password | Role |
|---|---|---|
| `admin` | `admin123` | `admin` |
| `engineer` | `engineer123` | `data_engineer` |
| `analyst` | `analyst123` | `analyst` |
| `viewer` | `viewer123` | `viewer` |

**Endpoints and allowed roles:**

| Method | Path | Allowed roles | Returns |
|---|---|---|---|
| GET | `/health` | public | `{"status": "ok"}` |
| GET | `/metrics` | public | Prometheus text format (see `app/monitoring.py`) |
| POST | `/token` | public | `{"access_token": "...", "token_type": "bearer"}`, the JWT contains `sub` and `role` |
| POST | `/upload` | admin, data_engineer | uploads one CSV to `lakehouse/raw/`; starts the pipeline once all 4 source files are there, unless they are the same as the last successful run's |
| GET | `/gold/{store_nbr}` | admin, analyst | gold items for a store |
| POST | `/predict` | admin, viewer | `{"prediction": number}` |

**`/predict` request body:**
```json
{ "store_nbr": 12, "family": "BEVERAGES", "date": "2017-08-10", "onpromotion": 5 }
```
The API builds the other features with `build_features()` and `lookups.json`.

**Status codes (each one must be tested):**
- `200` valid token + allowed role + valid body
- `401` missing, wrong, or expired token
- `403` valid token but role not allowed
- `422` missing field or wrong type

The model loads **once at startup**. If `model.joblib` is missing, the app must fail to start.

### 5.5 Environment variables (`.env.example`)
```
AZURE_STORAGE_CONNECTION_STRING=...emulator default...
COSMOS_ENDPOINT=http://localhost:8081
COSMOS_KEY=...emulator default...
COSMOS_DATABASE=favorita
JWT_SECRET=change-me
MODEL_PATH=models/model.joblib
```
Read every setting with `os.getenv("NAME", default)`. **Never hard-code real secrets. Never commit `.env`.**

---

## 6. Repo structure

```
.
├── PROJECT_CONTEXT.md          # this file
├── README.md
├── docker-compose.yml          # Azurite + Cosmos emulators
├── Dockerfile                  # API image (code + model, no secrets)
├── requirements.txt            # pinned versions
├── .env.example
├── .gitignore                  # data/, .venv/, __pycache__/, .env
├── .github/workflows/ci.yml
├── app/            main.py, auth.py, schemas.py
├── pipeline/       make_sample.py, cosmos_client.py, bronze.py, silver.py, gold.py, run_pipeline.py
├── scripts/        azurite_crud.py, cosmos_crud.py   (smoke tests)
├── ml/             features.py, split.py, train.py
├── models/         model.joblib, metrics.json, lookups.json
├── notebooks/      eda.ipynb
├── tests/
│   ├── fixtures/sample_train.csv   (~2,000 rows covering all 3 split periods)
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_api.py
│   └── test_docker.py
└── data/           (NOT in git)  raw/  sample/
```

---

## 9. Git rules

1. **Never push directly to `main`.** Always use a branch + Pull Request.
2. Branch names: `feature/<task>`, e.g. `feature/silver-validation`, `feature/ci-tests`.
3. Run `git pull origin main` before starting work every day.
4. Small commits with clear messages: `add silver validation`, `fix 422 test`.
5. Every PR needs **1 review** from a teammate and a **green CI check** before merge.
6. PR description must include: what changed, why, how you tested it (paste output), and what the AI wrote vs what you changed.
7. **Never commit:** `data/`, `.venv/`, `.env`, `__pycache__/`, big files (> 50 MB).
8. Do not change a contract in section 5 alone. Agree it with the team, then update this file in a PR.

---

## 10. Coding rules (for you AND your AI)

1. Python 3.12. Libraries: `fastapi`, `pydantic`, `python-multipart`, `azure-storage-blob`, `azure-cosmos`, `pandas`, `scikit-learn`, `joblib`, `pytest`, `httpx`. Add new libraries to `requirements.txt` with a pinned version, and tell the team.
2. Use **exactly** the names in section 5: columns, containers, endpoints, roles, file paths.
3. All settings come from environment variables with `os.getenv(...)` and emulator defaults.
4. Every script can be run again safely (use `upsert_item`, `create_*_if_not_exists`).
5. Keep functions small and named clearly. Add a short docstring to each.
6. Print clear progress messages (`Step 2: saved 100000 items into 'bronze'`).
7. Do not train the model inside the API. Load it once at startup.
8. No random train/test split. Use the fixed dates.
9. Tests must run **without Docker containers or the big data** (use `tests/fixtures/` and mocks), so they work in GitHub Actions.
10. AI output is a draft. **Read it, run it, and understand it before you commit.** You are responsible for it.

---

## 11. Local setup (everyone)

```bash
git clone <repo-url>
cd <repo>
python -m venv .venv
.\.venv\Scripts\Activate.ps1         # Windows
pip install -r requirements.txt
docker compose up -d                  # Azurite + Cosmos (wait about 1 minute)
python scripts/azurite_crud.py        # should print Deleted: True
python scripts/cosmos_crud.py         # should print Deleted: product-1
```
Put the Kaggle CSVs in `data/raw/` (shared on Teams/Drive).
Cosmos viewer: http://localhost:1234. API docs: http://127.0.0.1:8000/docs

**Sharing:** we share code through GitHub. Each person runs their OWN containers from the same `docker-compose.yml`, and fills them by running the pipeline. Containers are not shared.

---

## 12. Definition of done (whole project)

- [ ] Pipeline fills bronze, silver, quarantine and gold in Cosmos from the 100k sample
- [ ] EDA notebook with 5 findings
- [ ] Time split 70/10/20 with the order assertion
- [ ] Model beats the median baseline on test MAE; `metrics.json` saved
- [ ] `/predict` returns 200 for viewer/admin, 401 without a token, 403 for other roles, 422 for a bad body
- [ ] Docker image builds and `/predict` works inside it
- [ ] pytest passes: data, model, API, Docker
- [ ] GitHub Actions blocks a broken PR (red) and allows a fixed one (green)
- [ ] README explains how to run everything + one known limitation
