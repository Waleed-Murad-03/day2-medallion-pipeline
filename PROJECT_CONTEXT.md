# PROJECT CONTEXT: Favorita Demand Forecast (Team Project)

> **Give this whole file to your AI assistant before asking it to write any code.**
> It is the single source of truth for the team. If your AI suggests something that
> breaks a rule or contract here, reject it and ask Waleed first.
>
> Suggested first message to your AI:
> *"Read PROJECT_CONTEXT.md. I am <your name>. Only work on my tasks and my folders.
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

## 2. Team and ownership

| Member | Role | Owns these folders/files | Main deliverables |
|---|---|---|---|
| **Waleed** (lead) | Infra, API, RBAC, Docker, CI | `app/`, `Dockerfile`, `docker-compose.yml`, `.github/`, `README.md`, this file | Repo setup, JWT + roles, `/upload`, `/predict`, API tests, Docker image, GitHub Actions, final demo |
| **Lorenzo** | Data engineer | `pipeline/`, `scripts/` | 100k sample, Bronze / Silver / Quarantine / Gold in Cosmos, ingestion metadata |
| **Diya** | Data analyst + data quality | `notebooks/`, `tests/test_data.py`, `tests/fixtures/` | EDA notebook + findings, data validation rules, small CI sample file, data tests |
| **Shreedive** | ML engineer | `ml/`, `models/`, `tests/test_model.py` | Features, 70/10/20 time split, baseline vs model, `model.joblib`, `metrics.json`, model tests |

**Rule: only edit your own folders.** If you need a change in someone else's file, ask them or open a PR and tag them.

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

## 5. Shared contracts (DO NOT CHANGE without the lead)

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

- `family_id` = family with `/` and spaces replaced by `-` (e.g. `BREAD/BAKERY` → `BREAD-BAKERY`). **Cosmos ids cannot contain `/`.**
- Every Bronze item also has: `batch_id`, `ingested_at` (ISO time), `source_file`.
- Quarantine items also have: `error_code`, `error_detail`, `original_row`.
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
| POST | `/token` | public | `{"access_token": "...", "token_type": "bearer"}`, the JWT contains `sub` and `role` |
| POST | `/upload` | admin, data_engineer | uploads one CSV to `lakehouse/raw/` |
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
├── app/            (Waleed)    main.py, auth.py, schemas.py
├── pipeline/       (Lorenzo)   make_sample.py, cosmos_client.py, bronze.py, silver.py, gold.py, run_pipeline.py
├── scripts/        (Lorenzo)   azurite_crud.py, cosmos_crud.py   (smoke tests)
├── ml/             (Shreedive) features.py, split.py, train.py
├── models/         (Shreedive) model.joblib, metrics.json, lookups.json
├── notebooks/      (Diya)      eda.ipynb
├── tests/
│   ├── fixtures/sample_train.csv   (Diya: ~2,000 rows covering all 3 split periods)
│   ├── test_data.py   (Diya)
│   ├── test_model.py  (Shreedive)
│   ├── test_api.py    (Waleed)
│   └── test_docker.py (Waleed)
└── data/           (NOT in git)  raw/  sample/
```

---

## 7. Tasks per person (in order)

### Waleed (lead)
1. Create the repo skeleton (all folders + this file + `.gitignore`, `requirements.txt`, `.env.example`, `docker-compose.yml`). Add collaborators. Protect `main`.
2. `app/auth.py`: JWT login with `role` in the token, plus `require_roles(*roles)` dependency (401 / 403).
3. `app/main.py`: `/health`, `/token`, `/upload`, `/gold/{store_nbr}`, `/predict` (start with a temporary DummyRegressor until Shreedive's model is ready).
4. `tests/test_api.py`: 200 / 401 / 403 / 422 for every protected endpoint, using `TestClient`.
5. `Dockerfile` + `tests/test_docker.py`: the image builds, `model.joblib` is inside, no `.env` copied.
6. `.github/workflows/ci.yml`: on pull request to main → install → pytest → upload evidence → docker build (only if tests pass). Make the check required.
7. README + final demo.

### Lorenzo
1. `pipeline/make_sample.py`: creates `data/sample/` exactly as in section 4.1. Share the sample files with the team (Teams/Drive).
2. `pipeline/cosmos_client.py`: one helper to get the database/containers (reads env vars).
3. `pipeline/bronze.py`: read files from Blob `lakehouse/raw/`, write to `bronze` with metadata.
4. `pipeline/silver.py`: types, oil fill, joins, `is_holiday`, validation. Valid rows → `silver`, bad rows → `quarantine`.
5. `pipeline/gold.py`: daily totals per store (`total_sales`, `total_promotions`, `families_sold`) → `gold`.
6. `pipeline/run_pipeline.py`: runs bronze → silver → gold and prints counts.
7. After Shreedive's model exists: write test-period predictions into `forecasts` and metrics into `model_metrics`.

### Diya
1. `notebooks/eda.ipynb` using `data/sample/`:
   - sales over time
   - by day of week
   - by store type
   - by family
   - promotions vs sales
   - holidays vs sales
   - oil vs sales
   - zero-sales share
2. Write 5 key findings at the end of the notebook and send them to Waleed for the README.
3. Define the validation rules (required columns, no missing `sales`, no negative sales, valid dates, `store_nbr` exists in stores, no duplicate `date+store_nbr+family`) and give them to Lorenzo for Silver.
4. `tests/fixtures/sample_train.csv`: about 2,000 rows taken from all three split periods (a few stores, all families), same columns as Silver.
5. `tests/test_data.py`: required columns, no missing target, valid time order, no duplicate keys, broken data makes a test fail.

### Shreedive
1. `ml/features.py`: `build_features(df)` exactly as in section 5.2.
2. `ml/split.py`: split by the fixed dates in section 4.2 + the order assertion.
3. `ml/train.py`: baseline vs model, metrics on validation and test, gate, save `model.joblib`, `metrics.json`, `lookups.json`. Must also run on `tests/fixtures/sample_train.csv` (for CI) via a `--data` argument.
4. `tests/test_model.py`: split order correct, metrics file complete, model beats baseline, artifact loads and predicts.
5. Share the final metrics with the team.

---

## 8. Order of work (who waits for whom)

```
Day 0  Waleed: skeleton + this file pushed  ──► everyone starts
Then in parallel:
  Lorenzo   → sample → bronze → silver → gold
  Diya      → EDA + validation rules + fixture + data tests
  Shreedive → features → split → train (reads data/sample/ directly, no need to wait for Cosmos)
  Waleed    → auth + RBAC + API with a dummy model → API tests
Integration:
  Shreedive's model.joblib → Waleed's /predict + Docker + CI
  Lorenzo writes forecasts + model_metrics to Cosmos
Final: all PRs green → demo
```

---

## 9. Git rules

1. **Never push directly to `main`.** Always use a branch + Pull Request.
2. Branch names: `feature/<name>-<task>`, e.g. `feature/lorenzo-silver`, `feature/diya-eda`.
3. Run `git pull origin main` before starting work every day.
4. Small commits with clear messages: `add silver validation`, `fix 422 test`.
5. Every PR needs **1 review** from a teammate and a **green CI check** before merge.
6. PR description must include: what changed, why, how you tested it (paste output), and what the AI wrote vs what you changed.
7. **Never commit:** `data/`, `.venv/`, `.env`, `__pycache__/`, big files (> 50 MB).
8. Do not edit other people's folders without asking.
9. Do not change a contract in section 5 alone. Ask Waleed, then update this file in a PR.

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
