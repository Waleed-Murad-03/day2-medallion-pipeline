# Testing and CI

The tests run with **no Docker, no Cosmos DB, no Azurite, no internet and no `data/` folder**,
because the GitHub Actions runner has none of these. They use the small CSVs in
`tests/fixtures/` and replace Cosmos and Blob Storage with fakes.

## Run the tests locally

```powershell
pip install -r requirements-dev.txt
pytest
```

`pytest.ini` puts the repo root on the import path, so run `pytest` from the repo root.
It prints the 5 slowest tests at the end; the whole suite takes a few seconds.

## What is tested

| File | Covers |
|---|---|
| `tests/conftest.py` | Shared setup: points `STORES_PATH` at the fixture (the API reads it on import), the source-file fixtures, a `TestClient`, a login helper per demo user, a fake `read_layer` |
| `tests/test_pipeline.py` | Bronze keeps the 5 families and the original text values with metadata; Bronze + Silver give the same ids when run twice; Silver has one row per valid train row; Gold totals match Silver; model Gold items have Cosmos-safe ids; `read_items` strips Cosmos fields; `run_pipeline` saves each layer before reading it back, reports each stage, saves the drift snapshot, and reports `failed` (then re-raises) when a step breaks |
| `tests/test_drift.py` | PSI and the OK / Warning / Drift thresholds; transactions counted once per store-day; weekly MAE on the test weeks skips rows without sales; first run → not enough data; same data again → OK; sales ×1.5 and more promotions → Drift; the reference is always the first run |
| `tests/test_metrics.py` | `GET /metrics` with Cosmos faked: requests counted per route template (not `/metrics` itself); Cosmos down → `favorita_cosmos_up 0` and still 200; empty Cosmos → no values instead of errors; layer counts and stage; scores of the latest model only; one run → status −1, two runs → latest drift |
| `tests/test_api.py` | The RBAC matrix (every role, no token, fake token on every read/predict endpoint); wrong login → 401; expired and edited tokens → 401; `/predict` returns a number ≥ 0 and rejects bad bodies and unknown stores with 422; `/upload` roles, `.txt` → 400, CSV saved under `raw/` (Blob mocked); `/upload` saves each file's SHA-256, starts the pipeline only when all 4 source files are in `raw/` and differ from the last successful run's (never for other files), answers 409 during a run; a file saved without a hash is hashed from its content; a run frees its lock, and records its files and reloads the model only on success |

## Fixtures

`tests/fixtures/` holds a small cut of `data/sample/` (stores 1 and 2, the 5 pipeline
families, all 168 days, so the train, validation and test periods all exist). To rebuild it
after the sample changes:

```powershell
python pipeline/make_sample.py
python tests/fixtures/make_fixtures.py
```

## CI

`.github/workflows/ci.yml` runs on every pull request to `main` and every push to `main`:
check out → Python 3.12 → `pip install -r requirements-dev.txt` → `pytest` → upload
`reports/junit.xml` as the `pytest-report` artifact (also when tests fail).

To make a red run **block the merge**, a repo admin enables branch protection on `main`
(Settings → Branches → require status checks to pass) and selects the **`tests`** check.
It only appears in that list after the workflow has run once.

`requirements.txt` pins exact versions: `ml/artifacts/model.joblib` is a pickle and must be
loaded with the scikit-learn version that saved it.
