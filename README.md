# MatRisk AI — Predictive Material Intelligence

**Automated ETL pipeline for financial risk modelling, commodity valuation & infrastructure asset analytics.**

## Architecture

```
                         ┌─────────────────┐
                         │   main.py        │
                         │  Orchestrator    │
                         └────────┬────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
  ┌──────────────┐       ┌──────────────┐        ┌──────────────┐
  │ api_clients  │       │ data_        │        │  features    │
  │ (Extract)    │──────▶│ validation   │◀───────│ (Transform)  │
  └──────────────┘       └──────────────┘        └──────────────┘
         │                                              │
         ▼                                              ▼
  ┌──────────────┐                               ┌──────────────┐
  │  db_loader   │                               │ mlflow_      │
  │  (Load)      │                               │ tracking     │
  └──────────────┘                               └──────────────┘
```

## Quick Start

```bash
# 1. Clone & install
pip install -r requirements.txt

# 2. Configure
cp src/.env.example .env
# Edit .env with your API keys

# 3. Run the full pipeline
python src/main.py
```

## Streamlit Dashboard

Run the dashboard locally from the project root:

```bash
pip install -r requirements.txt
streamlit run main.py
```

The dashboard has five pages: Project UI, Overview, Data explorer, Model
evaluation and Material prediction. It reads the existing CSV datasets, saved
metrics and model files from `data/` and `models/`; it does not start the
FastAPI service or retrain models.

The **Project UI** page shows the site in `src/ui` (home page and the five
workflow steps) inside the Streamlit app. The same `index.html`, `styles.css`
and `app.js` files are used. The Streamlit page answers the UI's `/data/*`
requests from the local CSV and JSON files, so no API server is needed.

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io and click **Create app**.
3. Select the repository, branch and `main.py` as the main file.
4. In **Advanced settings**, set the requirements file to
   `requirements-streamlit.txt` (a lean list without torch, dvc or database
   drivers).
5. Click **Deploy**.

Notes:

- `*.pkl` files are ignored by git. The Overview, Data explorer and Model
  evaluation pages work without them. To enable the Material prediction page,
  add `models/xgboost.pkl`, `models/lightgbm.pkl` and `models/meta_ridge.pkl`
  with `git add -f models/*.pkl` before you push (about 2.5 MB in total).
- The app needs no env vars or external services.

## Output Datasets

| Dataset | Description | Rows |
|---------|------------|------|
| `DS1_material_properties.csv` | Merged materials data from MP, AFLOW, OQMD, JARVIS | ~5500 |
| `DS2_commodity_prices_10yr.csv` | Daily OHLC with 20+ derived technical features | ~20K |
| `DS3_infrastructure_bridges.csv` | Bridge inventory with engineering estimates | ~5000 |
| `DS4_crossdomain_features_daily.csv` | MQI, supply risk, green premium, carbon intensity | ~20K |
| `DS5_element_prices_monthly.csv` | Monthly element prices aggregated from commodities | ~1K |
| `DS6_historical_failures_2000.csv` | Historical failure events from catastrophe & bridge data | ~2000 |

## Pipeline Stages

1. **Extract** — API clients for MP, AFLOW, OQMD, JARVIS, Yahoo Finance
2. **Parse** — FHWA NBI bridge inventory (TXT), Munich Re catastrophe reports (PDF)
3. **Feature Engineering** — 20+ derived features per dataset (technical indicators, RSI, MACD, Bollinger Bands)
4. **Validation** — Cross-validation against sample datasets, statistical profiling
5. **Load** — PostgreSQL via SQLAlchemy, falls back to SQL scripts
6. **Track** — MLflow logging + DVC-ready version metadata

## Error Handling

- 5 retry attempts with exponential backoff per API call
- 30-second request timeout
- If a source fails, the pipeline logs the error and continues
- Automatic synthetic data generation when external sources are unavailable

## Data Versioning

DVC configuration is scaffolded. Initialize with:

```bash
dvc init
dvc add data/
git add data.dvc .gitignore
```

## Environment Variables

See `.env.example` for all configuration options.
