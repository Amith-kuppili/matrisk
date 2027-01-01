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
# 1. Clone & install the full ETL and modeling dependencies
pip install -r requirements-full.txt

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

For Streamlit Community Cloud, select `main.py` as the app entry point.
Community Cloud automatically installs the root `requirements.txt`, which
includes the lean dashboard dependencies. The full ETL and modeling
dependencies are kept in `requirements-full.txt`.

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
