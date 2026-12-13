import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    PROCESSED_DIR = DATA_DIR / "processed"
    FEATURES_DIR = DATA_DIR / "features"
    LOGS_DIR = DATA_DIR / "logs"
    EXTERNAL_DIR = DATA_DIR / "external"
    CLEANED_DIR = DATA_DIR / "cleaned"

    for _d in [RAW_DIR, PROCESSED_DIR, FEATURES_DIR, LOGS_DIR, EXTERNAL_DIR, CLEANED_DIR]:
        _d.mkdir(exist_ok=True)

    DB_URL = os.getenv("DB_URL", "postgresql://user:pass@localhost:5432/matrisk")

    MP_API_KEY = os.getenv("MP_API_KEY", "")
    AFLOW_API_KEY = os.getenv("AFLOW_API_KEY", "")
    JARVIS_API_KEY = os.getenv("JARVIS_API_KEY", "")
    OQMD_API_KEY = os.getenv("OQMD_API_KEY", "")

    YF_USER_AGENT = os.getenv("YF_USER_AGENT", "MatRiskAI/1.0")
    FHWA_API_KEY = os.getenv("FHWA_API_KEY", "")

    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    DVC_REMOTE = os.getenv("DVC_REMOTE", "")

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    RETRY_MAX_ATTEMPTS = 5
    RETRY_BACKOFF_FACTOR = 2.0
    RETRY_MAX_DELAY = 120.0
    REQUEST_TIMEOUT = 30

    SAMPLE_DS1 = DATA_DIR / "DS1_material_properties_5500.csv"
