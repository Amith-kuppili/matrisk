import requests
from typing import Optional

from src.utils.retry import retry
from src.utils.config import Config


class BaseAPIClient:
    BASE_URL = ""

    def __init__(self, api_key: Optional[str] = None, timeout: int = None):
        self.api_key = api_key or ""
        self.timeout = timeout or Config.REQUEST_TIMEOUT
        self.session = requests.Session()
        self.session.headers.update(self.default_headers())

    def default_headers(self) -> dict:
        headers = {"Accept": "application/json", "User-Agent": "MatRiskAI/1.0"}
        if self.api_key:
            headers["X-API-KEY"] = self.api_key
        return headers

    @retry()
    def _get(self, endpoint: str, params: dict = None) -> dict:
        url = f"{self.BASE_URL}{endpoint}"
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def close(self):
        self.session.close()
