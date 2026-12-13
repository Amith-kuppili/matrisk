import pytest
import time
from pathlib import Path
from src.utils.retry import retry
from src.utils.config import Config


class TestConfig:
    def test_directories_exist(self):
        assert Config.RAW_DIR.exists()
        assert Config.PROCESSED_DIR.exists()
        assert Config.FEATURES_DIR.exists()
        assert Config.LOGS_DIR.exists()

    def test_retry_defaults(self):
        assert Config.RETRY_MAX_ATTEMPTS == 5
        assert Config.RETRY_BACKOFF_FACTOR == 2.0


class TestRetry:
    def test_retry_success(self):
        call_count = 0

        @retry(max_attempts=3)
        def succeeds():
            nonlocal call_count
            call_count += 1
            return 42

        result = succeeds()
        assert result == 42
        assert call_count == 1

    def test_retry_eventually_fails(self):
        call_count = 0

        @retry(max_attempts=3, backoff_factor=0.1, max_delay=0.5)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise ValueError("test error")

        with pytest.raises(ValueError, match="test error"):
            always_fails()
        assert call_count == 3
