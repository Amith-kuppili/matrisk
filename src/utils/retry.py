import time
import random
import functools
import asyncio
import logging

from src.utils.config import Config

LOGGER = logging.getLogger("matrisk_etl.retry")


def retry(
    max_attempts: int = None,
    backoff_factor: float = None,
    max_delay: float = None,
    exceptions: tuple = (Exception,),
):
    if max_attempts is None:
        max_attempts = Config.RETRY_MAX_ATTEMPTS
    if backoff_factor is None:
        backoff_factor = Config.RETRY_BACKOFF_FACTOR
    if max_delay is None:
        max_delay = Config.RETRY_MAX_DELAY

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == max_attempts:
                        LOGGER.error(
                            "All %d attempts failed for %s: %s",
                            max_attempts, func.__name__, exc,
                        )
                        raise
                    delay = min(
                        backoff_factor ** (attempt - 1) + random.uniform(0, 1),
                        max_delay,
                    )
                    LOGGER.warning(
                        "Attempt %d/%d failed for %s: %s. Retrying in %.2fs",
                        attempt, max_attempts, func.__name__, exc, delay,
                    )
                    time.sleep(delay)
            raise last_exc

        return wrapper

    return decorator


def retry_async(
    max_attempts: int = None,
    backoff_factor: float = None,
    max_delay: float = None,
    exceptions: tuple = (Exception,),
):
    if max_attempts is None:
        max_attempts = Config.RETRY_MAX_ATTEMPTS
    if backoff_factor is None:
        backoff_factor = Config.RETRY_BACKOFF_FACTOR
    if max_delay is None:
        max_delay = Config.RETRY_MAX_DELAY

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == max_attempts:
                        LOGGER.error(
                            "All %d attempts failed for %s: %s",
                            max_attempts, func.__name__, exc,
                        )
                        raise
                    delay = min(
                        backoff_factor ** (attempt - 1) + random.uniform(0, 1),
                        max_delay,
                    )
                    LOGGER.warning(
                        "Attempt %d/%d failed for %s: %s. Retrying in %.2fs",
                        attempt, max_attempts, func.__name__, exc, delay,
                    )
                    await asyncio.sleep(delay)
            raise last_exc

        return wrapper

    return decorator
