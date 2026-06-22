"""
Retry decorator with exponential backoff for Plex providers.
"""
from __future__ import annotations

import functools
import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")
log = logging.getLogger("plex.retry")


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exceptions: tuple = (Exception,),
):
    """
    Retry a function with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        exceptions: Tuple of exception types to catch
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt >= max_retries:
                        log.error("%s failed after %d attempts: %s", func.__name__, max_retries + 1, e)
                        raise
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    log.warning("%s attempt %d/%d failed (%s), retrying in %.1fs...",
                                func.__name__, attempt + 1, max_retries + 1, e, delay)
                    time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


# Example usage for providers
if __name__ == "__main__":
    @retry_with_backoff(max_retries=2, base_delay=0.5)
    def flaky_function():
        import random
        if random.random() < 0.7:
            raise RuntimeError("Random failure")
        return "success"

    print(flaky_function())
