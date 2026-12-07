"""Retry with exponential backoff, as a wrapper around any `call_model`.

    call_model = with_retries(llm.create_message, on_retry=...)

The loop never sees a temporary failure: either the wrapped call eventually returns a
response, or it raises the last error and the loop stops with "api_error".
"""

import random
import time
from collections.abc import Callable

import httpx

from .llm import APIError

CallModel = Callable[[dict], dict]
OnRetry = Callable[[int, Exception, float], None]  # (attempt that failed, error, wait in s)


def is_retryable(error: Exception) -> bool:
    """Rate limits, overload, 5xx and network errors are worth retrying; 400s never are."""
    if isinstance(error, APIError):
        return error.retryable
    return isinstance(error, httpx.TransportError)  # timeouts, connection refused, resets


def with_retries(
    call_model: CallModel,
    *,
    max_attempts: int = 5,
    max_total_s: float = 60.0,
    base_delay_s: float = 1.0,
    on_retry: OnRetry | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> CallModel:
    """Return a new call_model that retries temporary failures.

    Your design, as agreed:
      Which errors   only is_retryable(e). Anything else is raised at once, unchanged.
      How long       wait base_delay_s * 2**(n-1) before retry n (1s, 2s, 4s, ...), times a
                     random factor between 0.5 and 1 (jitter). If the error has a
                     retry_after, wait at least that long.
      When to stop   whichever comes first:
                       - max_attempts calls in total (so at most max_attempts - 1 waits)
                       - the next wait would end more than max_total_s after the first call
                     then raise the last error. Never sleep just to give up afterwards.
      Recording      call on_retry(attempt, error, wait) just before each wait, if given.

    Known limit: max_total_s bounds the waiting, not one slow request; that is bounded by
    the provider's own HTTP timeout.

    `sleep` and `clock` are injectable so tests run instantly. Always use these two
    parameters, never time.sleep / time.monotonic directly.

    Check yourself with `uv run pytest tests/test_retry.py`.
    """

    def call(request: dict) -> dict:
        deadline = clock() + max_total_s
        attempt = 0
        while True:
            attempt += 1
            try:
                return call_model(request)
            except Exception as e:
                if not is_retryable(e) or attempt >= max_attempts:
                    raise
                wait = base_delay_s * 2 ** (attempt - 1) * random.uniform(0.5, 1.0)
                wait = max(wait, getattr(e, "retry_after", None) or 0)
                if clock() + wait > deadline:
                    raise
                if on_retry is not None:
                    on_retry(attempt, e, wait)
                sleep(wait)

    return call
