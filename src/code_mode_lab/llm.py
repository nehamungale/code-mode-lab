"""One Messages API call over raw HTTP. No retries here: that's a separate piece you write.

All provider-specific details live in this file, so another provider (e.g. Ollama)
can be added later as a sibling module.
"""

import os

import httpx

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
DEBUG_MODEL = "claude-haiku-5-5"


class APIError(Exception):
    def __init__(self, status: int, error_type: str, message: str, headers: httpx.Headers):
        super().__init__(f"{status} {error_type}: {message}")
        self.status = status
        self.error_type = error_type
        self.retry_after = float(headers["retry-after"]) if "retry-after" in headers else None
        self._should_retry = headers.get("x-should-retry")

    @property
    def retryable(self) -> bool:
        """429 rate limit, 529 overloaded, other 5xx, timeouts. Never 400/401/404."""
        if self._should_retry is not None:
            return self._should_retry == "true"
        return self.status in (408, 409, 429) or self.status >= 500


def base_request(model: str, system: str, tools: list[dict], effort: str = "medium") -> dict:
    """Everything except `messages`. Effort is pinned so it can't silently differ between
    modes. The top-level cache_control caches the conversation so far on each call."""
    return {
        "model": model,
        "max_tokens": 16000,
        "system": system,
        "tools": tools,
        "output_config": {"effort": effort},
        "cache_control": {"type": "ephemeral"},
    }


def create_message(request: dict, *, timeout: float = 600.0) -> dict:
    """POST one request; return the response body as a dict, or raise APIError.

    Network failures raise httpx.TransportError (also worth retrying).
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    r = httpx.post(
        API_URL,
        json=request,
        headers={"x-api-key": key, "anthropic-version": API_VERSION},
        timeout=timeout,
    )
    if r.status_code != 200:
        try:
            err = r.json()["error"]
        except (ValueError, KeyError, TypeError):
            err = {"type": "unparseable", "message": r.text[:500]}
        raise APIError(r.status_code, err.get("type", "?"), err.get("message", ""), r.headers)
    return r.json()
