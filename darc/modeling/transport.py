from __future__ import annotations

import json
import time
from threading import Lock
from typing import Any, Protocol
from urllib import error, request


class TransportError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class JsonTransport(Protocol):
    def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]: ...


class UrllibJsonTransport:
    """Small dependency-free JSON transport with bounded transient retries."""

    def __init__(self, *, max_attempts: int = 3, base_backoff_seconds: float = 0.5,
                 min_interval_seconds: float = 0.0):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.max_attempts = max_attempts
        self.base_backoff_seconds = max(0.0, base_backoff_seconds)
        if min_interval_seconds < 0:
            raise ValueError("request interval cannot be negative")
        self.min_interval_seconds = min_interval_seconds
        self._rate_lock = Lock()
        self._last_attempt = 0.0

    def _pace(self) -> None:
        if not self.min_interval_seconds:
            return
        with self._rate_lock:
            delay = self.min_interval_seconds - (time.monotonic() - self._last_attempt)
            if delay > 0:
                time.sleep(delay)
            self._last_attempt = time.monotonic()

    def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        encoded = json.dumps(payload).encode("utf-8")
        safe_headers = {"Content-Type": "application/json", "User-Agent": "darc-research/0.1", **headers}
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            self._pace()
            req = request.Request(url, data=encoded, headers=safe_headers, method="POST")
            try:
                with request.urlopen(req, timeout=timeout) as response:
                    body = response.read().decode("utf-8")
                    parsed = json.loads(body)
                    if not isinstance(parsed, dict):
                        raise TransportError("provider returned a non-object JSON payload")
                    return parsed
            except error.HTTPError as exc:
                status = int(exc.code)
                body = exc.read().decode("utf-8", errors="replace")[:1000]
                last_error = TransportError(
                    f"provider request failed with HTTP {status}: {body}", status=status
                )
                if status not in {408, 409, 429} and status < 500:
                    raise last_error
            except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = TransportError(f"provider request failed: {exc}")
            if attempt + 1 < self.max_attempts:
                time.sleep(self.base_backoff_seconds * (2**attempt))
        if last_error is None:
            raise TransportError("provider request failed")
        raise last_error
