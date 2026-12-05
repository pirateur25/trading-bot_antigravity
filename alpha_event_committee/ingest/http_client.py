"""Stdlib rate-limited HTTP client with Token Bucket (SEC < 5 req/s, HL/Snapshot quotas)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

DEFAULT_UA_BROWSER = "AlphaEventCommittee/0.1 (Python-stdlib)"
DEFAULT_UA_SEC = "QuantResearchAudit academic.research.audit@proton.me"


class TokenBucketRateLimiter:
    """Thread-safe token bucket enforcing strict per-domain request ceilings."""

    def __init__(self, rate_per_sec: float, capacity: float = 1.0) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate = rate_per_sec
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self.last_refill
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                self.last_refill = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait_s = (1.0 - self.tokens) / self.rate
            time.sleep(min(wait_s, 1.0))


TransportFn = Callable[[str, str, Dict[str, str], Optional[bytes], int], bytes]


def _default_urllib_transport(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: int,
) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class RateLimitedHTTPClient:
    """Pure-stdlib HTTP client with injectable transport for 100% deterministic unit tests."""

    def __init__(
        self,
        *,
        rate_per_sec: float = 4.0,
        user_agent: str = DEFAULT_UA_BROWSER,
        timeout: int = 20,
        retries: int = 3,
        transport: Optional[TransportFn] = None,
    ) -> None:
        self.limiter = TokenBucketRateLimiter(rate_per_sec=rate_per_sec, capacity=max(1.0, rate_per_sec))
        self.user_agent = user_agent
        self.timeout = timeout
        self.retries = retries
        self._transport = transport or _default_urllib_transport

    def get_text(self, url: str, headers: Optional[Dict[str, str]] = None) -> str:
        raw = self._request("GET", url, headers=headers, body=None)
        return raw.decode("utf-8", errors="replace")

    def get_json(self, url: str, headers: Optional[Dict[str, str]] = None) -> Any:
        return json.loads(self.get_text(url, headers=headers))

    def post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        raw = self._request("POST", url, headers=hdrs, body=json.dumps(payload).encode("utf-8"))
        return json.loads(raw.decode("utf-8", errors="replace"))

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]],
        body: Optional[bytes],
    ) -> bytes:
        hdrs = {"User-Agent": self.user_agent, "Accept": "application/json,application/atom+xml,text/html,*/*"}
        if headers:
            hdrs.update(headers)
        last_err: Optional[Exception] = None
        for attempt in range(self.retries):
            self.limiter.acquire()
            try:
                return self._transport(method, url, hdrs, body, self.timeout)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.retries:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"HTTP {method} {url} failed after {self.retries} attempts: {last_err}")

