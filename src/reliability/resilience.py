import asyncio
import random
import time
from typing import Awaitable, Callable, TypeVar
import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when a circuit breaker is open and rejecting calls fast."""


def is_transient_error(exc: Exception) -> bool:
    """Return True for temporary failures worth retrying (rate limits, timeouts, 5xx)."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError, httpx.TimeoutException)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {429, 500, 502, 503, 504}
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code in {429, 500, 502, 503, 504}
    return False


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 2,
    base_delay_seconds: float = 0.5,
    max_delay_seconds: float = 8.0,
    should_retry: Callable[[Exception], bool] = is_transient_error,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Run an async operation with exponential backoff + jitter on transient errors."""
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as exc:
            if attempt >= max_retries or not should_retry(exc):
                raise
            delay = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            jitter = random.uniform(0, delay * 0.25)
            await sleep_fn(delay + jitter)
            attempt += 1


class CircuitBreaker:
    """Prevents repeatedly hammering an unhealthy tool or external MCP service."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def allow_request(self, key: str) -> bool:
        opened_at = self._opened_at.get(key)
        if opened_at is None:
            return True
        if self.clock() - opened_at >= self.cooldown_seconds:
            # Cooldown expired: allow a half-open probe
            return True
        return False

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._opened_at.pop(key, None)

    def record_failure(self, key: str) -> bool:
        """Record a failure and return True if the circuit just opened."""
        count = self._failures.get(key, 0) + 1
        self._failures[key] = count
        if count >= self.failure_threshold:
            self._opened_at[key] = self.clock()
            return True
        return False
