"""Thread-safe circuit breaker for isolating repeatedly failing adapters.

Problem:
  Stop sending work to an unhealthy adapter while allowing a timed recovery
  probe, so another tier can serve requests without long interruption.
Complexity:
  State checks and transitions are O(1) time and O(1) space per adapter.
Product metric:
  This directly supports Zero-Downtime Reliability by limiting repeated
  failures and admitting a small number of probes after a recovery timeout.

ASCII:
              failure threshold       recovery timeout
       +--------------------------> OPEN --------------------+
       |                                |                    |
       |                                | allow probe        |
       |                                v                    |
    CLOSED <----- probe succeeds --- HALF_OPEN --fails-------+
       ^                                |
       +--------- successful call ------+
"""

from __future__ import annotations

import math
from enum import Enum
from threading import Lock
from time import monotonic
from typing import Callable


class CircuitState(str, Enum):
    """Public circuit states used by runtime metrics and dashboards."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    """Raised by callers when the breaker currently denies an adapter call."""

    def __init__(self, adapter_id: str) -> None:
        self.adapter_id = adapter_id
        super().__init__(f"Circuit breaker for {adapter_id!r} is open")


class CircuitBreaker:
    """O(1) state machine with bounded half-open probes per adapter."""

    def __init__(
        self,
        adapter_id: str = "default",
        *,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(adapter_id, str) or not adapter_id:
            raise ValueError("adapter_id must be a non-empty string")
        if (
            not isinstance(failure_threshold, int)
            or isinstance(failure_threshold, bool)
            or failure_threshold <= 0
        ):
            raise ValueError("failure_threshold must be a positive integer")
        if (
            not isinstance(recovery_timeout_s, (int, float))
            or isinstance(recovery_timeout_s, bool)
            or not math.isfinite(recovery_timeout_s)
            or recovery_timeout_s <= 0
        ):
            raise ValueError("recovery_timeout_s must be a finite positive number")
        if (
            not isinstance(half_open_max_calls, int)
            or isinstance(half_open_max_calls, bool)
            or half_open_max_calls <= 0
        ):
            raise ValueError("half_open_max_calls must be a positive integer")

        self.adapter_id = adapter_id
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = float(recovery_timeout_s)
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock or monotonic
        self._lock = Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._half_open_calls = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        """Current state; timeout promotion occurs on the next admission check."""
        with self._lock:
            return self._state

    @property
    def failure_count(self) -> int:
        """Current consecutive failures; O(1)."""
        with self._lock:
            return self._failure_count

    def allow_request(self) -> bool:
        """Admit a normal call or a bounded recovery probe; O(1)."""
        with self._lock:
            now = self._clock()
            if self._state is CircuitState.OPEN:
                if self._opened_at is None:
                    raise RuntimeError("open circuit is missing its opening time")
                if now - self._opened_at < self.recovery_timeout_s:
                    return False
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0

            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_calls >= self.half_open_max_calls:
                    return False
                self._half_open_calls += 1
            return True

    def record_success(self) -> None:
        """Close the circuit and clear consecutive failures after success; O(1)."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._half_open_calls = 0
            self._opened_at = None

    def record_failure(self) -> None:
        """Advance the failure count or reopen after a failed recovery probe."""
        with self._lock:
            if self._state is CircuitState.OPEN:
                return

            self._failure_count += 1
            if (
                self._state is CircuitState.HALF_OPEN
                or self._failure_count >= self.failure_threshold
            ):
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_calls = 0

    def snapshot(self) -> dict[str, str | int | float | None]:
        """Return a consistent, serialization-friendly state snapshot; O(1)."""
        with self._lock:
            now = self._clock()
            retry_after_s: float | None = None
            if self._state is CircuitState.OPEN and self._opened_at is not None:
                retry_after_s = max(
                    0.0,
                    self.recovery_timeout_s - (now - self._opened_at),
                )
            return {
                "adapter_id": self.adapter_id,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "half_open_calls": self._half_open_calls,
                "retry_after_s": retry_after_s,
            }
