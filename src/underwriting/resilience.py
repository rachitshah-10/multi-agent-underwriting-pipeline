import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from underwriting.models.base import ModelUnavailable

T = TypeVar("T")
RETRIABLE_ERRORS = (TimeoutError, ModelUnavailable)


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for bounded retries with exponential backoff."""

    max_retries: int = 2
    base_backoff_s: float = 0.5
    sleeper: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        """Validate non-negative retry count and backoff duration."""
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.base_backoff_s < 0:
            raise ValueError("base_backoff_s must be non-negative")


class StageExecutionError(Exception):
    """Raised when a pipeline stage exhausts all allowed retry attempts."""

    def __init__(self, step: str, agent: str, retries: int, cause: Exception) -> None:
        """Store failed stage metadata alongside the underlying exception."""
        super().__init__(f"{agent} failed after {retries} retries: {cause}")
        self.step = step
        self.agent = agent
        self.retries = retries
        self.cause = cause


def execute_with_retry(
    step: str,
    agent: str,
    fn: Callable[[], T],
    policy: RetryPolicy,
) -> tuple[T, int]:
    """Run fn with exponential backoff on transient errors, returning (result, retries)."""
    attempt = 0
    while True:
        try:
            return fn(), attempt
        except RETRIABLE_ERRORS as exc:
            if attempt >= policy.max_retries:
                raise StageExecutionError(
                    step=step, agent=agent, retries=attempt, cause=exc
                ) from exc
            backoff_s = policy.base_backoff_s * (2**attempt)
            policy.sleeper(backoff_s)
            attempt += 1
