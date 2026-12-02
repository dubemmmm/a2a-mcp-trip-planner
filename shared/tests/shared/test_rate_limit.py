"""Tests for the in-memory sliding-window rate limiter."""

from __future__ import annotations

import pytest

from shared.rate_limit import RateLimiter, Window


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def test_admits_up_to_the_limit_then_refuses_with_a_retry_time() -> None:
    clock = Clock()
    limiter = RateLimiter([Window(2, 60.0, "minute")], clock=clock)
    assert limiter.check().allowed
    clock.now += 10
    assert limiter.check().allowed
    clock.now += 10
    refused = limiter.check()
    assert not refused.allowed
    assert refused.retry_after_seconds == pytest.approx(40.0)  # first hit leaves at t+60
    assert refused.retry_after_header == "40"
    assert refused.window is not None and refused.window.name == "minute"


def test_window_slides_so_old_requests_stop_counting() -> None:
    clock = Clock()
    limiter = RateLimiter([Window(1, 60.0)], clock=clock)
    assert limiter.check().allowed
    clock.now += 59.9
    assert not limiter.check().allowed
    clock.now += 0.2
    assert limiter.check().allowed


def test_refused_requests_are_not_counted() -> None:
    clock = Clock()
    limiter = RateLimiter([Window(1, 60.0)], clock=clock)
    limiter.check()
    for _ in range(50):
        clock.now += 1
        limiter.check()  # refused; must not push the retry time out
    clock.now = 1_000.0 + 60.1
    assert limiter.check().allowed


def test_each_caller_has_its_own_count() -> None:
    limiter = RateLimiter([Window(1, 60.0)], clock=Clock())
    assert limiter.check("a").allowed
    assert limiter.check("b").allowed
    assert not limiter.check("a").allowed


def test_every_window_must_have_room_and_the_longest_wait_is_reported() -> None:
    clock = Clock()
    limiter = RateLimiter([Window(2, 60.0, "minute"), Window(3, 86_400.0, "day")], clock=clock)
    for _ in range(2):
        assert limiter.check().allowed
    assert limiter.check().window.name == "minute"  # type: ignore[union-attr]
    clock.now += 61
    assert limiter.check().allowed  # third of the day
    clock.now += 61
    refused = limiter.check()
    assert refused.window is not None and refused.window.name == "day"
    assert refused.retry_after_seconds > 80_000


def test_a_request_refused_by_one_window_is_not_recorded_in_another() -> None:
    clock = Clock()
    limiter = RateLimiter([Window(1, 60.0, "minute"), Window(2, 86_400.0, "day")], clock=clock)
    assert limiter.check().allowed
    assert not limiter.check().allowed  # minute refuses; day must not count it
    clock.now += 61
    assert limiter.check().allowed  # so the day still has room for a second


def test_from_limits_treats_zero_as_no_limit() -> None:
    assert RateLimiter.from_limits() is None
    limiter = RateLimiter.from_limits(per_minute=1, per_day=0)
    assert limiter is not None
    assert limiter.check().allowed and not limiter.check().allowed


def test_forget_idle_drops_callers_with_no_recent_requests() -> None:
    clock = Clock()
    limiter = RateLimiter([Window(1, 60.0)], clock=clock)
    limiter.check("gone")
    clock.now += 61
    limiter.check("active")
    limiter.forget_idle()
    assert set(key for key, _ in limiter._hits) == {"active"}


@pytest.mark.parametrize("window", [(0, 60.0), (1, 0.0)])
def test_invalid_windows_are_rejected(window: tuple[int, float]) -> None:
    with pytest.raises(ValueError):
        Window(*window)
