"""ASGI-level tests for the public trip-planning application."""

from __future__ import annotations

from _helpers.price_sheets import test_wallet  # noqa: I001

import asyncio
from datetime import date, timedelta
from types import SimpleNamespace

import httpx
import pytest

from shared.agent_events import AgentEventQueue, emit_agent_event
from shared.rate_limit import RateLimiter
from web.app import _InferenceMeter, _open_simulated_wallet, _plan_limiters, create_app
from web.models import PlanResult, WebTripRequest

from ._sample import sample_trip_plan


def _payload() -> dict[str, object]:
    start = date.today() + timedelta(days=10)
    return {
        "origin": "ATL",
        "destination": "Lisbon",
        "start_date": start.isoformat(),
        "end_date": (start + timedelta(days=4)).isoformat(),
        "travelers": 1,
        "budget_usd": 1800,
        "interests": ["food", "history"],
        "lodging_style": "midrange",
        "pace": "balanced",
        "transport_modes": ["transit", "walk"],
        "notes": None,
    }


async def _fake_plan(trip: WebTripRequest) -> PlanResult:
    return PlanResult(
        plan=sample_trip_plan(),
        duration_seconds=1.25,
    )


async def test_homepage_serves_structured_form() -> None:
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert 'id="trip-form"' in response.text
    assert 'name="interests"' in response.text
    assert 'name="transport_modes"' in response.text
    assert "/static/itinerary.js?v=" in response.text
    assert 'class="itinerary-content"' in response.text
    assert response.headers["cache-control"] == "no-store, max-age=0"
    assert response.headers["x-trip-planner-schema"] == "trip-plan.v1"


async def test_health_endpoint() -> None:
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "trip-planner-web",
        "response_schema": "trip-plan.v1",
    }


async def test_plan_endpoint_returns_aggregated_result() -> None:
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/plan", json=_payload())

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "trip-plan.v1"
    assert payload["plan"]["title"] == "Lisbon food and history escape"
    assert payload["plan"]["flights"]["status"] == "unavailable"
    assert payload["plan"]["hotels"]["recommended_option_index"] == 0
    assert payload["duration_seconds"] == 1.25
    assert payload["validation_retried"] is False
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-trip-planner-schema"] == "trip-plan.v1"


async def test_plan_endpoint_returns_json_safe_validation_error() -> None:
    payload = _payload()
    payload["interests"] = []
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/plan", json=payload)

    assert response.status_code == 422
    assert response.json()["error"] == "Please correct the highlighted trip details."
    assert response.json()["details"]


async def test_plan_endpoint_rejects_non_json_body() -> None:
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/plan", content="not json", headers={"content-type": "application/json"}
        )

    assert response.status_code == 400


async def test_live_plan_stream_returns_events_and_final_result() -> None:
    app = create_app(plan_runner=_fake_plan)

    async def live_plan(trip: WebTripRequest, events: AgentEventQueue) -> PlanResult:
        for status in ("submitted", "working", "completed"):
            emit_agent_event(
                events,
                kind="agent.status",
                agent="travel",
                status=status,
                message=f"Travel is {status}",
            )
        return await _fake_plan(trip)

    app.state.streaming_plan_runner = live_plan
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        accepted = await client.post(
            "/api/plan",
            json=_payload(),
            headers={"Prefer": "respond-async"},
        )
        stream = await client.get(accepted.json()["stream_url"])

    assert accepted.status_code == 202
    assert accepted.json()["plan_id"]
    assert stream.status_code == 200
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert '"status":"submitted"' in stream.text
    assert '"status":"working"' in stream.text
    assert '"status":"completed"' in stream.text
    assert '"kind":"plan.completed"' in stream.text
    assert '"schema_version":"trip-plan.v1"' in stream.text


async def test_live_plan_stream_requires_known_plan_id() -> None:
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        missing = await client.get("/api/plan/stream")
        unknown = await client.get("/api/plan/stream?plan_id=missing")

    assert missing.status_code == 400
    assert unknown.status_code == 404


# ---------- simulated trip wallet ----------


def _settings_env(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ENVIRONMENT", "test")
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


def test_simulated_wallet_budget_is_drawn_from_the_configured_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _settings_env(
        monkeypatch, ECONOMY_SIM_BUDGET_MIN_MC="4000", ECONOMY_SIM_BUDGET_MAX_MC="6000"
    )
    budgets = {_open_simulated_wallet(None).budget_mc for _ in range(50)}  # type: ignore[union-attr]
    assert all(4_000 <= budget <= 6_000 for budget in budgets)
    assert len(budgets) > 1


def test_simulated_wallet_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    _settings_env(monkeypatch, ECONOMY_SIM_ENABLED="false")
    assert _open_simulated_wallet(None) is None


async def test_concierge_model_usage_is_charged_per_response() -> None:
    wallet = test_wallet(10_000)
    events: AgentEventQueue = asyncio.Queue()
    meter = _InferenceMeter(wallet, events)
    agent = SimpleNamespace(name="concierge")
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=10_000, output_tokens=1_000))

    await meter.on_llm_end(None, agent, response)  # type: ignore[arg-type]
    await meter.on_llm_end(None, agent, SimpleNamespace(usage=None))  # type: ignore[arg-type]

    event = events.get_nowait()
    assert events.empty()  # a response without usage costs nothing and is not reported
    assert (event.kind, event.agent) == ("payment.metered", "concierge")
    assert event.data["charged_mc"] == 700
    assert event.data["trip_remaining_mc"] == 9_300
    assert wallet.spent_by_agent() == {"concierge": 700}


# ---------- plan rate limits ----------


async def test_plans_over_the_per_client_limit_get_429_with_retry_after() -> None:
    app = create_app(plan_runner=_fake_plan)
    app.state.plan_client_limiter = RateLimiter.from_limits(per_hour=2)
    app.state.plan_app_limiter = None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        statuses = [(await client.post("/api/plan", json=_payload())).status_code for _ in range(2)]
        limited = await client.post("/api/plan", json=_payload())

    assert statuses == [200, 200]
    assert limited.status_code == 429
    assert 3_500 < int(limited.headers["retry-after"]) <= 3_600
    assert "planned several trips recently" in limited.json()["error"]
    assert "about 60 minutes" in limited.json()["error"]


async def test_whole_app_daily_limit_applies_to_live_plans_too() -> None:
    app = create_app(plan_runner=_fake_plan)
    app.state.plan_client_limiter = None
    app.state.plan_app_limiter = RateLimiter.from_limits(per_day=1)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = await client.post("/api/plan", json=_payload())
        limited = await client.post(
            "/api/plan", json=_payload(), headers={"Prefer": "respond-async"}
        )

    assert first.status_code == 200
    assert limited.status_code == 429
    assert "reached its limit for today" in limited.json()["error"]


async def test_invalid_requests_do_not_use_up_the_limit() -> None:
    app = create_app(plan_runner=_fake_plan)
    app.state.plan_client_limiter = RateLimiter.from_limits(per_hour=1)
    app.state.plan_app_limiter = None
    bad = _payload()
    bad["interests"] = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for _ in range(3):
            assert (await client.post("/api/plan", json=bad)).status_code == 422
        assert (await client.post("/api/plan", json=_payload())).status_code == 200


def test_plan_limiters_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    _settings_env(monkeypatch, WEB_PLANS_PER_CLIENT_PER_HOUR="0", WEB_PLANS_PER_DAY="5")
    per_client, per_app = _plan_limiters()
    assert per_client is None
    assert per_app is not None


async def test_rates_endpoint_serves_the_price_list() -> None:
    app = create_app(plan_runner=_fake_plan)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        rates = (await client.get("/api/rates")).json()
    assert rates["usd_per_credit"] == 0.01
    assert rates["agents"]["transit"]["lookups_mc"]["get_route"] == 500
