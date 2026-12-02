"""Delegation against a simulated trip wallet (no ledger, unpriced Agent Cards)."""

from __future__ import annotations

from _helpers.price_sheets import test_wallet  # noqa: I001

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.types import (
    AgentCard,
    AgentSkill,
    Artifact,
    Part,
    StreamResponse,
    Task,
    TaskState,
    TaskStatus,
)

from agents_concierge.delegation import DelegationError, _delegate
from economy.simulation import SimulatedTripWallet
from shared.a2a_client import AgentDiscovery
from shared.agent_events import AgentEvent, AgentEventQueue

SKILL = "search_flights"
ECONOMY = {
    "status": "metered",
    "charge": {"skill_id": SKILL, "base_mc": 400, "llm_mc": 475, "api_mc": 400},
    "usage": {"requests": 3, "input_tokens": 15_000, "output_tokens": 1_000, "tool_calls": {SKILL: 2}},
}


def _task_event(state: int, text: str, economy: dict[str, object] | None = ECONOMY) -> StreamResponse:
    artifact = Artifact(artifact_id="a1", parts=[Part(text=text)] if text else [])
    if economy is not None:
        artifact.metadata.update({"economy": economy})
    return StreamResponse(
        task=Task(id="t1", context_id="ctx", status=TaskStatus(state=state), artifacts=[artifact])
    )


async def _call(
    wallet: SimulatedTripWallet | None,
    event: StreamResponse,
    queue: AgentEventQueue | None = None,
    *,
    agent_name: str = "travel",
) -> str:
    card = AgentCard(
        name="travel",
        description="x",
        version="0.1.0",
        skills=[AgentSkill(id=SKILL, name=SKILL, description=SKILL, tags=[])],
    )
    discovery = MagicMock(spec=AgentDiscovery)
    discovery.discover = AsyncMock(return_value=card)

    async def _events() -> AsyncIterator[StreamResponse]:
        yield event

    client = MagicMock()
    client.send_message = MagicMock(return_value=_events())
    client.close = AsyncMock()
    factory = MagicMock()
    factory.create = MagicMock(return_value=client)
    return await _delegate(
        request="find flights ATL to LIS",
        agent_url="http://travel:8002",
        skill_id=SKILL,
        discovery=discovery,
        client_factory=factory,
        timeout_seconds=5.0,
        event_queue=queue,
        event_agent_name=agent_name,
        wallet=wallet,
    )


def _payments(queue: AgentEventQueue) -> list[AgentEvent]:
    events = []
    while not queue.empty():
        event = queue.get_nowait()
        if event.kind.startswith("payment."):
            events.append(event)
    return events


async def test_completed_call_is_quoted_held_and_charged_from_metered_usage() -> None:
    wallet = test_wallet(10_000)
    queue: AgentEventQueue = asyncio.Queue()

    text = await _call(wallet, _task_event(TaskState.TASK_STATE_COMPLETED, "Flights: $612"), queue)

    assert text == "Flights: $612"  # no receipt line is added to what the LLM reads
    quoted, reserved, captured = _payments(queue)
    assert (quoted.kind, quoted.data["ceiling_mc"]) == ("payment.quoted", 1_500)
    assert (reserved.kind, reserved.data["amount_mc"]) == ("payment.reserved", 1_500)
    assert reserved.data["trip_remaining_mc"] == 8_500
    assert captured.kind == "payment.captured"
    assert captured.data["reservation_id"] == reserved.data["reservation_id"]
    assert {k: captured.data[k] for k in ("charged_mc", "held_mc", "base_mc", "llm_mc", "api_mc")} == {
        "charged_mc": 1_275,
        "held_mc": 1_500,
        "base_mc": 400,
        "llm_mc": 475,
        "api_mc": 400,
    }
    assert captured.data["estimated"] is False
    assert captured.data["trip_remaining_mc"] == 8_725
    assert all(event.data["simulated"] is True for event in (quoted, reserved, captured))
    assert (wallet.spent_mc, wallet.held_mc) == (1_275, 0)


async def test_specialist_without_metering_is_charged_the_estimate() -> None:
    wallet = test_wallet(10_000)
    queue: AgentEventQueue = asyncio.Queue()
    await _call(wallet, _task_event(TaskState.TASK_STATE_COMPLETED, "ok", economy=None), queue)
    captured = _payments(queue)[-1]
    assert (captured.data["charged_mc"], captured.data["estimated"]) == (1_500, True)


async def test_failed_work_returns_the_hold() -> None:
    wallet = test_wallet(10_000)
    queue: AgentEventQueue = asyncio.Queue()
    with pytest.raises(DelegationError):
        await _call(wallet, _task_event(TaskState.TASK_STATE_FAILED, ""), queue)
    assert [event.kind for event in _payments(queue)] == [
        "payment.quoted",
        "payment.reserved",
        "payment.released",
    ]
    assert (wallet.spent_mc, wallet.held_mc, wallet.remaining_mc) == (0, 0, 10_000)


async def test_empty_response_is_not_charged() -> None:
    wallet = test_wallet(10_000)
    queue: AgentEventQueue = asyncio.Queue()
    with pytest.raises(DelegationError, match="no text"):
        await _call(wallet, _task_event(TaskState.TASK_STATE_COMPLETED, ""), queue)
    assert _payments(queue)[-1].kind == "payment.released"
    assert wallet.spent_mc == 0


async def test_exhausted_budget_means_the_specialist_is_not_called() -> None:
    wallet = test_wallet(200)
    queue: AgentEventQueue = asyncio.Queue()
    text = await _call(wallet, _task_event(TaskState.TASK_STATE_COMPLETED, "unused"), queue)
    assert text.startswith("NOT CALLED: the travel specialist was not called")
    quoted, rejected = _payments(queue)
    assert quoted.kind == "payment.quoted"
    assert (rejected.kind, rejected.status) == ("payment.rejected", "skipped")
    assert rejected.data == {"reason": "trip_budget_exhausted", "quote_mc": 1_500}


async def test_agent_the_wallet_does_not_price_runs_free() -> None:
    wallet = test_wallet(10_000)
    queue: AgentEventQueue = asyncio.Queue()
    text = await _call(
        wallet, _task_event(TaskState.TASK_STATE_COMPLETED, "ok"), queue, agent_name="stranger"
    )
    assert text == "ok"
    assert _payments(queue) == []
    assert wallet.spent_mc == 0


async def test_no_wallet_emits_no_payment_events() -> None:
    queue: AgentEventQueue = asyncio.Queue()
    await _call(None, _task_event(TaskState.TASK_STATE_COMPLETED, "ok"), queue)
    assert _payments(queue) == []
