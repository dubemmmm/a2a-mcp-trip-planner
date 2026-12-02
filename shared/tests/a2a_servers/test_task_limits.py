"""An agent server turns tasks away at its rate limit and caps tokens per task."""

from __future__ import annotations

from typing import Any

import pytest
from a2a.client import create_client
from a2a.types import AgentSkill, Message, Part, Role, SendMessageRequest, TaskState
from agents import Agent
from agents.usage import Usage

from _helpers.fake_model import FakeModel
from a2a_servers.scaffolding import TaskLimits, build_a2a_app, build_agent_card
from shared.rate_limit import RateLimiter, Window

from .test_live_a2a import _serve

PORT = 54333
USAGE = Usage(requests=1, input_tokens=20_000, output_tokens=2_000, total_tokens=22_000)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ENVIRONMENT", "test")


def _app(fake: FakeModel, limits: TaskLimits) -> Any:
    agent = Agent[None](name="echo", instructions="echo back", model=fake)
    card = build_agent_card(
        name="echo-test",
        description="test agent",
        url=f"http://localhost:{PORT}",
        skills=[AgentSkill(id="echo", name="echo", description="echo", tags=["t"])],
    )
    return build_a2a_app(agent, card, limits=limits)


async def _send(url: str) -> tuple[int, str]:
    """Send one task; return (final state, any status or artifact text)."""
    client = await create_client(url)
    state, texts = 0, []
    try:
        message = Message(message_id="m", role=Role.ROLE_USER, parts=[Part(text="hello")])
        async for event in client.send_message(SendMessageRequest(message=message)):
            which = event.WhichOneof("payload")
            if which == "task":
                state = event.task.status.state
                texts += [p.text for p in event.task.status.message.parts]
                texts += [p.text for a in event.task.artifacts for p in a.parts]
            elif which == "status_update":
                state = event.status_update.status.state
                texts += [p.text for p in event.status_update.status.message.parts]
            elif which == "artifact_update":
                texts += [p.text for p in event.artifact_update.artifact.parts]
    finally:
        await client.close()
    return state, " ".join(texts)


async def test_task_over_the_rate_limit_is_rejected_without_running(env: None) -> None:
    fake = FakeModel(responses=["first", "never used"], usage=USAGE)
    limits = TaskLimits(rate_limiter=RateLimiter([Window(1, 60.0)]))
    async with _serve(_app(fake, limits), PORT) as url:
        first = await _send(url)
        second = await _send(url)

    assert first == (TaskState.TASK_STATE_COMPLETED, "first")
    assert second[0] == TaskState.TASK_STATE_REJECTED
    assert "rate limited" in second[1] and "retry after" in second[1]
    assert len(fake.calls) == 1  # the rejected task never reached the model


async def test_task_over_its_token_budget_fails(env: None) -> None:
    fake = FakeModel(responses=["too expensive"], usage=USAGE)  # 22k tokens
    async with _serve(_app(fake, TaskLimits(max_tokens_per_task=10_000)), PORT) as url:
        state, text = await _send(url)

    assert state == TaskState.TASK_STATE_FAILED
    assert "over its budget of 10000" in text


async def test_no_limits_by_default(env: None) -> None:
    fake = FakeModel(responses=["a", "b", "c"], usage=USAGE)
    async with _serve(_app(fake, TaskLimits()), PORT) as url:
        states = [(await _send(url))[0] for _ in range(3)]
    assert states == [TaskState.TASK_STATE_COMPLETED] * 3


def test_limits_come_from_settings(env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    limits = TaskLimits.from_settings()
    assert limits.rate_limiter is not None
    assert limits.max_tokens_per_task == 60_000

    from shared.config import reset_settings_cache

    for name in ("AGENT_TASKS_PER_MINUTE", "AGENT_TASKS_PER_DAY", "AGENT_MAX_TOKENS_PER_TASK"):
        monkeypatch.setenv(name, "0")
    reset_settings_cache()
    assert TaskLimits.from_settings() == TaskLimits(rate_limiter=None, max_tokens_per_task=None)
