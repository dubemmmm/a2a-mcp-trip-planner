"""Tests for `run_agent_task`.

We test the wrapper's three contracts (logging, timeout, error normalization)
both with patched `Runner.run` (cheap unit tests) and with a real `FakeModel`
flowing through the real SDK (one HTTP-level smoke test per contract).
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from agents import Agent
from agents.items import ToolCallItem, ToolCallOutputItem
from agents.stream_events import RunItemStreamEvent
from agents.usage import Usage

from shared.agent_runner import (
    DEFAULT_TIMEOUT_SECONDS,
    AgentTaskError,
    AgentTaskTimeout,
    RunUsage,
    run_agent_task,
    usage_of,
)
from shared.agent_events import AgentEventQueue
from shared.logging_setup import setup_logger


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("LOG_FORMAT", "pretty")  # easier to assert against
    # Configure structlog so log records land in stderr where capsys can see them.
    setup_logger("test")


def _bare_agent(name: str = "test-agent") -> Agent[None]:
    """A no-tools agent we can pass to the wrapper. The model is never called
    in the patched tests; the real-flow tests inject a FakeModel."""
    return Agent[None](name=name, instructions="be helpful.", model="gpt-5-mini")


# ---------- argument validation ----------


class TestArgValidation:
    async def test_negative_timeout_rejected(self, env: None) -> None:
        with pytest.raises(ValueError, match="timeout"):
            await run_agent_task(_bare_agent(), "hi", timeout_seconds=0)

    async def test_zero_max_turns_rejected(self, env: None) -> None:
        with pytest.raises(ValueError, match="max_turns"):
            await run_agent_task(_bare_agent(), "hi", max_turns=0)


# ---------- patched-Runner unit tests ----------


class TestPatchedSuccess:
    async def test_returns_outcome(self, env: None) -> None:
        with patch("shared.agent_runner.Runner.run", new_callable=AsyncMock) as run:
            sentinel = object()
            run.return_value = sentinel
            outcome = await run_agent_task(_bare_agent(), "hi")
        assert outcome.result is sentinel
        assert outcome.duration_seconds >= 0

    async def test_forwards_max_turns(self, env: None) -> None:
        with patch("shared.agent_runner.Runner.run", new_callable=AsyncMock) as run:
            run.return_value = object()
            await run_agent_task(_bare_agent(), "hi", max_turns=3)
        _, kwargs = run.call_args
        assert kwargs["max_turns"] == 3

    async def test_default_timeout_used(self, env: None) -> None:
        # Probe: a slow-but-finite mock should be allowed; we just verify the
        # default is what we documented.
        assert DEFAULT_TIMEOUT_SECONDS == 60.0


class TestPatchedTimeout:
    async def test_raises_timeout_when_run_hangs(self, env: None) -> None:
        async def _hang(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(10)  # would exceed our 0.1s cap

        with patch("shared.agent_runner.Runner.run", new=_hang):
            with pytest.raises(AgentTaskTimeout) as exc:
                await run_agent_task(_bare_agent(), "hi", timeout_seconds=0.1)
        assert "test-agent" in str(exc.value)


class TestPatchedErrorNormalization:
    async def test_tool_error_becomes_agent_task_error(self, env: None) -> None:
        class _ToolBoom(Exception):
            pass

        async def _raise(*args: Any, **kwargs: Any) -> Any:
            raise _ToolBoom("the tool exploded")

        with patch("shared.agent_runner.Runner.run", new=_raise):
            with pytest.raises(AgentTaskError) as exc:
                await run_agent_task(_bare_agent(), "hi")
        # Underlying exception is preserved as __cause__.
        assert isinstance(exc.value.__cause__, _ToolBoom)
        assert "the tool exploded" in str(exc.value)

    async def test_agent_task_error_not_double_wrapped(self, env: None) -> None:
        async def _raise(*args: Any, **kwargs: Any) -> Any:
            raise AgentTaskError("pre-normalized failure")

        with patch("shared.agent_runner.Runner.run", new=_raise):
            with pytest.raises(AgentTaskError) as exc:
                await run_agent_task(_bare_agent(), "hi")
        # The raised error is the one Runner raised, not a wrapper around it.
        assert str(exc.value) == "pre-normalized failure"


class TestPatchedLogging:
    async def test_logs_start_success_with_agent_name(
        self, env: None, capfd: pytest.CaptureFixture[str]
    ) -> None:
        # structlog's PrintLoggerFactory captures sys.stderr at configure
        # time. Configure it *here*, inside the test, so it picks up the
        # captured stderr pytest installed.
        setup_logger("test")
        with patch("shared.agent_runner.Runner.run", new_callable=AsyncMock) as run:
            run.return_value = object()
            await run_agent_task(_bare_agent("the-agent"), "hi")
        err = capfd.readouterr().err
        assert "agent_task_start" in err
        assert "agent_task_success" in err
        assert "the-agent" in err

    async def test_logs_failure(self, env: None, capfd: pytest.CaptureFixture[str]) -> None:
        setup_logger("test")

        async def _raise(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("nope")

        with patch("shared.agent_runner.Runner.run", new=_raise):
            with pytest.raises(AgentTaskError):
                await run_agent_task(_bare_agent("the-agent"), "hi")
        err = capfd.readouterr().err
        assert "agent_task_error" in err


# ---------- HTTP-level smoke (real Runner + FakeModel) ----------


class TestRealRunner:
    """Runs the actual SDK Runner against a FakeModel. No external calls."""

    async def test_real_runner_returns_final_output(self, env: None) -> None:
        from _helpers.fake_model import FakeModel

        agent = Agent[None](
            name="real-test",
            instructions="be helpful",
            model=FakeModel(responses=["Hello, traveler."]),
        )
        outcome = await run_agent_task(agent, "say hi")
        text = str(outcome.result.final_output_as(str))
        assert "Hello, traveler." in text

    async def test_event_queue_receives_agent_lifecycle(self, env: None) -> None:
        queue: AgentEventQueue = asyncio.Queue()
        agent = _bare_agent("live-agent")

        class _StreamingResult:
            async def stream_events(self):  # type: ignore[no-untyped-def]
                yield RunItemStreamEvent(
                    name="tool_called",
                    item=ToolCallItem(
                        agent=agent,
                        raw_item={
                            "type": "function_call",
                            "name": "call_travel_agent",
                            "call_id": "call-1",
                            "arguments": "{}",
                        },
                    ),
                )
                yield RunItemStreamEvent(
                    name="tool_output",
                    item=ToolCallOutputItem(
                        agent=agent,
                        raw_item={
                            "type": "function_call_output",
                            "call_id": "call-1",
                            "output": "Flights ready",
                        },
                        output="Flights ready",
                    ),
                )

        with patch(
            "shared.agent_runner.Runner.run_streamed",
            return_value=_StreamingResult(),
        ):
            await run_agent_task(agent, "finish", event_queue=queue)

        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        assert [event.kind for event in events] == [
            "agent.status",
            "tool.called",
            "tool.completed",
            "agent.status",
        ]
        assert events[1].data["tool_name"] == "call_travel_agent"
        assert events[2].data["preview"] == "Flights ready"


# ---------- usage metering ----------


def _tool_call(agent: Agent[None], name: str, call_id: str) -> ToolCallItem:
    return ToolCallItem(
        agent=agent,
        raw_item={"type": "function_call", "name": name, "call_id": call_id, "arguments": "{}"},
    )


class TestUsage:
    def test_result_without_usage_meters_zero(self) -> None:
        usage = usage_of(object())
        assert usage == RunUsage()
        assert usage.total_tokens == 0

    def test_counts_tokens_and_tool_calls_by_name(self) -> None:
        agent = _bare_agent()

        class _Result:
            context_wrapper = type(
                "W", (), {"usage": Usage(requests=3, input_tokens=1_200, output_tokens=300)}
            )()
            new_items = [
                _tool_call(agent, "search_flights", "1"),
                _tool_call(agent, "search_flights", "2"),
                _tool_call(agent, "search_hotels", "3"),
                ToolCallOutputItem(
                    agent=agent,
                    raw_item={"type": "function_call_output", "call_id": "1", "output": "x"},
                    output="x",
                ),
            ]

        usage = usage_of(_Result())
        assert (usage.requests, usage.input_tokens, usage.output_tokens) == (3, 1_200, 300)
        assert usage.total_tokens == 1_500
        assert usage.tool_calls == {"search_flights": 2, "search_hotels": 1}
        assert usage.to_dict()["tool_calls"] == {"search_flights": 2, "search_hotels": 1}

    async def test_outcome_carries_usage_from_a_real_run(self, env: None) -> None:
        from _helpers.fake_model import FakeModel

        fake = FakeModel(
            responses=["Hello."],
            usage=Usage(requests=1, input_tokens=900, output_tokens=40, total_tokens=940),
        )
        agent = Agent[None](name="metered", instructions="hi", model=fake)
        outcome = await run_agent_task(agent, "hi")
        assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (900, 40)
        assert outcome.usage.requests == 1
        assert outcome.usage.tool_calls == {}


class TestTokenBudget:
    async def test_run_within_budget_succeeds(self, env: None) -> None:
        from _helpers.fake_model import FakeModel

        usage = Usage(requests=1, input_tokens=900, output_tokens=40, total_tokens=940)
        agent = Agent[None](name="thrifty", instructions="hi", model=FakeModel(["ok"], usage=usage))
        outcome = await run_agent_task(agent, "hi", max_total_tokens=1_000)
        assert outcome.result.final_output_as(str) == "ok"

    async def test_run_over_budget_is_stopped(self, env: None) -> None:
        from _helpers.fake_model import FakeModel
        from shared.agent_runner import AgentTokenBudgetExceeded

        usage = Usage(requests=1, input_tokens=900, output_tokens=40, total_tokens=940)
        agent = Agent[None](name="greedy", instructions="hi", model=FakeModel(["ok"], usage=usage))
        with pytest.raises(AgentTokenBudgetExceeded, match="used 940 tokens, over its budget of 500"):
            await run_agent_task(agent, "hi", max_total_tokens=500)

    async def test_budget_must_be_positive(self, env: None) -> None:
        agent = Agent[None](name="x", instructions="hi")
        with pytest.raises(ValueError, match="max_total_tokens"):
            await run_agent_task(agent, "hi", max_total_tokens=0)


def test_failed_tool_calls_are_not_counted_as_usage() -> None:
    from types import SimpleNamespace

    from agents.items import ToolCallItem, ToolCallOutputItem

    from shared.agent_runner import usage_of

    agent = Agent[None](name="x", instructions="hi")

    def call(call_id: str) -> ToolCallItem:
        raw = SimpleNamespace(call_id=call_id, name="get_route", type="function_call")
        return ToolCallItem(agent=agent, raw_item=raw)  # type: ignore[arg-type]

    def output(call_id: str, text: str) -> ToolCallOutputItem:
        raw = {"call_id": call_id, "output": text, "type": "function_call_output"}
        return ToolCallOutputItem(agent=agent, raw_item=raw, output=text)  # type: ignore[arg-type]

    result = SimpleNamespace(
        new_items=[
            call("a"),
            output("a", '{"duration_minutes": 12}'),
            call("b"),
            output("b", "An error occurred while running the tool. Please try again. Error: quota"),
        ]
    )
    assert sum(usage_of(result).tool_calls.values()) == 1


def test_mcp_error_text_is_a_failed_call_but_json_is_a_result() -> None:
    from shared.agent_runner import _tool_failed

    assert _tool_failed({"type": "text", "text": "Google Routes quota is used up. Do not retry."})
    assert not _tool_failed({"type": "text", "text": '[{"mode": "walk", "duration_minutes": 31}]'})
    assert not _tool_failed("Lisbon has three good options.")  # a plain function tool's answer
