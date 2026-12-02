"""Every agent must wait longer than the SDK's 5s default for an MCP tool call.

A provider search (SerpApi flights, Google Places) can take longer than 5s;
with the default, the call is dropped and the agent run fails or times out.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from agents_concierge.agent import build_concierge_mcp_server
from agents_local.agent import build_local_mcp_server
from agents_transit.agent import build_transit_mcp_server
from agents_travel.agent import build_travel_mcp_server
from agents_travel.clients import serpapi

BUILDERS = [
    build_travel_mcp_server,
    build_local_mcp_server,
    build_transit_mcp_server,
    build_concierge_mcp_server,
]


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ENVIRONMENT", "test")


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("mcp_url", [None, "http://localhost:9000/mcp"])
def test_tool_call_timeout_defaults_to_thirty_seconds(
    env: None, build: Callable[..., Any], mcp_url: str | None
) -> None:
    assert build(mcp_url=mcp_url).client_session_timeout_seconds == 30.0


@pytest.mark.parametrize("build", BUILDERS)
def test_tool_call_timeout_is_configurable(
    env: None, monkeypatch: pytest.MonkeyPatch, build: Callable[..., Any]
) -> None:
    monkeypatch.setenv("MCP_TOOL_TIMEOUT_SECONDS", "45")
    assert build().client_session_timeout_seconds == 45.0


def test_flight_search_http_timeout_fits_inside_the_tool_call_timeout(env: None) -> None:
    from shared.config import get_settings

    assert serpapi._DEFAULT_TIMEOUT.read is not None
    assert serpapi._DEFAULT_TIMEOUT.read < get_settings().mcp_tool_timeout_seconds
