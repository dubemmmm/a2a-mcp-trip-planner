"""Fixed price sheets for tests of the payment mechanics.

The production sheets in `economy.pricing` follow real provider prices and
change when those do. Tests of quoting, holding and settling use these round
numbers instead, so they only fail when the mechanics change.
"""

from __future__ import annotations

from typing import Any

from economy.pricing import PriceSheet, PricingPolicy, SkillPrice, TokenRate
from economy.simulation import SimulatedTripWallet

TEST_TOKEN_RATE = TokenRate(input_mc_per_mtok=25_000, output_mc_per_mtok=100_000)
TEST_ORCHESTRATOR_RATE = TokenRate(input_mc_per_mtok=50_000, output_mc_per_mtok=200_000)

TRAVEL_PRICE_SHEET = PriceSheet(
    payee_wallet="travel",
    skills={
        "search_flights": SkillPrice(base_mc=400, max_mc=2_500, estimate_mc=1_100),
        "search_hotels": SkillPrice(base_mc=300, max_mc=2_000, estimate_mc=1_000),
        "estimate_total_cost": SkillPrice(base_mc=100, max_mc=500, estimate_mc=200),
    },
    token_rate=TEST_TOKEN_RATE,
    tool_call_mc={"search_flights": 200, "search_hotels": 200, "estimate_total_cost": 0},
)

LOCAL_PRICE_SHEET = PriceSheet(
    payee_wallet="local",
    skills={
        "find_attractions": SkillPrice(base_mc=300, max_mc=2_000, estimate_mc=900),
        "recommend_restaurants": SkillPrice(base_mc=300, max_mc=2_000, estimate_mc=900),
        "get_weather_forecast": SkillPrice(base_mc=100, max_mc=800, estimate_mc=300),
    },
    token_rate=TEST_TOKEN_RATE,
    tool_call_mc={"find_attractions": 100, "recommend_restaurants": 100, "get_weather_forecast": 20},
)

TRANSIT_PRICE_SHEET = PriceSheet(
    payee_wallet="transit",
    skills={
        "get_route": SkillPrice(base_mc=200, max_mc=1_500, estimate_mc=700),
        "compare_modes": SkillPrice(base_mc=300, max_mc=2_000, estimate_mc=900),
        "total_travel_minutes": SkillPrice(base_mc=100, max_mc=500, estimate_mc=150),
    },
    token_rate=TEST_TOKEN_RATE,
    tool_call_mc={"get_route": 50, "compare_modes": 150, "total_travel_minutes": 0},
)


def test_policies() -> dict[str, PricingPolicy]:
    return {
        sheet.payee_wallet: PricingPolicy(sheet)
        for sheet in (TRAVEL_PRICE_SHEET, LOCAL_PRICE_SHEET, TRANSIT_PRICE_SHEET)
    }


test_policies.__test__ = False  # type: ignore[attr-defined]


def test_wallet(budget_mc: int, **kwargs: Any) -> SimulatedTripWallet:
    kwargs.setdefault("policies", test_policies())
    kwargs.setdefault("orchestrator_rate", TEST_ORCHESTRATOR_RATE)
    return SimulatedTripWallet(budget_mc, **kwargs)


test_wallet.__test__ = False  # type: ignore[attr-defined]
