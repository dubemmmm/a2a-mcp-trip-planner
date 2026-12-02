"""Tests for the simulated trip wallet."""

from __future__ import annotations

from _helpers.price_sheets import test_wallet  # noqa: I001

import random

import pytest

from economy.payer import Rejection
from economy.policy import RejectReason
from economy.pricing import UnknownSkillPrice
from economy.simulation import SimulatedHold, SimulatedTripWallet

SKILL = "search_flights"  # travel sheet: base 400, estimate 1100 -> quote 1500
# 15k in + 1k out at the specialist rate = 475 mc; two flight searches = 400 mc.
METERED = {
    "status": "metered",
    "charge": {"skill_id": SKILL, "base_mc": 400.0, "llm_mc": 475.0, "api_mc": 400.0},
    "usage": {
        "requests": 3.0,
        "input_tokens": 15_000.0,
        "output_tokens": 1_000.0,
        "tool_calls": {"search_flights": 2.0},
    },
}


def _hold(wallet: SimulatedTripWallet, agent: str = "travel", skill: str = SKILL) -> SimulatedHold:
    hold = wallet.reserve(agent, skill)
    assert isinstance(hold, SimulatedHold)
    return hold


def test_reserve_holds_the_quote_and_capture_returns_the_rest() -> None:
    wallet = test_wallet(10_000)
    hold = _hold(wallet)
    assert (hold.quote_mc, hold.amount_mc, hold.countered) == (1_500, 1_500, False)
    assert (wallet.held_mc, wallet.spent_mc, wallet.remaining_mc) == (1_500, 0, 8_500)

    charge = wallet.capture(hold, METERED)

    assert (charge.base_mc, charge.llm_mc, charge.api_mc) == (400, 475, 400)
    assert (charge.charged_mc, charge.refunded_mc, charge.estimated) == (1_275, 225, False)
    assert charge.usage["tool_calls"] == {"search_flights": 2}
    assert (wallet.held_mc, wallet.spent_mc, wallet.remaining_mc) == (0, 1_275, 8_725)
    assert wallet.spent_by_agent() == {"travel": 1_275}


def test_charge_is_capped_at_the_hold() -> None:
    wallet = test_wallet(10_000)
    hold = _hold(wallet)
    costly = {"charge": {"base_mc": 400, "llm_mc": 4_000, "api_mc": 400}}
    assert wallet.capture(hold, costly).charged_mc == hold.amount_mc


@pytest.mark.parametrize("economy", [None, {}, {"charge": {"base_mc": "x"}}, {"charge": {"base_mc": -1}}])
def test_missing_or_malformed_metering_falls_back_to_the_estimate(economy: object) -> None:
    wallet = test_wallet(10_000)
    charge = wallet.capture(_hold(wallet), economy)  # type: ignore[arg-type]
    assert charge.estimated is True
    assert charge.charged_mc == 1_500  # base 400 + estimate 1100


def test_quote_above_the_remaining_budget_is_countered_down() -> None:
    wallet = test_wallet(1_000)
    hold = _hold(wallet)
    assert (hold.quote_mc, hold.amount_mc, hold.countered) == (1_500, 1_000, True)
    assert wallet.remaining_mc == 0
    assert wallet.capture(hold, METERED).charged_mc == 1_000


def test_call_is_rejected_when_the_budget_cannot_cover_the_base_fee() -> None:
    wallet = test_wallet(300)  # below the 400 mc base fee
    rejected = wallet.reserve("travel", SKILL)
    assert isinstance(rejected, Rejection)
    assert rejected.reason is RejectReason.TRIP_BUDGET_EXHAUSTED
    assert rejected.quote_mc == 1_500
    assert wallet.held_mc == 0


def test_release_returns_the_hold_and_is_idempotent() -> None:
    wallet = test_wallet(5_000)
    hold = _hold(wallet)
    wallet.release(hold)
    wallet.release(hold)
    assert (wallet.held_mc, wallet.spent_mc, wallet.remaining_mc) == (0, 0, 5_000)
    with pytest.raises(ValueError):
        wallet.capture(hold, METERED)


def test_parallel_holds_share_one_budget() -> None:
    wallet = test_wallet(3_000)
    _hold(wallet, "travel", "search_flights")  # 1500
    _hold(wallet, "local", "find_attractions")  # 1200
    third = _hold(wallet, "transit", "get_route")  # quote 900, only 300 left
    assert third.amount_mc == 300
    assert isinstance(wallet.reserve("travel", "search_hotels"), Rejection)


def test_orchestrator_inference_is_metered_and_can_overdraw() -> None:
    wallet = test_wallet(1_000)
    # 10k in at 50_000/Mtok = 500; 1k out at 200_000/Mtok = 200.
    assert wallet.meter_inference(input_tokens=10_000, output_tokens=1_000) == 700
    assert wallet.spent_by_agent() == {"concierge": 700}
    wallet.meter_inference(input_tokens=10_000, output_tokens=1_000)
    assert (wallet.remaining_mc, wallet.overdrawn_mc) == (0, 400)


def test_metered_usage_moves_later_quotes_toward_real_cost() -> None:
    wallet = test_wallet(50_000)
    before = wallet.quote("travel", SKILL)
    wallet.capture(_hold(wallet), METERED)  # variable cost 875 < the 1100 estimate
    assert wallet.quote("travel", SKILL) < before


def test_unknown_agent_or_skill_has_no_price() -> None:
    wallet = test_wallet(5_000)
    assert wallet.prices("travel", SKILL) is True
    assert wallet.prices("travel", "nope") is False
    assert wallet.prices("stranger", SKILL) is False
    with pytest.raises(UnknownSkillPrice):
        wallet.quote("stranger", SKILL)


def test_random_budget_stays_in_range_and_is_reproducible() -> None:
    budgets = {
        SimulatedTripWallet.random(min_mc=9_000, max_mc=16_000, rng=random.Random(seed)).budget_mc
        for seed in range(200)
    }
    assert len(budgets) > 5
    assert all(9_000 <= b <= 16_000 and b % 250 == 0 for b in budgets)
    again = SimulatedTripWallet.random(min_mc=9_000, max_mc=16_000, rng=random.Random(7))
    assert again.budget_mc == SimulatedTripWallet.random(
        min_mc=9_000, max_mc=16_000, rng=random.Random(7)
    ).budget_mc


@pytest.mark.parametrize("bounds", [(0, 10), (10, 5)])
def test_random_budget_rejects_bad_bounds(bounds: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        SimulatedTripWallet.random(min_mc=bounds[0], max_mc=bounds[1])
