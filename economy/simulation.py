"""A simulated trip wallet for running the agent economy without a ledger.

The real economy needs the ledger service and a key per agent. Without them
the specialists still meter every task (tokens and tool calls, priced from
their sheet) and attach the would-be charge to the response artifact. This
module turns those metered charges into the same quote -> hold -> capture
story the ledger tells, entirely in memory, so a demo can show credits moving
between agents:

    quote    the specialist's published ceiling for the skill
    hold     that ceiling set aside from the trip budget (countered down to
             what is left when the budget is nearly spent)
    capture  the metered cost, capped at the hold; the rest returns to the
             budget
    meter    the orchestrator's own model usage, charged as it happens

Only the opening budget is random. Charges come from what each run really
consumed. No credits exist anywhere: nothing here talks to the ledger.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from shared.agent_runner import RunUsage

from .payer import Rejection
from .policy import RejectReason, credits
from .pricing import (
    LOCAL_PRICE_SHEET,
    ORCHESTRATOR_TOKEN_RATE,
    TRANSIT_PRICE_SHEET,
    TRAVEL_PRICE_SHEET,
    PricingPolicy,
    TokenRate,
    USD_PER_CREDIT,
    UnknownSkillPrice,
    _ceil_div,
    mc_to_usd,
)


ORCHESTRATOR_WALLET = "concierge"
_BUDGET_STEP_MC = 250
_PER_MILLION = 1_000_000


def default_policies() -> dict[str, PricingPolicy]:
    """One pricing policy per specialist, keyed by wallet name.

    Keep the result for the life of the process: each policy learns a moving
    average of metered cost, so quotes follow what the agents really spend.
    """
    return {
        sheet.payee_wallet: PricingPolicy(sheet)
        for sheet in (TRAVEL_PRICE_SHEET, LOCAL_PRICE_SHEET, TRANSIT_PRICE_SHEET)
    }


def rate_card(
    policies: Mapping[str, PricingPolicy] | None = None,
    *,
    orchestrator_rate: TokenRate = ORCHESTRATOR_TOKEN_RATE,
    orchestrator_model: str | None = None,
    specialist_model: str | None = None,
) -> dict[str, Any]:
    """What every agent charges, in a shape the web page can print.

    Token prices are in US dollars per million tokens; fees and lookups are
    in millicredits.
    """

    def tokens(rate: TokenRate) -> dict[str, float]:
        return {
            "input_usd_per_mtok": mc_to_usd(rate.input_mc_per_mtok),
            "output_usd_per_mtok": mc_to_usd(rate.output_mc_per_mtok),
        }

    agents: dict[str, Any] = {
        ORCHESTRATOR_WALLET: {
            "model": orchestrator_model,
            **tokens(orchestrator_rate),
            "base_fee_mc": 0,
            "lookups_mc": {},
        }
    }
    for name, policy in (policies or default_policies()).items():
        sheet = policy.sheet
        agents[name] = {
            "model": specialist_model,
            **tokens(sheet.token_rate),
            "base_fee_mc": sheet.skills[sheet.default_skill].base_mc,
            "lookups_mc": {tool: cost for tool, cost in sheet.tool_call_mc.items() if cost > 0},
        }
    return {"usd_per_credit": USD_PER_CREDIT, "agents": agents}


@dataclass(frozen=True)
class SimulatedHold:
    """Credits set aside for one delegation that is still running."""

    hold_id: str
    agent: str
    skill_id: str
    quote_mc: int
    amount_mc: int

    @property
    def countered(self) -> bool:
        return self.amount_mc < self.quote_mc


@dataclass(frozen=True)
class SimulatedCharge:
    """How one delegation was settled against its hold."""

    agent: str
    skill_id: str
    held_mc: int
    base_mc: int
    llm_mc: int
    api_mc: int
    charged_mc: int
    # True when the specialist sent no metered charge and the sheet's
    # estimate was used instead.
    estimated: bool
    usage: Mapping[str, Any]

    @property
    def refunded_mc(self) -> int:
        return self.held_mc - self.charged_mc


class SimulatedTripWallet:
    """One trip's budget. Not thread-safe; use from a single event loop."""

    def __init__(
        self,
        budget_mc: int,
        *,
        policies: Mapping[str, PricingPolicy] | None = None,
        orchestrator_rate: TokenRate = ORCHESTRATOR_TOKEN_RATE,
    ) -> None:
        if budget_mc <= 0:
            raise ValueError("budget_mc must be positive")
        self.budget_mc = budget_mc
        self._policies = dict(policies) if policies is not None else default_policies()
        self._orchestrator_rate = orchestrator_rate
        self._holds: dict[str, SimulatedHold] = {}
        self._spent: dict[str, int] = {}

    @classmethod
    def random(
        cls,
        *,
        min_mc: int,
        max_mc: int,
        policies: Mapping[str, PricingPolicy] | None = None,
        rng: random.Random | None = None,
    ) -> "SimulatedTripWallet":
        """Open a wallet with a budget drawn uniformly from [min_mc, max_mc]."""
        if min_mc <= 0 or max_mc < min_mc:
            raise ValueError("need 0 < min_mc <= max_mc")
        drawn = (rng or random).randint(min_mc, max_mc)
        rounded = round(drawn / _BUDGET_STEP_MC) * _BUDGET_STEP_MC
        return cls(max(min_mc, min(max_mc, rounded)), policies=policies)

    # ------------------------------------------------------------ balances

    @property
    def held_mc(self) -> int:
        return sum(hold.amount_mc for hold in self._holds.values())

    @property
    def spent_mc(self) -> int:
        return sum(self._spent.values())

    @property
    def remaining_mc(self) -> int:
        """Budget not yet spent or held. Never negative."""
        return max(0, self.budget_mc - self.spent_mc - self.held_mc)

    @property
    def overdrawn_mc(self) -> int:
        """Spending past the budget. Only the orchestrator's own model usage
        can cause it: it is metered after the fact and cannot be declined."""
        return max(0, self.spent_mc + self.held_mc - self.budget_mc)

    def spent_by_agent(self) -> dict[str, int]:
        return dict(self._spent)

    # ------------------------------------------------------------- pricing

    def prices(self, agent: str, skill_id: str) -> bool:
        """Whether this wallet knows a price for `agent`'s `skill_id`."""
        policy = self._policies.get(agent)
        return policy is not None and skill_id in policy.sheet.skills

    def quote(self, agent: str, skill_id: str) -> int:
        """The specialist's ceiling for one call. Raises UnknownSkillPrice."""
        policy = self._policies.get(agent)
        if policy is None:
            raise UnknownSkillPrice(f"{agent}:{skill_id}")
        return policy.quote(skill_id)

    # ---------------------------------------------------------- delegation

    def reserve(self, agent: str, skill_id: str) -> SimulatedHold | Rejection:
        """Quote the call and hold its ceiling, or say why it cannot be paid.

        A quote above what is left is countered down to the remaining budget
        when that still covers the skill's base fee, as `SpendPolicy` does.
        """
        quote_mc = self.quote(agent, skill_id)
        base_mc = self._policies[agent].price(skill_id).base_mc
        remaining = self.remaining_mc
        amount_mc = quote_mc
        if quote_mc > remaining:
            if remaining <= 0 or remaining < base_mc:
                return Rejection(
                    RejectReason.TRIP_BUDGET_EXHAUSTED,
                    f"quote {credits(quote_mc)} exceeds the trip's remaining budget of "
                    f"{credits(remaining)}",
                    quote_mc=quote_mc,
                )
            amount_mc = remaining
        hold = SimulatedHold(
            hold_id=f"sim-{uuid.uuid4().hex[:12]}",
            agent=agent,
            skill_id=skill_id,
            quote_mc=quote_mc,
            amount_mc=amount_mc,
        )
        self._holds[hold.hold_id] = hold
        return hold

    def capture(self, hold: SimulatedHold, economy: Mapping[str, Any] | None) -> SimulatedCharge:
        """Settle a finished call from the specialist's metered charge.

        `economy` is the `"economy"` metadata the specialist attached to its
        artifact. When it is missing or malformed the sheet's estimate stands
        in, and the charge is flagged as estimated.
        """
        self._take(hold)
        policy = self._policies[hold.agent]
        metered = _metered_parts(economy)
        usage = _usage(economy)
        if metered is not None:
            base_mc, llm_mc, api_mc = metered
            estimated = False
            if usage is not None:
                policy.record(hold.skill_id, usage)
        else:
            base_mc = policy.price(hold.skill_id).base_mc
            llm_mc, api_mc = policy.estimate_mc(hold.skill_id), 0
            estimated = True
        charged_mc = min(hold.amount_mc, base_mc + llm_mc + api_mc)
        self._spent[hold.agent] = self._spent.get(hold.agent, 0) + charged_mc
        return SimulatedCharge(
            agent=hold.agent,
            skill_id=hold.skill_id,
            held_mc=hold.amount_mc,
            base_mc=base_mc,
            llm_mc=llm_mc,
            api_mc=api_mc,
            charged_mc=charged_mc,
            estimated=estimated,
            usage=usage.to_dict() if usage is not None else {},
        )

    def release(self, hold: SimulatedHold) -> None:
        """Return a hold after failed work. Releasing twice is harmless."""
        self._holds.pop(hold.hold_id, None)

    def _take(self, hold: SimulatedHold) -> None:
        if self._holds.pop(hold.hold_id, None) is None:
            raise ValueError(f"hold {hold.hold_id} is not held")

    # -------------------------------------------------------- orchestrator

    def meter_inference(self, *, input_tokens: int, output_tokens: int) -> int:
        """Charge the orchestrator for one model response. Returns the cost."""
        rate = self._orchestrator_rate
        cost_mc = _ceil_div(
            max(0, input_tokens) * rate.input_mc_per_mtok
            + max(0, output_tokens) * rate.output_mc_per_mtok,
            _PER_MILLION,
        )
        self._spent[ORCHESTRATOR_WALLET] = self._spent.get(ORCHESTRATOR_WALLET, 0) + cost_mc
        return cost_mc


def _as_mc(value: Any) -> int | None:
    """Read a millicredit amount that travelled through JSON (ints as floats)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    amount = int(value)
    return amount if amount >= 0 and amount == value else None


def _metered_parts(economy: Mapping[str, Any] | None) -> tuple[int, int, int] | None:
    charge = economy.get("charge") if isinstance(economy, Mapping) else None
    if not isinstance(charge, Mapping):
        return None
    parts = tuple(_as_mc(charge.get(key)) for key in ("base_mc", "llm_mc", "api_mc"))
    if any(part is None for part in parts):
        return None
    base_mc, llm_mc, api_mc = parts
    assert base_mc is not None and llm_mc is not None and api_mc is not None
    return base_mc, llm_mc, api_mc


def _usage(economy: Mapping[str, Any] | None) -> RunUsage | None:
    raw = economy.get("usage") if isinstance(economy, Mapping) else None
    if not isinstance(raw, Mapping):
        return None
    tool_calls = raw.get("tool_calls")
    calls: dict[str, int] = {}
    if isinstance(tool_calls, Mapping):
        for name, count in tool_calls.items():
            parsed = _as_mc(count)
            if isinstance(name, str) and parsed is not None:
                calls[name] = parsed
    return RunUsage(
        requests=_as_mc(raw.get("requests")) or 0,
        input_tokens=_as_mc(raw.get("input_tokens")) or 0,
        output_tokens=_as_mc(raw.get("output_tokens")) or 0,
        tool_calls=calls,
    )
