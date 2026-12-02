"""Starlette application exposing the trip planner through a structured form."""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from agents import Agent, AgentHooks, ModelResponse, RunContextWrapper
from pydantic import ValidationError
import structlog
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agents_concierge.agent import build_orchestrating_concierge
from agents_concierge.delegation import build_delegation_tools
from agents_concierge.models import TripPlanResponse
from economy.client import LedgerClient
from economy.payer import Payer
from economy.policy import SpendPolicy, credits
from economy.pricing import PricingPolicy
from economy.pricing import mc_to_usd
from economy.simulation import SimulatedTripWallet, default_policies, rate_card
from shared.a2a_client import AgentDiscovery
from shared.agent_events import AgentEvent, AgentEventQueue, emit_agent_event
from shared.agent_runner import AgentTaskError, AgentTaskTimeout, AgentTokenBudgetExceeded
from shared.config import get_settings
from shared.output_validation import OutputValidationError, validate_agent_output
from shared.rate_limit import RateLimiter, Window

from .models import TRIP_PLAN_SCHEMA_VERSION, PlanResult, WebTripRequest
from .visitors import GUEST_PREFIX, Visitor, VisitorStore

_ROOT = Path(__file__).resolve().parent
_STATIC = _ROOT / "static"
PlanRunner = Callable[[WebTripRequest], Awaitable[PlanResult]]
StreamingPlanRunner = Callable[[WebTripRequest, AgentEventQueue], Awaitable[PlanResult]]

_MAX_LIVE_SESSIONS = 100
_SESSION_RETENTION_SECONDS = 600.0
_TERMINAL_EVENT_KINDS = {"plan.completed", "plan.failed"}
SESSION_COOKIE = "atlas_session"
DEVICE_COOKIE = "atlas_device"
_DEVICE_COOKIE_SECONDS = 365 * 24 * 3600
_LOGGER = structlog.get_logger(__name__)


@dataclass
class PlanSession:
    """One background planning run and a replayable record of its events.

    The runner writes to `events`; a pump task copies them into `history`.
    Streams read from `history` by index, so a page that reloads or loses its
    connection can pick up where it left off (or replay from the start).
    """

    session_id: str
    owner: str | None
    events: AgentEventQueue
    history: list[AgentEvent] = field(default_factory=list)
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    done: bool = False
    task: asyncio.Task[None] | None = None
    pump_task: asyncio.Task[None] | None = None
    cleanup_task: asyncio.Task[None] | None = None


class _InferenceMeter(AgentHooks[None]):
    """Charge the Concierge's own model usage to the simulated trip wallet.

    Runs after every model response, so the wallet drains turn by turn while
    the Concierge plans, not in one lump at the end.
    """

    def __init__(self, wallet: SimulatedTripWallet, event_queue: AgentEventQueue | None) -> None:
        self._wallet = wallet
        self._events = event_queue

    async def on_llm_end(
        self,
        context: RunContextWrapper[None],
        agent: Agent[None],
        response: ModelResponse,
    ) -> None:
        usage = response.usage
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        charged_mc = self._wallet.meter_inference(
            input_tokens=input_tokens, output_tokens=output_tokens
        )
        if charged_mc <= 0:
            return
        emit_agent_event(
            self._events,
            kind="payment.metered",
            agent=agent.name,
            message=(
                f"Concierge used {input_tokens:,} tokens in and {output_tokens:,} out, "
                f"costing {credits(charged_mc)}"
            ),
            data={
                "charged_mc": charged_mc,
                "llm_mc": charged_mc,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "trip_remaining_mc": self._wallet.remaining_mc,
                "simulated": True,
            },
        )


def _open_simulated_wallet(
    policies: Mapping[str, PricingPolicy] | None,
) -> SimulatedTripWallet | None:
    settings = get_settings()
    if not settings.economy_sim_enabled:
        return None
    bounds = (settings.economy_sim_budget_min_mc, settings.economy_sim_budget_max_mc)
    return SimulatedTripWallet.random(min_mc=min(bounds), max_mc=max(bounds), policies=policies)


async def _run_agent_plan(
    trip: WebTripRequest,
    *,
    discovery: AgentDiscovery,
    event_queue: AgentEventQueue | None = None,
    sim_policies: Mapping[str, PricingPolicy] | None = None,
) -> PlanResult:
    settings = get_settings()
    # With a Concierge key, each plan is one trip with its own credit budget;
    # without one, paid specialists are simply reported as not called.
    ledger = LedgerClient.from_settings("concierge", settings)
    payer = (
        Payer(
            ledger,
            SpendPolicy(max_call_mc=settings.economy_max_call_mc),
            trip_id=f"web-{uuid4().hex[:12]}",
            trip_budget_mc=settings.economy_max_trip_mc,
        )
        if ledger is not None
        else None
    )
    # No ledger: simulate the same economy from the agents' metered usage,
    # against a budget drawn at random for this trip.
    wallet = _open_simulated_wallet(sim_policies) if payer is None else None
    budget_mc = wallet.budget_mc if wallet is not None else settings.economy_max_trip_mc
    if payer is not None or wallet is not None:
        emit_agent_event(
            event_queue,
            kind="budget.opened",
            agent="concierge",
            message=(
                f"Trip wallet opened with {credits(budget_mc)}, "
                f"about ${mc_to_usd(budget_mc):.2f} of running costs"
            ),
            data={"budget_mc": budget_mc, "simulated": wallet is not None},
        )
    tools = build_delegation_tools(
        travel_url=settings.travel_a2a_url,
        local_url=settings.local_a2a_url,
        transit_url=settings.transit_a2a_url,
        discovery=discovery,
        timeout_seconds=min(settings.web_plan_timeout_seconds, 180.0),
        event_queue=event_queue,
        payer=payer,
        wallet=wallet,
    )
    agent = build_orchestrating_concierge(tools)
    if wallet is not None:
        agent.hooks = _InferenceMeter(wallet, event_queue)
    mcp_server: Any = agent.mcp_servers[0]
    started_at = time.monotonic()
    try:
        async with mcp_server:
            validated = await validate_agent_output(
                agent,
                trip.to_agent_prompt(),
                TripPlanResponse,
                timeout_seconds=settings.web_plan_timeout_seconds,
                max_turns=settings.web_max_turns,
                event_queue=event_queue,
                max_total_tokens=settings.web_max_tokens_per_plan or None,
            )
    finally:
        if ledger is not None:
            await ledger.close()
    return PlanResult(
        plan=validated.value,
        duration_seconds=time.monotonic() - started_at,
        validation_retried=validated.retried,
    )


# --------------------------------------------------------------- visitors


@dataclass(frozen=True)
class DemoAccess:
    """The public sign-in shown on the sign-in page."""

    username: str
    password: str
    limit_by_address: bool = True

    def matches(self, username: str, password: str) -> bool:
        same_name = hmac.compare_digest(username.strip().lower().encode(), self.username.encode())
        return same_name and hmac.compare_digest(password.encode(), self.password.encode())


def _display_name(visitor: Visitor) -> str:
    return "guest" if visitor.username.startswith(GUEST_PREFIX) else visitor.username


def _visitors(request: Request) -> VisitorStore | None:
    """The account store, or None when sign-in is switched off."""
    store: VisitorStore | None = getattr(request.app.state, "visitors", None)
    return store


def _current_visitor(request: Request) -> Visitor | None:
    store = _visitors(request)
    if store is None:
        return None
    return store.session_visitor(request.cookies.get(SESSION_COOKIE))


def _client_address(request: Request) -> str:
    return request.client.host if request.client is not None else "unknown"


def _page(name: str) -> Response:
    response = FileResponse(_STATIC / name)
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["X-Trip-Planner-Schema"] = TRIP_PLAN_SCHEMA_VERSION
    return response


def _json(body: dict[str, Any], status_code: int = 200) -> JSONResponse:
    response = JSONResponse(body, status_code=status_code)
    response.headers["Cache-Control"] = "no-store"
    return response


def _sign_in_required() -> JSONResponse:
    return _json({"error": "Sign in to plan a trip.", "sign_in": "/login"}, 401)


async def _homepage(request: Request) -> Response:
    if _visitors(request) is not None and _current_visitor(request) is None:
        return RedirectResponse("/login", status_code=303)
    return _page("index.html")


async def _login_page(request: Request) -> Response:
    if _visitors(request) is None or _current_visitor(request) is not None:
        return RedirectResponse("/", status_code=303)
    return _page("login.html")


async def _login(request: Request) -> Response:
    store = _visitors(request)
    if store is None:
        return _json({"error": "Sign-in is switched off on this server."}, 404)

    limiter: RateLimiter | None = getattr(request.app.state, "login_limiter", None)
    if limiter is not None:
        decision = limiter.check(_client_address(request))
        if not decision.allowed:
            minutes = max(1, round(decision.retry_after_seconds / 60))
            response = _json(
                {
                    "error": "Too many sign-in attempts. Try again in about "
                    f"{minutes} minute{'' if minutes == 1 else 's'}."
                },
                429,
            )
            response.headers["Retry-After"] = decision.retry_after_header
            return response

    try:
        body: Any = await request.json()
    except Exception:
        body = None
    username = body.get("username") if isinstance(body, dict) else None
    password = body.get("password") if isinstance(body, dict) else None
    if not isinstance(username, str) or not isinstance(password, str) or not username or not password:
        return _json({"error": "Enter your username and password."}, 400)
    if len(username) > 64 or len(password) > 256:
        return _json({"error": "That username or password is not right."}, 401)

    # scrypt is deliberately slow; keep it off the event loop.
    demo: DemoAccess | None = getattr(request.app.state, "demo", None)
    device_token: str | None = None
    if demo is not None and demo.matches(username, password):
        # The public demo sign-in: each device gets its own one-plan guest.
        device_token = request.cookies.get(DEVICE_COOKIE) or secrets.token_urlsafe(24)
        address = _client_address(request) if demo.limit_by_address else None
        visitor: Visitor | None = await asyncio.to_thread(
            store.guest, device_token, address=address
        )
    else:
        visitor = await asyncio.to_thread(store.verify, username, password)
    if visitor is None:
        # One message for both cases, so the form does not reveal usernames.
        return _json({"error": "That username or password is not right."}, 401)

    ttl: float = request.app.state.session_ttl_seconds
    token = store.create_session(visitor.username, ttl_seconds=ttl)
    response = _json({"username": _display_name(visitor)})
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(ttl),
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )
    if device_token is not None:
        response.set_cookie(
            DEVICE_COOKIE,
            device_token,
            max_age=_DEVICE_COOKIE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
            path="/",
        )
    return response


async def _login_info(request: Request) -> Response:
    """The public demo sign-in to print on the sign-in page, if there is one."""
    demo: DemoAccess | None = getattr(request.app.state, "demo", None)
    if _visitors(request) is None or demo is None:
        return _json({"demo": None})
    return _json({"demo": {"username": demo.username, "password": demo.password}})


async def _logout(request: Request) -> Response:
    store = _visitors(request)
    if store is not None:
        store.end_session(request.cookies.get(SESSION_COOKIE))
    response = _json({"signed_out": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


async def _me(request: Request) -> Response:
    """Who is signed in, what they may still do, and anything to resume."""
    store = _visitors(request)
    if store is None:
        return _json(
            {
                "auth_enabled": False,
                "username": None,
                "plans_allowed": None,
                "plans_left": None,
                "active_plan": None,
                "last_result": None,
            }
        )
    visitor = _current_visitor(request)
    if visitor is None:
        return _sign_in_required()

    active: dict[str, str] = getattr(request.app.state, "active_plans", {})
    sessions: dict[str, PlanSession] = getattr(request.app.state, "plan_sessions", {})
    plan_id = active.get(visitor.username)
    stored = store.last_result(visitor.username)
    return _json(
        {
            "auth_enabled": True,
            "username": _display_name(visitor),
            "plans_allowed": visitor.plans_allowed,
            "plans_left": visitor.plans_left,
            "active_plan": (
                {"plan_id": plan_id, "stream_url": _stream_url(plan_id)}
                if plan_id is not None and plan_id in sessions
                else None
            ),
            "last_result": json.loads(stored) if stored else None,
        }
    )


async def _rates(request: Request) -> Response:
    """What each agent charges, for the page's explanation of the costs."""
    if _visitors(request) is not None and _current_visitor(request) is None:
        return _sign_in_required()
    models: dict[str, str | None] = getattr(request.app.state, "models", {})
    return _json(
        rate_card(
            getattr(request.app.state, "sim_policies", None),
            orchestrator_model=models.get("orchestrator"),
            specialist_model=models.get("specialist"),
        )
    )


async def _health(_request: Request) -> Response:
    return JSONResponse(
        {
            "status": "ok",
            "service": "trip-planner-web",
            "response_schema": TRIP_PLAN_SCHEMA_VERSION,
        }
    )


# ------------------------------------------------------------------ plans

_TOKEN_BUDGET_MESSAGE = (
    "This trip needed more model usage than one plan is allowed. Try a simpler request."
)
_FAILURE_MESSAGES: tuple[tuple[type[Exception], str, int], ...] = (
    (AgentTaskTimeout, "Planning took too long. Try a narrower trip request.", 504),
    (AgentTokenBudgetExceeded, _TOKEN_BUDGET_MESSAGE, 502),
    (AgentTaskError, "The agent network could not complete this trip right now.", 502),
    (OutputValidationError, "The trip was planned, but its result could not be structured.", 502),
)
_UNEXPECTED_FAILURE = "The planning service encountered an unexpected error."


def _failure(error: Exception) -> tuple[str, int]:
    """The visitor-facing message and HTTP status for a failed plan."""
    for error_type, message, status in _FAILURE_MESSAGES:
        if isinstance(error, error_type):
            return message, status
    return _UNEXPECTED_FAILURE, 500


def _stream_url(plan_id: str) -> str:
    return f"/api/plan/stream?plan_id={plan_id}"


def _plan_limiters() -> tuple[RateLimiter | None, RateLimiter | None]:
    """(per-client, whole-app) limiters on how many plans may be started."""
    settings = get_settings()
    return (
        RateLimiter.from_limits(per_hour=settings.web_plans_per_client_per_hour),
        RateLimiter.from_limits(per_day=settings.web_plans_per_day),
    )


def _check_plan_rate(request: Request) -> Response | None:
    """Count this plan against the rate limits; a 429 response when over.

    Every plan costs model tokens and provider searches, so the limits are
    checked only after the request is known to be valid. The per-client limit
    is checked first so one busy client does not use up the shared allowance.
    """
    per_client: RateLimiter | None = getattr(request.app.state, "plan_client_limiter", None)
    per_app: RateLimiter | None = getattr(request.app.state, "plan_app_limiter", None)
    checks = (
        (per_client, _client_address(request), "You have planned several trips recently."),
        (per_app, "", "The planner has reached its limit for today."),
    )
    for limiter, key, reason in checks:
        if limiter is None:
            continue
        decision = limiter.check(key)
        if not decision.allowed:
            minutes = max(1, round(decision.retry_after_seconds / 60))
            response = _json(
                {
                    "error": f"{reason} Try again in about {minutes} "
                    f"minute{'' if minutes == 1 else 's'}.",
                    "retry_after_seconds": int(decision.retry_after_header),
                },
                429,
            )
            response.headers["Retry-After"] = decision.retry_after_header
            return response
    if per_client is not None:
        per_client.forget_idle()
    return None


def _claim_plan(request: Request, visitor: Visitor | None) -> Response | None:
    """Take one plan from the visitor's allowance; a refusal response if none.

    Called last, after validation and rate limits, so a request that is turned
    away for another reason never uses up the visitor's plan.
    """
    store = _visitors(request)
    if store is None or visitor is None:
        return None
    active: dict[str, str] = request.app.state.active_plans
    if visitor.username in active:
        return _json(
            {
                "error": "Your trip is already being planned.",
                "plan_id": active[visitor.username],
                "stream_url": _stream_url(active[visitor.username]),
            },
            409,
        )
    if not store.begin_plan(visitor.username):
        allowed = visitor.plans_allowed or 0
        return _json(
            {
                "error": (
                    "The one plan for this device and network has been used."
                    if visitor.username.startswith(GUEST_PREFIX)
                    else "You have used your one plan. Your itinerary is still here to read."
                    if allowed == 1
                    else f"You have used all {allowed} of your plans."
                ),
                "plans_left": 0,
            },
            403,
        )
    return None


async def _plan(request: Request) -> Response:
    store = _visitors(request)
    visitor = _current_visitor(request)
    if store is not None and visitor is None:
        return _sign_in_required()

    try:
        body: Any = await request.json()
    except Exception:
        return _json({"error": "Request body must be valid JSON."}, 400)

    try:
        trip = WebTripRequest.model_validate(body)
    except ValidationError as exc:
        return _json(
            {
                "error": "Please correct the highlighted trip details.",
                "details": exc.errors(include_context=False),
            },
            422,
        )

    runner: PlanRunner | None = getattr(request.app.state, "plan_runner", None)
    streaming: StreamingPlanRunner | None = getattr(
        request.app.state, "streaming_plan_runner", None
    )
    semaphore: asyncio.Semaphore | None = getattr(request.app.state, "plan_semaphore", None)
    sessions: dict[str, PlanSession] | None = getattr(request.app.state, "plan_sessions", None)
    if runner is None or streaming is None or semaphore is None or sessions is None:
        return _json({"error": "The planning service is still starting. Try again shortly."}, 503)

    wants_live = "respond-async" in request.headers.get("prefer", "").lower()
    if wants_live and len(sessions) >= _MAX_LIVE_SESSIONS:
        return _json({"error": "The live planner is at capacity. Try again shortly."}, 503)

    refused = _check_plan_rate(request) or _claim_plan(request, visitor)
    if refused is not None:
        return refused
    owner = visitor.username if visitor is not None else None

    if wants_live:
        return _start_plan_session(request, trip, owner=owner, runner=streaming)

    try:
        async with semaphore:
            result = await runner(trip)
    except Exception as error:
        if store is not None and owner is not None:
            store.refund_plan(owner)
        message, status = _failure(error)
        return _json({"error": message}, status)

    payload = result.model_dump(mode="json")
    if store is not None and owner is not None:
        store.save_result(owner, json.dumps(payload))
    response = _json(payload)
    response.headers["X-Trip-Planner-Schema"] = TRIP_PLAN_SCHEMA_VERSION
    return response


def _start_plan_session(
    request: Request,
    trip: WebTripRequest,
    *,
    owner: str | None,
    runner: StreamingPlanRunner,
) -> Response:
    state = request.app.state
    session_id = uuid4().hex
    session = PlanSession(session_id=session_id, owner=owner, events=asyncio.Queue())
    state.plan_sessions[session_id] = session
    if owner is not None:
        state.active_plans[owner] = session_id
    session.pump_task = asyncio.create_task(_pump_events(session), name=f"web-pump-{session_id}")
    session.task = asyncio.create_task(
        _execute_plan_session(
            session,
            trip=trip,
            runner=runner,
            semaphore=state.plan_semaphore,
            sessions=state.plan_sessions,
            active_plans=state.active_plans,
            store=_visitors(request),
        ),
        name=f"web-plan-{session_id}",
    )
    response = _json({"plan_id": session_id, "stream_url": _stream_url(session_id)}, 202)
    response.headers["X-Trip-Planner-Schema"] = TRIP_PLAN_SCHEMA_VERSION
    return response


async def _pump_events(session: PlanSession) -> None:
    """Move events from the runner's queue into the replayable history."""
    while not session.done:
        event = await session.events.get()
        async with session.changed:
            session.history.append(event)
            session.done = event.kind in _TERMINAL_EVENT_KINDS
            session.changed.notify_all()


async def _execute_plan_session(
    session: PlanSession,
    *,
    trip: WebTripRequest,
    runner: StreamingPlanRunner,
    semaphore: asyncio.Semaphore,
    sessions: dict[str, PlanSession],
    active_plans: dict[str, str],
    store: VisitorStore | None,
) -> None:
    emit_agent_event(
        session.events,
        kind="plan.queued",
        agent="concierge",
        status="queued",
        message="Trip brief received; waiting for the Concierge",
    )
    owner = session.owner
    try:
        try:
            async with semaphore:
                result = await runner(trip, session.events)
        except asyncio.CancelledError:
            if store is not None and owner is not None:
                store.refund_plan(owner)
            raise
        except Exception as error:
            # A plan that fails does not use up the visitor's one plan.
            refunded = store is not None and owner is not None
            if store is not None and owner is not None:
                store.refund_plan(owner)
            message, _status = _failure(error)
            emit_agent_event(
                session.events,
                kind="plan.failed",
                agent="concierge",
                status="failed",
                message=message,
                data={"plan_refunded": refunded},
            )
        else:
            payload = result.model_dump(mode="json")
            if store is not None and owner is not None:
                store.save_result(owner, json.dumps(payload))
            emit_agent_event(
                session.events,
                kind="plan.completed",
                agent="concierge",
                status="completed",
                message="The itinerary is ready",
                data={"result": payload},
            )
    finally:
        if owner is not None and active_plans.get(owner) == session.session_id:
            del active_plans[owner]
    # Keep the finished session for a while so a reloaded or reconnecting
    # page can replay it.
    if session.session_id in sessions:
        session.cleanup_task = asyncio.create_task(
            _expire_plan_session(session.session_id, sessions),
            name=f"web-plan-expiry-{session.session_id}",
        )


async def _expire_plan_session(session_id: str, sessions: dict[str, PlanSession]) -> None:
    await asyncio.sleep(_SESSION_RETENTION_SECONDS)
    sessions.pop(session_id, None)


def _resume_index(request: Request) -> int:
    """How many events the client has already seen (SSE `Last-Event-ID`)."""
    raw = request.headers.get("last-event-id") or request.query_params.get("after") or "0"
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


async def _plan_stream(request: Request) -> Response:
    store = _visitors(request)
    visitor = _current_visitor(request)
    if store is not None and visitor is None:
        return _sign_in_required()

    session_id = request.query_params.get("plan_id", "").strip()
    if not session_id:
        return _json({"error": "plan_id is required."}, 400)

    sessions: dict[str, PlanSession] | None = getattr(request.app.state, "plan_sessions", None)
    session = sessions.get(session_id) if sessions is not None else None
    # Someone else's plan is reported as missing, not as forbidden.
    if session is None or (visitor is not None and session.owner != visitor.username):
        return _json({"error": "Planning session not found."}, 404)

    start = _resume_index(request)

    async def stream() -> AsyncIterator[str]:
        index = start
        yield "retry: 2000\n\n"
        while True:
            async with session.changed:
                if index >= len(session.history) and not session.done:
                    try:
                        await asyncio.wait_for(session.changed.wait(), timeout=15.0)
                    except asyncio.TimeoutError:
                        pass
                batch = session.history[index:]
                finished = session.done
            if not batch:
                if finished:
                    return
                yield ": keep-alive\n\n"
                continue
            for event in batch:
                index += 1
                payload = json.dumps(event.to_dict(), separators=(",", ":"))
                yield f"id: {index}\nevent: planner\ndata: {payload}\n\n"
            if finished and index >= len(session.history):
                return

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# -------------------------------------------------------------------- app

_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (
        b"content-security-policy",
        b"default-src 'self'; img-src 'self' data:; object-src 'none'; "
        b"base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    ),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"same-origin"),
)


class _SecurityHeaders:
    """Add browser security headers to every response, including static files.

    Plain ASGI rather than Starlette's BaseHTTPMiddleware, which would buffer
    the event stream.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {name.lower() for name, _ in message.get("headers", [])}
                message.setdefault("headers", []).extend(
                    header for header in _SECURITY_HEADERS if header[0] not in present
                )
            await send(message)

        await self._app(scope, receive, send_with_headers)


def _open_visitor_store() -> VisitorStore | None:
    """Open the accounts file named in settings, or None when sign-in is off."""
    settings = get_settings()
    if not settings.web_auth_enabled:
        _LOGGER.warning("web_auth_disabled", detail="anyone who can reach the app can plan trips")
        return None
    store = VisitorStore(settings.web_visitors_db)
    owner, password = settings.web_owner_username, settings.web_owner_password
    if owner and password is not None:
        store.ensure(owner, password.get_secret_value(), plans_allowed=None)
    return store


def create_app(
    *,
    plan_runner: PlanRunner | None = None,
    visitors: VisitorStore | None = None,
    demo: DemoAccess | None = None,
) -> Starlette:
    """Build the public web app.

    Args:
        plan_runner: Inject a planner (tests). The real agent network is used
            when omitted.
        visitors: Account store. With an injected planner, sign-in is required
            only when a store is passed; otherwise the store named in settings
            is opened at startup.
    """

    def install_runner(app: Starlette, run: PlanRunner, run_streaming: StreamingPlanRunner) -> None:
        app.state.plan_runner = run
        app.state.streaming_plan_runner = run_streaming

    async def injected_streaming_runner(trip: WebTripRequest, _events: AgentEventQueue) -> PlanResult:
        assert plan_runner is not None
        return await plan_runner(trip)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        if plan_runner is not None:
            try:
                yield
            finally:
                await _cancel_plan_sessions(app)
            return

        settings = get_settings()
        app.state.plan_semaphore = asyncio.Semaphore(settings.web_max_concurrent_plans)
        app.state.plan_client_limiter, app.state.plan_app_limiter = _plan_limiters()
        opened = _open_visitor_store() if visitors is None else None
        app.state.session_ttl_seconds = settings.web_session_hours * 3600
        if settings.web_demo_username.strip() and settings.web_demo_password:
            app.state.demo = DemoAccess(
                settings.web_demo_username.strip().lower(),
                settings.web_demo_password,
                settings.web_demo_limit_by_address,
            )
        if opened is not None:
            app.state.visitors = opened
        # Kept for the life of the process so simulated quotes learn from
        # what the specialists actually meter.
        sim_policies = default_policies()
        app.state.sim_policies = sim_policies
        app.state.models = {
            "orchestrator": settings.openai_orchestrator_model,
            "specialist": settings.openai_default_model,
        }
        try:
            async with AgentDiscovery() as discovery:

                async def run(trip: WebTripRequest) -> PlanResult:
                    return await _run_agent_plan(
                        trip, discovery=discovery, sim_policies=sim_policies
                    )

                async def run_streaming(
                    trip: WebTripRequest, events: AgentEventQueue
                ) -> PlanResult:
                    return await _run_agent_plan(
                        trip,
                        discovery=discovery,
                        event_queue=events,
                        sim_policies=sim_policies,
                    )

                install_runner(app, run, run_streaming)
                try:
                    yield
                finally:
                    await _cancel_plan_sessions(app)
        finally:
            if opened is not None:
                opened.close()

    routes = [
        Route("/", _homepage),
        Route("/login", _login_page, methods=["GET"]),
        Route("/login", _login, methods=["POST"]),
        Route("/logout", _logout, methods=["POST"]),
        Route("/health", _health),
        Route("/api/me", _me),
        Route("/api/login-info", _login_info),
        Route("/api/rates", _rates),
        Route("/api/plan", _plan, methods=["POST"]),
        Route("/api/plan/stream", _plan_stream, methods=["GET"]),
        Mount("/static", app=StaticFiles(directory=_STATIC), name="static"),
    ]
    app = Starlette(
        debug=False,
        routes=routes,
        lifespan=lifespan,
        middleware=[Middleware(_SecurityHeaders)],
    )
    app.state.plan_sessions = {}
    app.state.active_plans = {}
    app.state.visitors = visitors
    app.state.demo = demo
    app.state.session_ttl_seconds = 12 * 3600.0
    app.state.login_limiter = RateLimiter([Window(8, 600.0, "ten minutes")])
    if plan_runner is not None:
        app.state.plan_semaphore = asyncio.Semaphore(2)
        install_runner(app, plan_runner, injected_streaming_runner)
    return app


async def _cancel_plan_sessions(app: Starlette) -> None:
    sessions: dict[str, PlanSession] = getattr(app.state, "plan_sessions", {})
    tasks = [
        task
        for session in sessions.values()
        for task in (session.task, session.pump_task, session.cleanup_task)
        if task is not None
    ]
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    sessions.clear()


app = create_app()
