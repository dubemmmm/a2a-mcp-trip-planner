"""Visitor accounts: sign-in, sessions, the one-plan allowance, resumable streams."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from shared.agent_events import AgentEventQueue, emit_agent_event
from shared.agent_runner import AgentTaskError
from web.app import SESSION_COOKIE, create_app
from web.models import PlanResult, WebTripRequest
from web.visitors import VisitorError, VisitorStore, main

from ._sample import sample_trip_plan
from .test_app import _payload

LIVE = {"Prefer": "respond-async"}


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path: Path, clock: Clock) -> VisitorStore:
    visitors = VisitorStore(tmp_path / "visitors.db", clock=clock)
    visitors.add("ada", "lovelace1")
    return visitors


# ---------- the store ----------


def test_password_must_match_and_usernames_ignore_case(store: VisitorStore) -> None:
    assert store.verify("Ada ", "lovelace1") is not None
    assert store.verify("ada", "wrong-password") is None
    assert store.verify("nobody", "lovelace1") is None


def test_passwords_are_not_stored_in_the_clear(tmp_path: Path, store: VisitorStore) -> None:
    token = store.create_session("ada", ttl_seconds=60)
    raw = (tmp_path / "visitors.db").read_bytes()
    assert b"lovelace1" not in raw
    assert token.encode() not in raw


@pytest.mark.parametrize(
    ("username", "password"), [("ada", "another-pass"), ("a", "long-enough"), ("bob", "short")]
)
def test_bad_accounts_are_refused(store: VisitorStore, username: str, password: str) -> None:
    with pytest.raises(VisitorError):
        store.add(username, password)


def test_a_visitor_gets_one_plan_and_a_refund_gives_it_back(store: VisitorStore) -> None:
    assert store.begin_plan("ada") is True
    assert store.begin_plan("ada") is False
    store.refund_plan("ada")
    visitor = store.get("ada")
    assert visitor is not None and visitor.plans_left == 1
    assert store.begin_plan("ada") is True


def test_unlimited_accounts_are_never_refused(store: VisitorStore) -> None:
    store.add("owner", "owner-pass", plans_allowed=None)
    assert all(store.begin_plan("owner") for _ in range(5))
    owner = store.get("owner")
    assert owner is not None and owner.plans_left is None


def test_sessions_expire_and_can_be_ended(store: VisitorStore, clock: Clock) -> None:
    first = store.create_session("ada", ttl_seconds=60)
    second = store.create_session("ada", ttl_seconds=600)
    assert store.session_visitor(first) is not None
    assert store.session_visitor("not-a-token") is None
    clock.now += 61
    assert store.session_visitor(first) is None
    store.end_session(second)
    assert store.session_visitor(second) is None


def test_ensure_updates_the_password_and_reset_restores_plans(store: VisitorStore) -> None:
    store.begin_plan("ada")
    store.save_result("ada", "{}")
    store.ensure("ada", "new-password", plans_allowed=None)
    assert store.verify("ada", "lovelace1") is None
    assert store.verify("ada", "new-password") is not None
    assert store.reset("ada") is True
    assert store.last_result("ada") is None
    assert store.remove("ada") is True and store.get("ada") is None


def test_command_line_adds_and_lists_accounts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "cli.db")
    assert main(["add", "Grace", "--password", "hopper-1"], db_path=db) == 0
    assert main(["add", "grace", "--password", "hopper-1"], db_path=db) == 1
    assert main(["list"], db_path=db) == 0
    assert main(["remove", "nobody"], db_path=db) == 1
    output = capsys.readouterr()
    assert "grace" in output.out and "0 of 1 used" in output.out
    assert "already exists" in output.err
    assert VisitorStore(db).verify("grace", "hopper-1") is not None


# ---------- the web app ----------


async def _fake_plan(_trip: WebTripRequest) -> PlanResult:
    return PlanResult(plan=sample_trip_plan(), duration_seconds=1.0)


async def _failing_plan(_trip: WebTripRequest) -> PlanResult:
    raise AgentTaskError("agents are down")


def _client(app: object) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")  # type: ignore[arg-type]


@pytest.fixture
async def signed_in(store: VisitorStore) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(plan_runner=_fake_plan, visitors=store)
    async with _client(app) as client:
        response = await client.post("/login", json={"username": "ada", "password": "lovelace1"})
        assert response.status_code == 200
        client.app = app  # type: ignore[attr-defined]
        yield client


async def test_signed_out_visitors_are_sent_to_sign_in(store: VisitorStore) -> None:
    async with _client(create_app(plan_runner=_fake_plan, visitors=store)) as client:
        home = await client.get("/")
        login_page = await client.get("/login")
        me = await client.get("/api/me")
        plan = await client.post("/api/plan", json=_payload())
        stream = await client.get("/api/plan/stream?plan_id=x")

    assert home.status_code == 303 and home.headers["location"] == "/login"
    assert login_page.status_code == 200 and 'id="login-form"' in login_page.text
    assert me.status_code == plan.status_code == stream.status_code == 401
    assert store.get("ada").plans_used == 0  # type: ignore[union-attr]


async def test_wrong_credentials_get_one_message_and_no_cookie(store: VisitorStore) -> None:
    async with _client(create_app(plan_runner=_fake_plan, visitors=store)) as client:
        wrong = await client.post("/login", json={"username": "ada", "password": "nope-nope"})
        unknown = await client.post("/login", json={"username": "eve", "password": "nope-nope"})
        empty = await client.post("/login", json={"username": "ada"})
        junk = await client.post("/login", content="not json")

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert empty.status_code == junk.status_code == 400
    assert SESSION_COOKIE not in wrong.cookies


async def test_repeated_sign_in_attempts_are_throttled(store: VisitorStore) -> None:
    async with _client(create_app(plan_runner=_fake_plan, visitors=store)) as client:
        for _ in range(8):
            await client.post("/login", json={"username": "ada", "password": "nope-nope"})
        blocked = await client.post("/login", json={"username": "ada", "password": "lovelace1"})

    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers


async def test_session_cookie_is_http_only(store: VisitorStore) -> None:
    async with _client(create_app(plan_runner=_fake_plan, visitors=store)) as client:
        response = await client.post("/login", json={"username": "ada", "password": "lovelace1"})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie


async def test_a_visitor_can_plan_once_and_keeps_the_itinerary(
    signed_in: httpx.AsyncClient,
) -> None:
    before = (await signed_in.get("/api/me")).json()
    first = await signed_in.post("/api/plan", json=_payload())
    second = await signed_in.post("/api/plan", json=_payload())
    after = (await signed_in.get("/api/me")).json()

    assert before["username"] == "ada" and before["plans_left"] == 1
    assert before["last_result"] is None
    assert first.status_code == 200
    assert second.status_code == 403
    assert "used your one plan" in second.json()["error"]
    assert after["plans_left"] == 0
    assert after["last_result"]["plan"]["title"] == "Lisbon food and history escape"


async def test_invalid_requests_do_not_use_the_plan(signed_in: httpx.AsyncClient) -> None:
    bad = _payload()
    bad["interests"] = []
    assert (await signed_in.post("/api/plan", json=bad)).status_code == 422
    assert (await signed_in.get("/api/me")).json()["plans_left"] == 1


async def test_a_failed_plan_is_given_back(store: VisitorStore) -> None:
    app = create_app(plan_runner=_failing_plan, visitors=store)
    async with _client(app) as client:
        await client.post("/login", json={"username": "ada", "password": "lovelace1"})
        failed = await client.post("/api/plan", json=_payload())
        accepted = await client.post("/api/plan", json=_payload(), headers=LIVE)
        stream = await client.get(accepted.json()["stream_url"])
        me = (await client.get("/api/me")).json()

    assert failed.status_code == 502
    assert accepted.status_code == 202
    assert '"kind":"plan.failed"' in stream.text and '"plan_refunded":true' in stream.text
    assert me["plans_left"] == 1 and me["active_plan"] is None


async def test_signing_out_ends_the_session(signed_in: httpx.AsyncClient) -> None:
    assert (await signed_in.post("/logout")).status_code == 200
    assert (await signed_in.get("/api/me")).status_code == 401


async def test_live_plan_can_be_replayed_resumed_and_is_private(
    signed_in: httpx.AsyncClient, store: VisitorStore
) -> None:
    release = asyncio.Event()

    async def live_plan(_trip: WebTripRequest, events: AgentEventQueue) -> PlanResult:
        emit_agent_event(events, kind="agent.status", agent="travel", status="working", message="w")
        await release.wait()
        return await _fake_plan(_trip)

    app = signed_in.app  # type: ignore[attr-defined]
    app.state.streaming_plan_runner = live_plan
    accepted = await signed_in.post("/api/plan", json=_payload(), headers=LIVE)
    await asyncio.sleep(0.05)
    running = (await signed_in.get("/api/me")).json()
    duplicate = await signed_in.post("/api/plan", json=_payload(), headers=LIVE)

    store.add("eve", "eavesdrop")
    async with _client(app) as other:
        await other.post("/login", json={"username": "eve", "password": "eavesdrop"})
        spied = await other.get(accepted.json()["stream_url"])

    release.set()
    url = accepted.json()["stream_url"]
    full = await signed_in.get(url)
    again = await signed_in.get(url)
    resumed = await signed_in.get(url, headers={"Last-Event-ID": "2"})

    assert accepted.status_code == 202
    assert running["active_plan"]["stream_url"] == url and running["plans_left"] == 0
    assert duplicate.status_code == 409 and duplicate.json()["stream_url"] == url
    assert spied.status_code == 404
    assert full.text == again.text
    assert full.text.count("event: planner") == 3
    assert "id: 1\n" in full.text and '"kind":"plan.completed"' in full.text
    assert resumed.text.count("event: planner") == 1 and "id: 3\n" in resumed.text
    assert (await signed_in.get("/api/me")).json()["active_plan"] is None


async def test_every_response_carries_security_headers(signed_in: httpx.AsyncClient) -> None:
    for path in ("/", "/static/app.js", "/api/me"):
        headers = (await signed_in.get(path)).headers
        assert "default-src 'self'" in headers["content-security-policy"]
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"


async def test_without_a_store_the_app_is_open() -> None:
    async with _client(create_app(plan_runner=_fake_plan)) as client:
        me = (await client.get("/api/me")).json()
        login_page = await client.get("/login")
    assert me["auth_enabled"] is False and me["plans_left"] is None
    assert login_page.status_code == 303 and login_page.headers["location"] == "/"


# ---------- the public guest sign-in ----------

GUEST = {"username": "guest", "password": "atlas-demo"}


def _guest_app(store: VisitorStore, *, by_address: bool = True) -> object:
    from web.app import DemoAccess

    return create_app(
        plan_runner=_fake_plan,
        visitors=store,
        demo=DemoAccess("guest", "atlas-demo", limit_by_address=by_address),
    )


async def test_sign_in_page_is_told_the_guest_credentials(store: VisitorStore) -> None:
    async with _client(_guest_app(store)) as client:
        shown = (await client.get("/api/login-info")).json()
    async with _client(create_app(plan_runner=_fake_plan, visitors=store)) as client:
        hidden = (await client.get("/api/login-info")).json()
    assert shown == {"demo": GUEST}
    assert hidden == {"demo": None}


async def test_guest_gets_one_plan_and_signing_in_again_does_not_reset_it(
    store: VisitorStore,
) -> None:
    async with _client(_guest_app(store)) as client:
        assert (await client.post("/login", json=GUEST)).status_code == 200
        me = (await client.get("/api/me")).json()
        first = await client.post("/api/plan", json=_payload())
        await client.post("/logout")
        await client.post("/login", json=GUEST)  # same device cookie
        again = await client.post("/api/plan", json=_payload())
        kept = (await client.get("/api/me")).json()

    assert me["username"] == "guest" and me["plans_left"] == 1
    assert first.status_code == 200
    assert again.status_code == 403
    assert kept["plans_left"] == 0 and kept["last_result"] is not None


async def test_clearing_cookies_does_not_buy_a_second_plan(store: VisitorStore) -> None:
    app = _guest_app(store)
    async with _client(app) as client:
        await client.post("/login", json=GUEST)
        assert (await client.post("/api/plan", json=_payload())).status_code == 200
    async with _client(app) as fresh:  # no cookies, same address
        await fresh.post("/login", json=GUEST)
        me = (await fresh.get("/api/me")).json()
        refused = await fresh.post("/api/plan", json=_payload())

    assert me["plans_left"] == 0
    assert me["last_result"] is None  # the other guest's itinerary is not shown
    assert refused.status_code == 403
    assert "device and network" in refused.json()["error"]


async def test_guests_are_separate_when_not_limited_by_address(store: VisitorStore) -> None:
    app = _guest_app(store, by_address=False)
    statuses = []
    for _ in range(2):
        async with _client(app) as client:
            await client.post("/login", json=GUEST)
            statuses.append((await client.post("/api/plan", json=_payload())).status_code)
    assert statuses == [200, 200]


async def test_named_accounts_still_work_beside_the_guest_sign_in(store: VisitorStore) -> None:
    async with _client(_guest_app(store)) as client:
        named = await client.post("/login", json={"username": "ada", "password": "lovelace1"})
        wrong = await client.post("/login", json={"username": "guest", "password": "nope-nope"})
    assert named.json() == {"username": "ada"}
    assert wrong.status_code == 401


def test_older_accounts_files_gain_the_address_column(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE visitors (username TEXT PRIMARY KEY, salt BLOB NOT NULL,"
        " password_hash BLOB NOT NULL, plans_allowed INTEGER,"
        " plans_used INTEGER NOT NULL DEFAULT 0, last_result TEXT, created_at REAL NOT NULL)"
    )
    db.commit()
    db.close()
    upgraded = VisitorStore(path)
    assert upgraded.guest("device-1", address="10.0.0.1").plans_left == 1
