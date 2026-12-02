"""Visitor accounts for the public web app: sign-in, sessions, and plan quota.

A visitor signs in with a username and password and may plan a limited number
of trips: one by default. Accounts live in a small SQLite file so the quota
survives a restart. Manage them from the command line:

    python -m web.visitors add ada                 # one plan, password generated
    python -m web.visitors add ada --password s3cret --plans 3
    python -m web.visitors add me --unlimited      # for the site owner
    python -m web.visitors list
    python -m web.visitors reset ada               # give ada their plans back
    python -m web.visitors remove ada

Passwords are stored as salted scrypt hashes. Sessions are random tokens held
in a cookie; only their SHA-256 is stored, so the file never contains anything
that signs a visitor in.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import re
import secrets
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

_USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{1,31}")
_MIN_PASSWORD_LENGTH = 6
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS visitors (
    username      TEXT PRIMARY KEY,
    salt          BLOB NOT NULL,
    password_hash BLOB NOT NULL,
    plans_allowed INTEGER,            -- NULL means unlimited
    plans_used    INTEGER NOT NULL DEFAULT 0,
    last_result   TEXT,               -- JSON of the visitor's last finished plan
    created_at    REAL NOT NULL,
    address       TEXT                -- guests only: where they signed in from
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash BLOB PRIMARY KEY,
    username   TEXT NOT NULL REFERENCES visitors(username) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
"""


_VISITOR_COLUMNS = (
    "v.username, v.plans_allowed,"
    # A guest is one visitor on one device. A plan used by another guest at
    # the same network address counts too, so clearing cookies or opening a
    # private window does not buy a second plan.
    " MAX(v.plans_used, COALESCE((SELECT MAX(o.plans_used) FROM visitors o"
    " WHERE o.address = v.address AND o.username != v.username), 0))"
)
GUEST_PREFIX = "guest-"


class VisitorError(ValueError):
    """An account could not be created or changed; the message says why."""


@dataclass(frozen=True)
class Visitor:
    username: str
    plans_allowed: int | None  # None: unlimited
    plans_used: int

    @property
    def plans_left(self) -> int | None:
        """Plans this visitor may still start; None when unlimited."""
        if self.plans_allowed is None:
            return None
        return max(0, self.plans_allowed - self.plans_used)


def normalize_username(raw: str) -> str:
    return raw.strip().lower()


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)


def _hash_token(token: str) -> bytes:
    return hashlib.sha256(token.encode("ascii", "ignore")).digest()


class VisitorStore:
    """SQLite-backed accounts and sessions. Safe to call from any thread."""

    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(visitors)")}
        if "address" not in columns:  # accounts files made before guests existed
            self._db.execute("ALTER TABLE visitors ADD COLUMN address TEXT")
        self._lock = threading.Lock()
        self._clock = clock
        # Hashed against when the username is unknown, so a wrong username
        # takes as long to reject as a wrong password.
        self._decoy_salt = secrets.token_bytes(16)
        self._decoy_hash = _hash_password(secrets.token_urlsafe(16), self._decoy_salt)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------ accounts

    def guest(self, device_token: str, *, address: str | None, plans_allowed: int = 1) -> Visitor:
        """The guest account for one device, created on first use.

        Everyone who signs in with the public demo credentials gets their own
        guest account, found again through a cookie on their device.
        `address` ties guests on one network together for the plan limit;
        pass None to limit by device only.
        """
        name = GUEST_PREFIX + hashlib.sha256(device_token.encode("utf-8", "ignore")).hexdigest()[:16]
        existing = self.get(name)
        if existing is not None:
            return existing
        try:
            self.add(name, secrets.token_urlsafe(24), plans_allowed=plans_allowed)
        except VisitorError:
            pass  # two requests from one device raced; the row exists now
        with self._lock:
            self._db.execute("UPDATE visitors SET address = ? WHERE username = ?", (address, name))
        visitor = self.get(name)
        assert visitor is not None
        return visitor

    def add(self, username: str, password: str, *, plans_allowed: int | None = 1) -> Visitor:
        """Create an account. `plans_allowed=None` means unlimited."""
        name = self._valid_name(username)
        self._valid_password(password)
        if plans_allowed is not None and plans_allowed < 0:
            raise VisitorError("plans_allowed must be 0 or more")
        salt = secrets.token_bytes(16)
        try:
            with self._lock:
                self._db.execute(
                    "INSERT INTO visitors (username, salt, password_hash, plans_allowed, created_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (name, salt, _hash_password(password, salt), plans_allowed, self._clock()),
                )
        except sqlite3.IntegrityError:
            raise VisitorError(f"an account named {name!r} already exists") from None
        return Visitor(name, plans_allowed, 0)

    def ensure(self, username: str, password: str, *, plans_allowed: int | None) -> Visitor:
        """Create the account, or update its password and allowance if it exists."""
        name = self._valid_name(username)
        if self.get(name) is None:
            return self.add(name, password, plans_allowed=plans_allowed)
        self._valid_password(password)
        salt = secrets.token_bytes(16)
        with self._lock:
            self._db.execute(
                "UPDATE visitors SET salt = ?, password_hash = ?, plans_allowed = ? WHERE username = ?",
                (salt, _hash_password(password, salt), plans_allowed, name),
            )
        visitor = self.get(name)
        assert visitor is not None
        return visitor

    def remove(self, username: str) -> bool:
        with self._lock:
            cursor = self._db.execute(
                "DELETE FROM visitors WHERE username = ?", (normalize_username(username),)
            )
        return cursor.rowcount > 0

    def reset(self, username: str) -> bool:
        """Give a visitor their plans back and clear their stored result."""
        with self._lock:
            cursor = self._db.execute(
                "UPDATE visitors SET plans_used = 0, last_result = NULL WHERE username = ?",
                (normalize_username(username),),
            )
        return cursor.rowcount > 0

    def get(self, username: str) -> Visitor | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT {_VISITOR_COLUMNS} FROM visitors v WHERE v.username = ?",
                (normalize_username(username),),
            ).fetchone()
        return Visitor(*row) if row else None

    def list(self) -> list[Visitor]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_VISITOR_COLUMNS} FROM visitors v ORDER BY v.username"
            ).fetchall()
        return [Visitor(*row) for row in rows]

    def verify(self, username: str, password: str) -> Visitor | None:
        """Return the visitor when the password matches, else None."""
        name = normalize_username(username)
        with self._lock:
            row = self._db.execute(
                "SELECT salt, password_hash FROM visitors WHERE username = ?", (name,)
            ).fetchone()
        salt, expected = row if row else (self._decoy_salt, self._decoy_hash)
        matches = hmac.compare_digest(_hash_password(password, salt), expected)
        return self.get(name) if row and matches else None

    # ------------------------------------------------------------ sessions

    def create_session(self, username: str, *, ttl_seconds: float) -> str:
        """Start a session and return the token to put in the cookie."""
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            self._db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            self._db.execute(
                "INSERT INTO sessions (token_hash, username, expires_at) VALUES (?, ?, ?)",
                (_hash_token(token), normalize_username(username), now + ttl_seconds),
            )
        return token

    def session_visitor(self, token: str | None) -> Visitor | None:
        """The visitor a session token belongs to, if it is still valid."""
        if not token:
            return None
        with self._lock:
            row = self._db.execute(
                f"SELECT {_VISITOR_COLUMNS} FROM sessions s"
                " JOIN visitors v ON v.username = s.username"
                " WHERE s.token_hash = ? AND s.expires_at > ?",
                (_hash_token(token), self._clock()),
            ).fetchone()
        return Visitor(*row) if row else None

    def end_session(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._db.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))

    # --------------------------------------------------------------- quota

    def begin_plan(self, username: str) -> bool:
        """Take one plan from the visitor's allowance. False when none is left.

        One statement, so two requests racing for the last plan cannot both
        get it.
        """
        with self._lock:
            cursor = self._db.execute(
                "UPDATE visitors SET plans_used = plans_used + 1 WHERE username = ?"
                " AND (plans_allowed IS NULL OR plans_used < plans_allowed)"
                " AND NOT EXISTS (SELECT 1 FROM visitors o WHERE o.address = visitors.address"
                " AND o.username != visitors.username AND o.plans_used > 0)",
                (normalize_username(username),),
            )
        return cursor.rowcount > 0

    def refund_plan(self, username: str) -> None:
        """Give back a plan that failed, so a failure does not use the visit."""
        with self._lock:
            self._db.execute(
                "UPDATE visitors SET plans_used = MAX(0, plans_used - 1) WHERE username = ?",
                (normalize_username(username),),
            )

    def save_result(self, username: str, result_json: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE visitors SET last_result = ? WHERE username = ?",
                (result_json, normalize_username(username)),
            )

    def last_result(self, username: str) -> str | None:
        with self._lock:
            row = self._db.execute(
                "SELECT last_result FROM visitors WHERE username = ?",
                (normalize_username(username),),
            ).fetchone()
        return row[0] if row else None

    # ---------------------------------------------------------- validation

    @staticmethod
    def _valid_name(username: str) -> str:
        name = normalize_username(username)
        if not _USERNAME.fullmatch(name):
            raise VisitorError(
                "username must be 2-32 characters: letters, digits, dot, dash or underscore"
            )
        return name

    @staticmethod
    def _valid_password(password: str) -> None:
        if len(password) < _MIN_PASSWORD_LENGTH:
            raise VisitorError(f"password must be at least {_MIN_PASSWORD_LENGTH} characters")


# --------------------------------------------------------------------- CLI


def _allowance(visitor: Visitor) -> str:
    if visitor.plans_allowed is None:
        return f"unlimited ({visitor.plans_used} used)"
    return f"{visitor.plans_used} of {visitor.plans_allowed} used"


def main(argv: Sequence[str] | None = None, *, db_path: str | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m web.visitors", description=__doc__.split("\n")[0])
    parser.add_argument("--db", default=db_path, help="accounts file (default: WEB_VISITORS_DB)")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="create an account")
    add.add_argument("username")
    add.add_argument("--password", help="generated and printed when omitted")
    add.add_argument("--plans", type=int, default=1, help="trips the visitor may plan (default 1)")
    add.add_argument("--unlimited", action="store_true", help="no limit, for the site owner")
    commands.add_parser("list", help="show every account and its usage")
    for name, text in (("reset", "give a visitor their plans back"), ("remove", "delete an account")):
        commands.add_parser(name, help=text).add_argument("username")
    args = parser.parse_args(argv)

    path = args.db
    if path is None:
        from shared.config import get_settings

        path = get_settings().web_visitors_db
    store = VisitorStore(path)
    try:
        if args.command == "add":
            password = args.password or secrets.token_urlsafe(9)
            try:
                visitor = store.add(
                    args.username, password, plans_allowed=None if args.unlimited else args.plans
                )
            except VisitorError as error:
                print(f"Could not add the account: {error}", file=sys.stderr)
                return 1
            print(f"username: {visitor.username}")
            print(f"password: {password}")
            print(f"plans:    {'unlimited' if visitor.plans_allowed is None else visitor.plans_allowed}")
        elif args.command == "list":
            visitors = store.list()
            if not visitors:
                print("No accounts yet. Add one with: python -m web.visitors add <username>")
            for visitor in visitors:
                print(f"{visitor.username:<32} {_allowance(visitor)}")
        else:
            action = store.reset if args.command == "reset" else store.remove
            if not action(args.username):
                print(f"No account named {args.username!r}.", file=sys.stderr)
                return 1
            print(f"{args.command}: {normalize_username(args.username)}")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
