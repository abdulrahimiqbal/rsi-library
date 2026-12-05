"""Durable jobs, self-serve workspaces, Stripe payment credits, and metered spend ledger."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

MAX_CALLS = 10_000
MAX_COST_MICROUSD = 10**12
MAX_SECONDS = 86_400
MAX_ACTIVE_JOBS = 10
HOSTED_OWNER_ID = "ws_" + hashlib.sha256(b"rsi-gateway-hosted-owner-v1").hexdigest()[:32]
_EMAIL = re.compile(r"[^@\s]{1,64}@[^@\s]{1,189}\.[A-Za-z]{2,63}")


class StoreError(RuntimeError):
    """A store operation could not be completed."""


class Conflict(StoreError):
    """A request conflicts with already recorded state."""


class InvalidInput(StoreError, ValueError):
    """Caller-supplied data was rejected; the API reports it as a bad request."""


class BudgetExceeded(StoreError):
    """A job or workspace hit its call, spend, or time limit."""


class Cancelled(StoreError):
    """Cancellation was requested for a running job."""


class LeaseLost(StoreError):
    """The worker no longer owns the job."""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT,
    email_hash TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS workspace_limits (
    workspace_id TEXT PRIMARY KEY REFERENCES workspaces (id),
    spend_limit_microusd INTEGER NOT NULL CHECK (spend_limit_microusd >= 0)
);
CREATE TABLE IF NOT EXISTS workspace_keys (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces (id),
    role TEXT NOT NULL CHECK (role IN ('read', 'write')),
    token_hash TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL,
    revoked_at REAL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces (id),
    share_id TEXT,
    canvas_id TEXT,
    parent_job_id TEXT,
    parent_trial_id INTEGER,
    steering_queue TEXT,
    idempotency_key TEXT,
    request TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN (
        'queued', 'running', 'cancel_requested', 'cancelled', 'succeeded', 'failed'
    )),
    result TEXT,
    error TEXT,
    progress TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    started_at REAL,
    deadline_at REAL,
    lease_token TEXT,
    lease_until REAL,
    max_calls INTEGER NOT NULL,
    max_cost_microusd INTEGER NOT NULL,
    max_seconds INTEGER NOT NULL,
    UNIQUE (workspace_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (state, created_at);
CREATE INDEX IF NOT EXISTS jobs_workspace ON jobs (workspace_id, created_at);
CREATE INDEX IF NOT EXISTS jobs_canvas ON jobs (workspace_id, canvas_id, created_at);
CREATE INDEX IF NOT EXISTS jobs_active_workspace ON jobs (workspace_id)
    WHERE state IN ('queued', 'running', 'cancel_requested');
CREATE INDEX IF NOT EXISTS jobs_lease ON jobs (state, lease_until);
CREATE INDEX IF NOT EXISTS jobs_deadline ON jobs (state, deadline_at);
CREATE TABLE IF NOT EXISTS dispatches (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs (id),
    stage TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('reserved', 'settled', 'uncertain')),
    max_cost_microusd INTEGER NOT NULL,
    cost_microusd INTEGER,
    provider_cost_microusd INTEGER DEFAULT 0,
    created_at REAL NOT NULL,
    settled_at REAL
);
CREATE INDEX IF NOT EXISTS dispatches_job ON dispatches (job_id, created_at);
CREATE TABLE IF NOT EXISTS direct_charges (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces (id),
    kind TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('reserved', 'settled', 'uncertain')),
    max_cost_microusd INTEGER NOT NULL,
    cost_microusd INTEGER,
    provider_cost_microusd INTEGER DEFAULT 0,
    created_at REAL NOT NULL,
    settled_at REAL
);
CREATE INDEX IF NOT EXISTS direct_charges_workspace ON direct_charges (workspace_id, created_at);
CREATE TABLE IF NOT EXISTS payments (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces (id),
    stripe_session_id TEXT NOT NULL UNIQUE,
    pack_id TEXT NOT NULL,
    amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
    credit_microusd INTEGER NOT NULL CHECK (credit_microusd >= 0),
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS payments_workspace ON payments (workspace_id, created_at);
CREATE TABLE IF NOT EXISTS workers (
    id TEXT PRIMARY KEY,
    last_seen REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS playbooks (
    id TEXT PRIMARY KEY,
    loop TEXT NOT NULL,
    gpu_tier TEXT NOT NULL DEFAULT 'ANY',
    kind TEXT NOT NULL CHECK (kind IN ('strategy', 'trap')),
    signature TEXT NOT NULL DEFAULT 'general',
    title TEXT NOT NULL,
    pattern TEXT NOT NULL,
    hyperparams TEXT NOT NULL DEFAULT '{}',
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    total_gain REAL NOT NULL DEFAULT 0.0,
    total_gpu_seconds REAL NOT NULL DEFAULT 0.0,
    origin TEXT NOT NULL DEFAULT 'verified_run',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (loop, kind, signature, title)
);
CREATE INDEX IF NOT EXISTS playbooks_lookup ON playbooks (loop, kind, wins DESC);
CREATE TABLE IF NOT EXISTS meta_trajectories (
    id TEXT PRIMARY KEY,
    loop TEXT NOT NULL,
    gpu_tier TEXT NOT NULL,
    signature TEXT NOT NULL,
    input_context TEXT NOT NULL,
    winning_action TEXT NOT NULL,
    rejected_action TEXT,
    normalized_gain REAL NOT NULL,
    gpu_seconds REAL NOT NULL DEFAULT 0.0,
    used_in_generation INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS meta_traj_pending ON meta_trajectories (used_in_generation, created_at DESC);
CREATE TABLE IF NOT EXISTS hyperparam_bandits (
    arm_id TEXT PRIMARY KEY,
    loop TEXT NOT NULL,
    gpu_tier TEXT NOT NULL,
    arm_type TEXT NOT NULL CHECK (arm_type IN ('hyperparams', 'proposer')),
    arm_payload TEXT NOT NULL,
    trials INTEGER NOT NULL DEFAULT 0,
    wins INTEGER NOT NULL DEFAULT 0,
    total_gain REAL NOT NULL DEFAULT 0.0,
    total_gain_per_dollar REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS hyperparam_bandits_loop ON hyperparam_bandits (loop, arm_type, gpu_tier);
CREATE TABLE IF NOT EXISTS platform_generations (
    generation INTEGER PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'rejected')),
    base_model TEXT NOT NULL,
    proposer_checkpoint_id TEXT,
    trajectories_trained INTEGER NOT NULL DEFAULT 0,
    benchmark_baseline REAL NOT NULL DEFAULT 0.0,
    benchmark_candidate REAL NOT NULL DEFAULT 0.0,
    benchmark_details TEXT NOT NULL DEFAULT '{}',
    gpu_name TEXT,
    gpu_seconds REAL NOT NULL DEFAULT 0.0,
    notes TEXT,
    created_at REAL NOT NULL
);
"""

_JOB_USAGE_SQL = """
COUNT(d.id) AS calls,
COALESCE(SUM(d.cost_microusd), 0) AS spent_microusd,
COALESCE(SUM(CASE WHEN d.state = 'reserved' THEN d.max_cost_microusd ELSE 0 END), 0)
    AS reserved_microusd,
COALESCE(SUM(CASE WHEN d.state = 'uncertain' THEN d.max_cost_microusd ELSE 0 END), 0)
    AS uncertain_microusd
"""

_TERMINAL = {"succeeded", "failed", "cancelled"}


def _id(prefix: str) -> str:
    return prefix + "_" + secrets.token_hex(16)


def _json(value: object) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise StoreError("Expected a JSON document.") from exc


def _submission_payload(request: dict) -> str:
    if not isinstance(request, dict):
        raise StoreError("The job request must be a JSON object.")
    return _json({key: value for key, value in request.items() if key != "_routing"})


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise StoreError(f"{name} must be an integer from {minimum} to {maximum}.")
    return value


def _label(value: object, name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise StoreError(f"{name} must contain 1 to {maximum} characters.")
    return value


def _lease_seconds(value: int) -> int:
    return _integer(value, "Lease duration", 1, MAX_SECONDS)


def _committed(usage: dict) -> int:
    return sum(usage[key] for key in ("spent_microusd", "reserved_microusd", "uncertain_microusd"))


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}


def _migrate(connection: sqlite3.Connection) -> None:
    """Safely upgrade existing Railway databases without losing existing rows."""
    ws_cols = _table_columns(connection, "workspaces")
    if "email" not in ws_cols:
        connection.execute("ALTER TABLE workspaces ADD COLUMN email TEXT")
    if "email_hash" not in ws_cols:
        connection.execute("ALTER TABLE workspaces ADD COLUMN email_hash TEXT")
    connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS workspaces_email_hash ON workspaces (email_hash) WHERE email_hash IS NOT NULL")

    job_cols = _table_columns(connection, "jobs")
    if "share_id" not in job_cols:
        connection.execute("ALTER TABLE jobs ADD COLUMN share_id TEXT")
    if "canvas_id" not in job_cols:
        connection.execute("ALTER TABLE jobs ADD COLUMN canvas_id TEXT")
    if "parent_job_id" not in job_cols:
        connection.execute("ALTER TABLE jobs ADD COLUMN parent_job_id TEXT")
    if "parent_trial_id" not in job_cols:
        connection.execute("ALTER TABLE jobs ADD COLUMN parent_trial_id INTEGER")
    if "steering_queue" not in job_cols:
        connection.execute("ALTER TABLE jobs ADD COLUMN steering_queue TEXT")
    connection.execute("UPDATE jobs SET canvas_id = id WHERE canvas_id IS NULL")
    connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS jobs_share_id ON jobs (share_id) WHERE share_id IS NOT NULL")
    connection.execute("CREATE INDEX IF NOT EXISTS jobs_canvas ON jobs (workspace_id, canvas_id, created_at)")

    disp_cols = _table_columns(connection, "dispatches")
    if "provider_cost_microusd" not in disp_cols:
        connection.execute("ALTER TABLE dispatches ADD COLUMN provider_cost_microusd INTEGER DEFAULT 0")


class Store:
    """Keep every job transition, payment credit, and usage charge atomic in SQLite."""

    def __init__(
        self, path: str | os.PathLike[str], *, clock: Callable[[], float] = time.time,
        site_spend_limit_microusd: int | None = None,
    ):
        self.path = Path(path).absolute()
        self._now = clock
        if site_spend_limit_microusd is not None:
            _integer(site_spend_limit_microusd, "Site spend limit", 0, MAX_COST_MICROUSD)
        self.site_spend_limit_microusd = site_spend_limit_microusd
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "\nCOMMIT;")
            connection.execute("BEGIN IMMEDIATE")
            _migrate(connection)
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    @contextmanager
    def _transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def create_workspace(self, name: str, spend_limit_microusd: int = 0, *, email: str | None = None) -> str:
        workspace_id = _id("ws")
        name = _label(name, "Workspace name", 128).strip()
        _integer(spend_limit_microusd, "Workspace spend limit", 0, MAX_COST_MICROUSD)
        clean_email: str | None = None
        email_hash: str | None = None
        if email is not None and email.strip():
            candidate = email.strip().lower()
            if len(candidate) > 254 or not _EMAIL.fullmatch(candidate):
                raise InvalidInput("Enter a valid email address.")
            clean_email = candidate
            email_hash = hashlib.sha256(candidate.encode("utf-8")).hexdigest()
        with self._transaction() as connection:
            if email_hash is not None:
                exists = connection.execute("SELECT 1 FROM workspaces WHERE email_hash = ?", (email_hash,)).fetchone()
                if exists is not None:
                    raise Conflict("An account with this email already exists. Use your existing API key.")
            connection.execute(
                "INSERT INTO workspaces (id, name, email, email_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (workspace_id, name, clean_email, email_hash, self._now()),
            )
            connection.execute(
                "INSERT INTO workspace_limits (workspace_id, spend_limit_microusd) VALUES (?, ?)",
                (workspace_id, spend_limit_microusd),
            )
        return workspace_id

    def signup_workspace(
        self, *, email: str | None = None, name: str | None = None, free_trial_microusd: int = 500_000,
    ) -> dict:
        """Self-serve instant workspace + write API key with free trial credits."""
        _integer(free_trial_microusd, "Free trial credit", 0, MAX_COST_MICROUSD)
        clean_email: str | None = None
        email_hash: str | None = None
        if email is not None and email != "":
            if not isinstance(email, str) or len(email.strip()) > 254 or not _EMAIL.fullmatch(email.strip()):
                raise InvalidInput("Enter a valid email address.")
            clean_email = email.strip().lower()
            email_hash = hashlib.sha256(clean_email.encode("utf-8")).hexdigest()
        if name is not None and name != "":
            if not isinstance(name, str) or len(name.strip()) > 120:
                raise InvalidInput("Keep workspace name to 120 characters or fewer.")
            label = name.strip()
        else:
            label = clean_email[:120] if clean_email else "Quickstart workspace"

        workspace_id = _id("ws")
        key_id = _id("key")
        token = "rsi_" + secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        now = self._now()
        with self._transaction() as connection:
            if email_hash is not None:
                exists = connection.execute("SELECT 1 FROM workspaces WHERE email_hash = ?", (email_hash,)).fetchone()
                if exists is not None:
                    raise Conflict("An account with this email already exists. Use your existing API key.")
            connection.execute(
                "INSERT INTO workspaces (id, name, email, email_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (workspace_id, label, clean_email, email_hash, now),
            )
            connection.execute(
                "INSERT INTO workspace_limits (workspace_id, spend_limit_microusd) VALUES (?, ?)",
                (workspace_id, free_trial_microusd),
            )
            connection.execute(
                "INSERT INTO workspace_keys (id, workspace_id, role, token_hash, created_at) VALUES (?, ?, 'write', ?, ?)",
                (key_id, workspace_id, digest, now),
            )
            usage = self._workspace_usage(connection, workspace_id)
        return {
            "workspace_id": workspace_id,
            "name": label,
            "email": clean_email,
            "key": {"id": key_id, "token": token},
            "api_key": token,
            "usage": usage,
        }

    def workspace_info(self, workspace_id: str) -> dict | None:
        with self._transaction(write=False) as connection:
            row = connection.execute(
                "SELECT id, name, email, created_at FROM workspaces WHERE id = ?", (workspace_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def set_spend_limit(self, workspace_id: str, limit: int) -> int:
        _integer(limit, "Workspace spend limit", 0, MAX_COST_MICROUSD)
        with self._transaction() as connection:
            if connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone() is None:
                raise StoreError("Workspace does not exist.")
            connection.execute(
                """INSERT INTO workspace_limits (workspace_id, spend_limit_microusd) VALUES (?, ?)
                   ON CONFLICT (workspace_id) DO UPDATE SET spend_limit_microusd = excluded.spend_limit_microusd""",
                (workspace_id, limit),
            )
        return limit

    def add_credits(self, workspace_id: str, credit_microusd: int) -> int:
        _integer(credit_microusd, "Credit amount", 1, MAX_COST_MICROUSD)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT spend_limit_microusd FROM workspace_limits WHERE workspace_id = ?", (workspace_id,),
            ).fetchone()
            if row is None:
                if connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone() is None:
                    raise StoreError("Workspace does not exist.")
                new_limit = credit_microusd
            else:
                new_limit = min(MAX_COST_MICROUSD, row["spend_limit_microusd"] + credit_microusd)
            connection.execute(
                """INSERT INTO workspace_limits (workspace_id, spend_limit_microusd) VALUES (?, ?)
                   ON CONFLICT (workspace_id) DO UPDATE SET spend_limit_microusd = excluded.spend_limit_microusd""",
                (workspace_id, new_limit),
            )
        return new_limit

    def record_payment(
        self, stripe_session_id: str, workspace_id: str, pack_id: str, amount_cents: int, credit_microusd: int,
    ) -> dict:
        """Atomically record a completed Stripe Checkout payment and credit the workspace once."""
        _label(stripe_session_id, "Stripe session ID", 256)
        _label(pack_id, "Pack ID", 64)
        _integer(amount_cents, "Payment amount", 0, 10**9)
        _integer(credit_microusd, "Credit microusd", 1, MAX_COST_MICROUSD)
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM payments WHERE stripe_session_id = ?", (stripe_session_id,),
            ).fetchone()
            if existing is not None:
                return {
                    "recorded": False,
                    "payment": dict(existing),
                    "usage": self._workspace_usage(connection, existing["workspace_id"]),
                }
            if connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone() is None:
                raise StoreError("Workspace does not exist.")
            payment_id = _id("pay")
            now = self._now()
            connection.execute(
                """INSERT INTO payments (id, workspace_id, stripe_session_id, pack_id, amount_cents, credit_microusd, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'paid', ?)""",
                (payment_id, workspace_id, stripe_session_id, pack_id, amount_cents, credit_microusd, now),
            )
            current = connection.execute(
                "SELECT spend_limit_microusd FROM workspace_limits WHERE workspace_id = ?", (workspace_id,),
            ).fetchone()
            new_limit = min(MAX_COST_MICROUSD, (current["spend_limit_microusd"] if current else 0) + credit_microusd)
            connection.execute(
                """INSERT INTO workspace_limits (workspace_id, spend_limit_microusd) VALUES (?, ?)
                   ON CONFLICT (workspace_id) DO UPDATE SET spend_limit_microusd = excluded.spend_limit_microusd""",
                (workspace_id, new_limit),
            )
            payment = dict(connection.execute("SELECT * FROM payments WHERE id = ?", (payment_id,)).fetchone())
            usage = self._workspace_usage(connection, workspace_id)
        return {"recorded": True, "payment": payment, "usage": usage}

    def payments(self, workspace_id: str, limit: int = 50) -> list[dict]:
        _integer(limit, "Payment list limit", 1, 200)
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                "SELECT * FROM payments WHERE workspace_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (workspace_id, limit),
            )
            return [dict(row) for row in rows]

    def create_key(self, workspace_id: str, role: str = "write") -> dict:
        if role not in ("read", "write"):
            raise StoreError("Key role must be read or write.")
        key_id = _id("key")
        token = "rsi_" + secrets.token_urlsafe(32)
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        with self._transaction() as connection:
            workspace = connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
            if workspace is None:
                raise StoreError("Workspace does not exist.")
            connection.execute(
                "INSERT INTO workspace_keys (id, workspace_id, role, token_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (key_id, workspace_id, role, digest, self._now()),
            )
        return {"id": key_id, "token": token}

    def bootstrap_workspace(self, token_hash: str) -> None:
        if len(token_hash) != 64 or any(char not in "0123456789abcdef" for char in token_hash):
            raise StoreError("The hosted workspace key hash must be 64 lowercase hexadecimal characters.")
        workspace_id = HOSTED_OWNER_ID
        with self._transaction() as connection:
            if connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone():
                return
            now = self._now()
            connection.execute("INSERT INTO workspaces (id, name, created_at) VALUES (?, ?, ?)", (workspace_id, "RSI Library Owner", now))
            connection.execute("INSERT INTO workspace_limits (workspace_id, spend_limit_microusd) VALUES (?, 0)", (workspace_id,))
            connection.execute(
                "INSERT INTO workspace_keys (id, workspace_id, role, token_hash, created_at) VALUES (?, ?, 'write', ?, ?)",
                (_id("key"), workspace_id, token_hash, now),
            )

    def revoke_key(self, key_id: str) -> bool:
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE workspace_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                (self._now(), key_id),
            )
            return cursor.rowcount == 1

    def authenticate(self, token: str) -> dict | None:
        if not isinstance(token, str) or not token.startswith("rsi_") or len(token) != 47 or not token.isascii():
            return None
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT workspace_id, role FROM workspace_keys WHERE token_hash = ? AND revoked_at IS NULL",
                (digest,),
            ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _job_usage(connection: sqlite3.Connection, job_id: str) -> dict:
        row = connection.execute(
            "SELECT " + _JOB_USAGE_SQL + " FROM dispatches AS d WHERE job_id = ?", (job_id,),
        ).fetchone()
        return dict(row)

    @staticmethod
    def _workspace_usage(connection: sqlite3.Connection, workspace_id: str) -> dict:
        d_row = connection.execute(
            """SELECT COUNT(d.id) AS calls,
                      COALESCE(SUM(d.cost_microusd), 0) AS spent_microusd,
                      COALESCE(SUM(COALESCE(d.provider_cost_microusd, 0)), 0) AS provider_spent_microusd,
                      COALESCE(SUM(CASE WHEN d.state = 'reserved' THEN d.max_cost_microusd ELSE 0 END), 0) AS reserved_microusd,
                      COALESCE(SUM(CASE WHEN d.state = 'uncertain' THEN d.max_cost_microusd ELSE 0 END), 0) AS uncertain_microusd
               FROM dispatches AS d JOIN jobs AS j ON d.job_id = j.id WHERE j.workspace_id = ?""",
            (workspace_id,),
        ).fetchone()
        c_row = connection.execute(
            """SELECT COUNT(id) AS calls,
                      COALESCE(SUM(cost_microusd), 0) AS spent_microusd,
                      COALESCE(SUM(COALESCE(provider_cost_microusd, 0)), 0) AS provider_spent_microusd,
                      COALESCE(SUM(CASE WHEN state = 'reserved' THEN max_cost_microusd ELSE 0 END), 0) AS reserved_microusd,
                      COALESCE(SUM(CASE WHEN state = 'uncertain' THEN max_cost_microusd ELSE 0 END), 0) AS uncertain_microusd
               FROM direct_charges WHERE workspace_id = ?""",
            (workspace_id,),
        ).fetchone()
        limit_row = connection.execute(
            "SELECT spend_limit_microusd FROM workspace_limits WHERE workspace_id = ?", (workspace_id,),
        ).fetchone()
        spend_limit = limit_row[0] if limit_row is not None else 0
        spent = d_row["spent_microusd"] + c_row["spent_microusd"]
        reserved = d_row["reserved_microusd"] + c_row["reserved_microusd"]
        uncertain = d_row["uncertain_microusd"] + c_row["uncertain_microusd"]
        return {
            "calls": d_row["calls"] + c_row["calls"],
            "spent_microusd": spent,
            "provider_spent_microusd": d_row["provider_spent_microusd"] + c_row["provider_spent_microusd"],
            "reserved_microusd": reserved,
            "uncertain_microusd": uncertain,
            "spend_limit_microusd": spend_limit,
            "remaining_microusd": max(0, spend_limit - spent - reserved - uncertain),
        }

    @staticmethod
    def _site_usage(connection: sqlite3.Connection) -> dict:
        d_row = connection.execute(
            """SELECT COUNT(id) AS calls,
                      COALESCE(SUM(cost_microusd), 0) AS spent_microusd,
                      COALESCE(SUM(COALESCE(provider_cost_microusd, 0)), 0) AS provider_spent_microusd,
                      COALESCE(SUM(CASE WHEN state = 'reserved' THEN max_cost_microusd ELSE 0 END), 0) AS reserved_microusd,
                      COALESCE(SUM(CASE WHEN state = 'uncertain' THEN max_cost_microusd ELSE 0 END), 0) AS uncertain_microusd
               FROM dispatches""",
        ).fetchone()
        c_row = connection.execute(
            """SELECT COUNT(id) AS calls,
                      COALESCE(SUM(cost_microusd), 0) AS spent_microusd,
                      COALESCE(SUM(COALESCE(provider_cost_microusd, 0)), 0) AS provider_spent_microusd,
                      COALESCE(SUM(CASE WHEN state = 'reserved' THEN max_cost_microusd ELSE 0 END), 0) AS reserved_microusd,
                      COALESCE(SUM(CASE WHEN state = 'uncertain' THEN max_cost_microusd ELSE 0 END), 0) AS uncertain_microusd
               FROM direct_charges""",
        ).fetchone()
        spent = d_row["spent_microusd"] + c_row["spent_microusd"]
        provider_spent = d_row["provider_spent_microusd"] + c_row["provider_spent_microusd"]
        return {
            "calls": d_row["calls"] + c_row["calls"],
            "spent_microusd": spent,
            "provider_spent_microusd": provider_spent,
            "gross_margin_microusd": spent - provider_spent,
            "reserved_microusd": d_row["reserved_microusd"] + c_row["reserved_microusd"],
            "uncertain_microusd": d_row["uncertain_microusd"] + c_row["uncertain_microusd"],
        }

    def site_usage(self) -> dict:
        with self._transaction(write=False) as connection:
            usage = self._site_usage(connection)
            ws_count = connection.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0]
            pay = connection.execute("SELECT COUNT(*) AS count, COALESCE(SUM(amount_cents), 0) AS cents FROM payments").fetchone()
        return {
            **usage,
            "workspaces_count": ws_count,
            "payments_count": pay["count"],
            "payments_cents_total": pay["cents"],
            "site_spend_limit_microusd": self.site_spend_limit_microusd,
        }

    @classmethod
    def _view(cls, connection: sqlite3.Connection, row: sqlite3.Row) -> dict:
        keys = row.keys()
        raw_steer = row["steering_queue"] if "steering_queue" in keys else None
        steering = json.loads(raw_steer) if raw_steer else []
        return {
            "id": row["id"],
            "share_id": row["share_id"],
            "canvas_id": (row["canvas_id"] if "canvas_id" in keys and row["canvas_id"] else row["id"]),
            "parent_job_id": row["parent_job_id"] if "parent_job_id" in keys else None,
            "parent_trial_id": row["parent_trial_id"] if "parent_trial_id" in keys else None,
            "steering_queue": steering if isinstance(steering, list) else [],
            "workspace_id": row["workspace_id"],
            "state": row["state"],
            "request": json.loads(row["request"]),
            "result": json.loads(row["result"]) if row["result"] is not None else None,
            "error": row["error"],
            "progress": json.loads(row["progress"]) if row["progress"] is not None else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "started_at": row["started_at"],
            "deadline_at": row["deadline_at"],
            "usage": cls._job_usage(connection, row["id"]),
        }

    @staticmethod
    def _find(connection: sqlite3.Connection, workspace_id: str, job_id: str) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT * FROM jobs WHERE workspace_id = ? AND id = ?", (workspace_id, job_id),
        ).fetchone()

    @classmethod
    def _find_submission(
        cls, connection: sqlite3.Connection, workspace_id: str, idempotency_key: str, request: dict,
    ) -> dict | None:
        existing = connection.execute(
            "SELECT * FROM jobs WHERE workspace_id = ? AND idempotency_key = ?",
            (workspace_id, idempotency_key),
        ).fetchone()
        if existing is None:
            return None
        if _submission_payload(json.loads(existing["request"])) != _submission_payload(request):
            raise Conflict("This idempotency key was already used for a different job.")
        return cls._view(connection, existing)

    def find_submission(self, workspace_id: str, idempotency_key: str, request: dict) -> dict | None:
        _label(idempotency_key, "Idempotency key", 128)
        with self._transaction(write=False) as connection:
            return self._find_submission(connection, workspace_id, idempotency_key, request)

    def submit(
        self,
        workspace_id: str,
        request: dict,
        idempotency_key: str | None = None,
        *,
        canvas_id: str | None = None,
        parent_job_id: str | None = None,
        parent_trial_id: int | None = None,
    ) -> dict:
        if not isinstance(request, dict) or not isinstance(request.get("budget"), dict):
            raise StoreError("The job must declare a budget.")
        budget = request["budget"]
        max_calls = _integer(budget.get("max_calls"), "Call limit", 1, MAX_CALLS)
        max_cost = _integer(budget.get("max_cost_microusd"), "Spend limit", 0, MAX_COST_MICROUSD)
        max_seconds = _integer(budget.get("max_seconds"), "Time limit", 1, MAX_SECONDS)
        if idempotency_key is not None:
            _label(idempotency_key, "Idempotency key", 128)
        if parent_trial_id is not None:
            _integer(parent_trial_id, "Parent trial ID", 0, 10_000)
        payload = _json(request)

        with self._transaction() as connection:
            if idempotency_key is not None:
                existing = self._find_submission(connection, workspace_id, idempotency_key, request)
                if existing is not None:
                    return existing
            workspace = connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
            if workspace is None:
                raise StoreError("Workspace does not exist.")
            resolved_canvas = canvas_id
            if parent_job_id is not None:
                parent_row = self._find(connection, workspace_id, parent_job_id)
                if parent_row is None:
                    raise InvalidInput("Parent job was not found in this workspace.")
                resolved_canvas = resolved_canvas or parent_row["canvas_id"] or parent_row["id"]
            active = connection.execute(
                """SELECT COUNT(*) FROM jobs
                   WHERE workspace_id = ? AND state IN ('queued', 'running', 'cancel_requested')""",
                (workspace_id,),
            ).fetchone()[0]
            if active >= MAX_ACTIVE_JOBS:
                raise Conflict(f"A workspace can have up to {MAX_ACTIVE_JOBS} active jobs.")
            job_id = _id("job")
            share_id = _id("shr")
            final_canvas = resolved_canvas or job_id
            now = self._now()
            connection.execute(
                """INSERT INTO jobs
                    (id, workspace_id, share_id, canvas_id, parent_job_id, parent_trial_id, steering_queue,
                     idempotency_key, request, state, created_at, updated_at,
                     max_calls, max_cost_microusd, max_seconds)
                   VALUES (?, ?, ?, ?, ?, ?, '[]', ?, ?, 'queued', ?, ?, ?, ?, ?)""",
                (
                    job_id, workspace_id, share_id, final_canvas, parent_job_id, parent_trial_id,
                    idempotency_key, payload, now, now, max_calls, max_cost, max_seconds,
                ),
            )
            return self._view(connection, self._find(connection, workspace_id, job_id))

    def get(self, workspace_id: str, job_id: str) -> dict | None:
        with self._transaction(write=False) as connection:
            row = self._find(connection, workspace_id, job_id)
            return self._view(connection, row) if row is not None else None

    def list_canvas_jobs(self, workspace_id: str, canvas_id: str) -> list[dict]:
        _label(canvas_id, "Canvas ID", 128)
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                """SELECT * FROM jobs
                   WHERE workspace_id = ? AND (canvas_id = ? OR id = ?)
                   ORDER BY created_at ASC, rowid ASC LIMIT 100""",
                (workspace_id, canvas_id, canvas_id),
            ).fetchall()
            return [self._view(connection, row) for row in rows]

    def enqueue_steering(
        self,
        workspace_id: str,
        job_id: str,
        *,
        text: str = "",
        added_examples: list[dict] | None = None,
    ) -> dict:
        clean_text = str(text or "").strip()
        if len(clean_text) > 1000:
            raise InvalidInput("Steering instruction must be 1,000 characters or fewer.")
        clean_examples: list[dict] = []
        if added_examples is not None:
            if not isinstance(added_examples, list) or len(added_examples) > 12:
                raise InvalidInput("added_examples must be a list of at most 12 input/expected pairs.")
            for item in added_examples:
                if not isinstance(item, dict):
                    raise InvalidInput("Each added example must be an object with input and expected.")
                inp = str(item.get("input") or "").strip()[:1000]
                exp = str(item.get("expected", item.get("target", "")) or "").strip()[:1000]
                if not inp:
                    raise InvalidInput("Each added example requires a non-empty input.")
                clean_examples.append({"input": inp, "expected": exp})
        if not clean_text and not clean_examples:
            raise InvalidInput("Provide a steering instruction or at least one example to add.")

        with self._transaction() as connection:
            row = self._find(connection, workspace_id, job_id)
            if row is None:
                raise InvalidInput("Job not found in this workspace.")
            if row["state"] not in ("queued", "running"):
                raise Conflict("This run has already finished. Branch from any node on the canvas instead.")
            queue = json.loads(row["steering_queue"]) if row["steering_queue"] else []
            if not isinstance(queue, list):
                queue = []
            if len(queue) >= 20:
                raise Conflict("This run already has 20 steering instructions queued.")
            now = self._now()
            note = {
                "id": _id("str"),
                "text": clean_text,
                "added_examples": clean_examples,
                "created_at": now,
                "consumed_trial_id": None,
            }
            queue.append(note)
            connection.execute(
                "UPDATE jobs SET steering_queue = ?, updated_at = ? WHERE id = ?",
                (_json(queue), now, job_id),
            )
            return self._view(connection, self._find(connection, workspace_id, job_id))

    def consume_steering(self, job_id: str, lease_token: str, trial_id: int) -> list[dict]:
        _integer(trial_id, "Trial ID", 0, 10_000)
        with self._transaction() as connection:
            now = self._now()
            row = self._owned(connection, job_id, lease_token, now)
            self._can_continue(row, now)
            raw = connection.execute("SELECT steering_queue FROM jobs WHERE id = ?", (job_id,)).fetchone()
            queue = json.loads(raw["steering_queue"]) if (raw and raw["steering_queue"]) else []
            if not isinstance(queue, list):
                return []
            pending: list[dict] = []
            for item in queue:
                if isinstance(item, dict) and item.get("consumed_trial_id") is None:
                    item["consumed_trial_id"] = trial_id
                    pending.append(dict(item))
            if pending:
                connection.execute(
                    "UPDATE jobs SET steering_queue = ?, updated_at = ? WHERE id = ?",
                    (_json(queue), now, job_id),
                )
            return pending

    @staticmethod
    def _sanitize_shared_job(view: dict) -> dict:
        req = view["request"]
        return {
            "id": view["id"],
            "share_id": view["share_id"],
            "canvas_id": view["canvas_id"],
            "parent_job_id": view["parent_job_id"],
            "parent_trial_id": view["parent_trial_id"],
            "kind": req.get("kind") or "prompt",
            "loop": req.get("loop") or req.get("method"),
            "template": req.get("template"),
            "gpu": req.get("gpu"),
            "base_model": req.get("base_model"),
            "goal": req.get("goal"),
            "steering_note": req.get("steering_note"),
            "target_score": req.get("target_score"),
            "state": view["state"],
            "error": view["error"],
            "progress": view["progress"],
            "created_at": view["created_at"],
            "updated_at": view["updated_at"],
            "usage": view["usage"],
            "original": req.get("artifact"),
            "objective": req.get("objective"),
            "routing": req.get("_routing"),
            "result": view["result"],
        }

    def get_shared(self, share_id: str) -> dict | None:
        """Sanitized read-only proof view for a shared run link (including canvas lineage)."""
        with self._transaction(write=False) as connection:
            row = connection.execute("SELECT * FROM jobs WHERE share_id = ?", (share_id,)).fetchone()
            if row is None:
                return None
            view = self._view(connection, row)
            canvas_id = view["canvas_id"]
            sibling_rows = connection.execute(
                """SELECT * FROM jobs
                   WHERE workspace_id = ? AND (canvas_id = ? OR id = ?)
                   ORDER BY created_at ASC, rowid ASC LIMIT 100""",
                (view["workspace_id"], canvas_id, canvas_id),
            ).fetchall()
            siblings = [self._sanitize_shared_job(self._view(connection, srow)) for srow in sibling_rows]
        shared = self._sanitize_shared_job(view)
        shared["canvas_jobs"] = siblings
        return shared

    def list(self, workspace_id: str, limit: int = 50) -> list[dict]:
        _integer(limit, "Job list limit", 1, 100)
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE workspace_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (workspace_id, limit),
            )
            return [self._view(connection, row) for row in rows]

    def cancel(self, workspace_id: str, job_id: str) -> dict | None:
        with self._transaction() as connection:
            row = self._find(connection, workspace_id, job_id)
            if row is None:
                return None
            if row["state"] in ("queued", "running"):
                state = "cancelled" if row["state"] == "queued" else "cancel_requested"
                connection.execute(
                    "UPDATE jobs SET state = ?, updated_at = ? WHERE id = ?",
                    (state, self._now(), job_id),
                )
                row = self._find(connection, workspace_id, job_id)
            return self._view(connection, row)

    def claim(self, lease_seconds: int = 120) -> dict | None:
        duration = _lease_seconds(lease_seconds)
        with self._transaction() as connection:
            now = self._now()
            row = connection.execute(
                """SELECT id, workspace_id FROM jobs WHERE state = 'queued'
                   AND (deadline_at IS NULL OR deadline_at > ?)
                   ORDER BY created_at, rowid LIMIT 1""",
                (now,),
            ).fetchone()
            if row is None:
                return None
            lease_token = secrets.token_urlsafe(32)
            connection.execute(
                """UPDATE jobs SET state = 'running', lease_token = ?, lease_until = ?, updated_at = ?,
                          started_at = COALESCE(started_at, ?),
                          deadline_at = COALESCE(deadline_at, ? + max_seconds)
                   WHERE id = ?""",
                (lease_token, now + duration, now, now, now, row["id"]),
            )
            claimed = self._find(connection, row["workspace_id"], row["id"])
            return {**self._view(connection, claimed), "lease_token": lease_token}

    @staticmethod
    def _owned(connection: sqlite3.Connection, job_id: str, lease_token: str, now: float) -> sqlite3.Row:
        row = connection.execute(
            """SELECT workspace_id, state, deadline_at, max_calls, max_cost_microusd
               FROM jobs WHERE id = ? AND lease_token = ? AND lease_until > ?
               AND state IN ('running', 'cancel_requested')""",
            (job_id, lease_token, now),
        ).fetchone()
        if row is None:
            raise LeaseLost("The job lease has expired or been reassigned.")
        return row

    @staticmethod
    def _can_continue(row: sqlite3.Row, now: float) -> None:
        if row["state"] == "cancel_requested":
            raise Cancelled("Cancellation was requested.")
        if now >= row["deadline_at"]:
            raise BudgetExceeded("The job reached its time limit.")

    def heartbeat(self, job_id: str, lease_token: str, lease_seconds: int = 120) -> None:
        duration = _lease_seconds(lease_seconds)
        with self._transaction() as connection:
            now = self._now()
            self._owned(connection, job_id, lease_token, now)
            connection.execute("UPDATE jobs SET lease_until = ? WHERE id = ?", (now + duration, job_id))

    def worker_seen(self, worker_id: str) -> None:
        _label(worker_id, "Worker ID", 128)
        with self._transaction() as connection:
            now = self._now()
            connection.execute(
                """INSERT INTO workers (id, last_seen) VALUES (?, ?)
                   ON CONFLICT (id) DO UPDATE SET last_seen = excluded.last_seen""",
                (worker_id, now),
            )
            connection.execute("DELETE FROM workers WHERE last_seen < ?", (now - MAX_SECONDS,))

    def worker_ready(self, max_age_seconds: int = 30) -> bool:
        _integer(max_age_seconds, "Worker readiness window", 1, MAX_SECONDS)
        with closing(self._connect()) as connection:
            return connection.execute(
                "SELECT 1 FROM workers WHERE last_seen >= ? LIMIT 1",
                (self._now() - max_age_seconds,),
            ).fetchone() is not None

    def check(self, job_id: str, lease_token: str) -> None:
        with self._transaction(write=False) as connection:
            now = self._now()
            row = self._owned(connection, job_id, lease_token, now)
            self._can_continue(row, now)

    def record_progress(self, job_id: str, lease_token: str, progress: dict) -> None:
        if not isinstance(progress, dict):
            raise StoreError("Progress must be a JSON object.")
        payload = _json(progress)
        if len(payload) > 65_536:
            raise StoreError("Progress updates must be 64 KiB or smaller.")
        with self._transaction() as connection:
            now = self._now()
            row = self._owned(connection, job_id, lease_token, now)
            self._can_continue(row, now)
            connection.execute(
                "UPDATE jobs SET progress = ?, updated_at = ? WHERE id = ?", (payload, now, job_id),
            )

    def reserve_direct(self, workspace_id: str, max_cost_microusd: int, kind: str) -> str:
        """Reserve credits for a synchronous single-call operation such as draft_tests."""
        _integer(max_cost_microusd, "Direct reservation", 0, MAX_COST_MICROUSD)
        _label(kind, "Charge kind", 64)
        charge_id = _id("chg")
        with self._transaction() as connection:
            if connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone() is None:
                raise StoreError("Workspace does not exist.")
            if max_cost_microusd:
                ws_usage = self._workspace_usage(connection, workspace_id)
                if _committed(ws_usage) + max_cost_microusd > ws_usage["spend_limit_microusd"]:
                    raise BudgetExceeded("Insufficient workspace credits. Top up your balance to continue.")
                if self.site_spend_limit_microusd is not None:
                    site = self._site_usage(connection)
                    if _committed(site) + max_cost_microusd > self.site_spend_limit_microusd:
                        raise BudgetExceeded("The gateway has reached its total model spend limit for now.")
            connection.execute(
                """INSERT INTO direct_charges (id, workspace_id, kind, state, max_cost_microusd, created_at)
                   VALUES (?, ?, ?, 'reserved', ?, ?)""",
                (charge_id, workspace_id, kind, max_cost_microusd, self._now()),
            )
        return charge_id

    def settle_direct(self, charge_id: str, cost_microusd: int | None, *, provider_cost_microusd: int = 0) -> None:
        if cost_microusd is not None:
            _integer(cost_microusd, "Direct charge cost", 0, MAX_COST_MICROUSD)
        _integer(provider_cost_microusd, "Provider cost", 0, MAX_COST_MICROUSD)
        state = "uncertain" if cost_microusd is None else "settled"
        with self._transaction() as connection:
            connection.execute(
                """UPDATE direct_charges
                   SET state = ?, cost_microusd = ?, provider_cost_microusd = ?, settled_at = ?
                   WHERE id = ? AND state = 'reserved'""",
                (state, cost_microusd, provider_cost_microusd, self._now(), charge_id),
            )

    def reserve_agent_trial(
        self,
        workspace_id: str,
        job_id: str | None,
        request: dict,
        max_cost_microusd: int,
        stage: str,
    ) -> tuple[dict, str]:
        """Atomically create/validate an agent-driven GPU experiment job and reserve dispatch credits."""
        _integer(max_cost_microusd, "Trial reservation", 0, MAX_COST_MICROUSD)
        _label(stage, "Dispatch stage", 96)
        if not isinstance(request, dict):
            raise StoreError("The experiment request must be a JSON object.")
        dispatch_id = _id("call")
        with self._transaction() as connection:
            now = self._now()
            if connection.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone() is None:
                raise StoreError("Workspace does not exist.")
            if max_cost_microusd:
                ws_usage = self._workspace_usage(connection, workspace_id)
                if _committed(ws_usage) + max_cost_microusd > ws_usage["spend_limit_microusd"]:
                    raise BudgetExceeded("Insufficient workspace credits. Top up your balance to continue.")
                if self.site_spend_limit_microusd is not None:
                    site = self._site_usage(connection)
                    if _committed(site) + max_cost_microusd > self.site_spend_limit_microusd:
                        raise BudgetExceeded("The gateway has reached its total model spend limit for now.")

            if job_id is None:
                new_id = _id("job")
                share_id = _id("shr")
                payload = _json(request)
                connection.execute(
                    """INSERT INTO jobs
                        (id, workspace_id, share_id, canvas_id, parent_job_id, parent_trial_id, steering_queue,
                         idempotency_key, request, state, created_at, updated_at, started_at,
                         max_calls, max_cost_microusd, max_seconds)
                       VALUES (?, ?, ?, ?, NULL, NULL, '[]', NULL, ?, 'succeeded', ?, ?, ?, ?, ?, ?)""",
                    (new_id, workspace_id, share_id, new_id, payload, now, now, now, 500, MAX_COST_MICROUSD, MAX_SECONDS),
                )
                target_job_id = new_id
            else:
                row = self._find(connection, workspace_id, job_id)
                if row is None:
                    raise InvalidInput("Experiment job_id was not found in this workspace.")
                existing_req = json.loads(row["request"])
                if not existing_req.get("agent_driven"):
                    raise Conflict("Cannot append direct GPU trials to a worker-managed job. Omit job_id to start a new agent experiment.")
                if existing_req.get("loop") != request.get("loop"):
                    raise InvalidInput(
                        f"Loop mismatch: job {job_id} is '{existing_req.get('loop')}', not '{request.get('loop')}'."
                    )
                target_job_id = job_id

            connection.execute(
                """INSERT INTO dispatches (id, job_id, stage, state, max_cost_microusd, created_at)
                   VALUES (?, ?, ?, 'reserved', ?, ?)""",
                (dispatch_id, target_job_id, stage, max_cost_microusd, now),
            )
            job_view = self._view(connection, self._find(connection, workspace_id, target_job_id))
        return job_view, dispatch_id

    def settle_agent_trial(
        self,
        workspace_id: str,
        job_id: str,
        dispatch_id: str,
        cost_microusd: int | None,
        *,
        provider_cost_microusd: int = 0,
        result: dict | None = None,
        progress: dict | None = None,
    ) -> dict:
        """Atomically settle an agent-driven GPU trial dispatch and persist updated experiment lineage."""
        if cost_microusd is not None:
            _integer(cost_microusd, "Actual dispatch cost", 0, MAX_COST_MICROUSD)
        _integer(provider_cost_microusd, "Provider dispatch cost", 0, MAX_COST_MICROUSD)
        state = "uncertain" if cost_microusd is None else "settled"
        res_json = _json(result) if result is not None else None
        prog_json = _json(progress) if progress is not None else None
        with self._transaction() as connection:
            now = self._now()
            connection.execute(
                """UPDATE dispatches
                   SET state = ?, cost_microusd = ?, provider_cost_microusd = ?, settled_at = ?
                   WHERE id = ? AND job_id = ? AND state = 'reserved'""",
                (state, cost_microusd, provider_cost_microusd, now, dispatch_id, job_id),
            )
            if res_json is not None or prog_json is not None:
                connection.execute(
                    """UPDATE jobs
                       SET result = COALESCE(?, result),
                           progress = COALESCE(?, progress),
                           updated_at = ?
                       WHERE id = ? AND workspace_id = ?""",
                    (res_json, prog_json, now, job_id, workspace_id),
                )
            row = self._find(connection, workspace_id, job_id)
            if row is None:
                raise StoreError("Agent experiment job disappeared.")
            return self._view(connection, row)

    def reserve(self, job_id: str, lease_token: str, max_cost_microusd: int, stage: str) -> str:
        _integer(max_cost_microusd, "Dispatch reservation", 0, MAX_COST_MICROUSD)
        _label(stage, "Dispatch stage", 96)
        reservation_id = _id("call")
        with self._transaction() as connection:
            now = self._now()
            row = self._owned(connection, job_id, lease_token, now)
            self._can_continue(row, now)
            usage = self._job_usage(connection, job_id)
            if usage["calls"] >= row["max_calls"]:
                raise BudgetExceeded("The job reached its dispatch limit.")
            if _committed(usage) + max_cost_microusd > row["max_cost_microusd"]:
                raise BudgetExceeded("There is insufficient budget for the next dispatch.")
            if max_cost_microusd:
                workspace_usage = self._workspace_usage(connection, row["workspace_id"])
                if _committed(workspace_usage) + max_cost_microusd > workspace_usage["spend_limit_microusd"]:
                    raise BudgetExceeded("Insufficient workspace credits. Top up your balance to continue.")
                if self.site_spend_limit_microusd is not None:
                    site = self._site_usage(connection)
                    if _committed(site) + max_cost_microusd > self.site_spend_limit_microusd:
                        raise BudgetExceeded("The gateway has reached its total model spend limit for now.")
            connection.execute(
                """INSERT INTO dispatches (id, job_id, stage, state, max_cost_microusd, created_at)
                   VALUES (?, ?, ?, 'reserved', ?, ?)""",
                (reservation_id, job_id, stage, max_cost_microusd, now),
            )
        return reservation_id

    @staticmethod
    def _end(
        connection: sqlite3.Connection, job_id: str, state: str, now: float,
        *, result: str | None = None, error: str | None = None,
    ) -> None:
        connection.execute(
            """UPDATE dispatches SET state = 'uncertain', settled_at = ?
               WHERE job_id = ? AND state = 'reserved'""",
            (now, job_id),
        )
        connection.execute(
            """UPDATE jobs SET state = ?, result = ?, error = ?, updated_at = ?,
                       lease_token = NULL, lease_until = NULL WHERE id = ?""",
            (state, result, error, now, job_id),
        )

    def settle(
        self, job_id: str, lease_token: str, reservation_id: str, cost_microusd: int | None,
        *, provider_cost_microusd: int = 0,
    ) -> None:
        if cost_microusd is not None:
            _integer(cost_microusd, "Actual dispatch cost", 0, MAX_COST_MICROUSD)
        _integer(provider_cost_microusd, "Provider dispatch cost", 0, MAX_COST_MICROUSD)
        state = "uncertain" if cost_microusd is None else "settled"
        with self._transaction() as connection:
            now = self._now()
            self._owned(connection, job_id, lease_token, now)
            reservation = connection.execute(
                "SELECT * FROM dispatches WHERE job_id = ? AND id = ?", (job_id, reservation_id),
            ).fetchone()
            if reservation is None:
                raise StoreError("Reservation does not belong to this job.")
            if reservation["state"] != "reserved":
                if reservation["state"] == state and reservation["cost_microusd"] == cost_microusd:
                    return
                raise Conflict("This dispatch has already been settled.")
            connection.execute(
                "UPDATE dispatches SET state = ?, cost_microusd = ?, provider_cost_microusd = ?, settled_at = ? WHERE id = ?",
                (state, cost_microusd, provider_cost_microusd, now, reservation_id),
            )
            breach = cost_microusd is not None and cost_microusd > reservation["max_cost_microusd"]
            if breach:
                self._end(connection, job_id, "failed", now, error="Provider charge exceeded its dispatch reservation.")
        if breach:
            raise BudgetExceeded("Provider charge exceeded its dispatch reservation.")

    def finish(
        self, job_id: str, lease_token: str, result: dict | None = None, error: str | None = None,
    ) -> None:
        if result is not None and not isinstance(result, dict):
            raise StoreError("Job results must be JSON objects.")
        if error is not None and not isinstance(error, str):
            raise StoreError("Job errors must be text.")
        payload = _json(result) if result is not None else None
        with self._transaction() as connection:
            now = self._now()
            row = self._owned(connection, job_id, lease_token, now)
            if row["state"] == "cancel_requested":
                self._end(connection, job_id, "cancelled", now)
                return
            if now >= row["deadline_at"]:
                self._end(connection, job_id, "failed", now, error="The job reached its time limit.")
                return
            open_dispatch = connection.execute(
                "SELECT 1 FROM dispatches WHERE job_id = ? AND state = 'reserved' LIMIT 1", (job_id,),
            ).fetchone()
            if payload is not None and error is None and open_dispatch is None:
                self._end(connection, job_id, "succeeded", now, result=payload)
            else:
                self._end(connection, job_id, "failed", now, error=(error or "The job ended before completion.")[:1024])

    def reap(self) -> int:
        with self._transaction() as connection:
            now = self._now()
            rows = connection.execute(
                """SELECT id, state, deadline_at FROM jobs
                   WHERE (state IN ('running', 'cancel_requested') AND lease_until <= ?)
                      OR (state IN ('queued', 'running', 'cancel_requested') AND deadline_at <= ?)""",
                (now, now),
            ).fetchall()
            for row in rows:
                job_id = row["id"]
                if row["state"] == "cancel_requested":
                    self._end(connection, job_id, "cancelled", now)
                elif row["deadline_at"] <= now:
                    self._end(connection, job_id, "failed", now, error="The job reached its time limit.")
                elif self._job_usage(connection, job_id)["calls"]:
                    self._end(
                        connection, job_id, "failed", now,
                        error="Worker interrupted after dispatch. Review usage before restarting the job.",
                    )
                else:
                    connection.execute(
                        """UPDATE jobs SET state = 'queued', progress = NULL, updated_at = ?,
                                   lease_token = NULL, lease_until = NULL WHERE id = ?""",
                        (now, job_id),
                    )
            return len(rows)

    def usage(self, workspace_id: str) -> dict:
        with self._transaction(write=False) as connection:
            return self._workspace_usage(connection, workspace_id)

    def ledger(self, workspace_id: str, limit: int = 100) -> list[dict]:
        _integer(limit, "Ledger list limit", 1, 1000)
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                """SELECT d.* FROM dispatches AS d JOIN jobs AS j ON d.job_id = j.id
                   WHERE j.workspace_id = ? ORDER BY d.created_at DESC, d.rowid DESC LIMIT ?""",
                (workspace_id, limit),
            )
            return [dict(row) for row in rows]

    def reconcile(self, reservation_id: str, cost_microusd: int) -> dict:
        _integer(cost_microusd, "Actual dispatch cost", 0, MAX_COST_MICROUSD)
        with self._transaction() as connection:
            now = self._now()
            entry = connection.execute(
                "SELECT d.*, j.state AS job_state FROM dispatches AS d JOIN jobs AS j ON d.job_id = j.id WHERE d.id = ?",
                (reservation_id,),
            ).fetchone()
            if entry is None:
                raise StoreError("Unknown dispatch reservation.")
            if entry["state"] == "settled" and entry["cost_microusd"] == cost_microusd:
                return {key: entry[key] for key in entry.keys() if key != "job_state"}
            if entry["state"] != "uncertain" or entry["job_state"] not in _TERMINAL:
                raise Conflict("Only uncertain dispatches on terminal jobs can be reconciled.")
            connection.execute(
                "UPDATE dispatches SET state = 'settled', cost_microusd = ?, settled_at = ? WHERE id = ?",
                (cost_microusd, now, reservation_id),
            )
            if cost_microusd > entry["max_cost_microusd"]:
                self._end(connection, entry["job_id"], "failed", now, error="Provider charge exceeded its dispatch reservation.")
            else:
                connection.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (now, entry["job_id"]))
            row = connection.execute("SELECT * FROM dispatches WHERE id = ?", (reservation_id,)).fetchone()
            return dict(row)

    def backup(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        try:
            with closing(self._connect()) as source, closing(sqlite3.connect(destination)) as target:
                source.backup(target)
        except BaseException:
            destination.unlink()
            raise

    # ------------------------------------------------------------------
    # Platform Meta-RSI: Playbooks, Trajectories, Bandits & Generations
    # ------------------------------------------------------------------

    @staticmethod
    def _playbook_view(row: sqlite3.Row) -> dict:
        wins = int(row["wins"])
        losses = int(row["losses"])
        total = wins + losses
        return {
            "id": row["id"],
            "loop": row["loop"],
            "gpu_tier": row["gpu_tier"],
            "kind": row["kind"],
            "signature": row["signature"],
            "title": row["title"],
            "pattern": row["pattern"],
            "hyperparams": json.loads(row["hyperparams"] or "{}"),
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / total, 4) if total > 0 else 0.5,
            "avg_gain": round(float(row["total_gain"]) / max(1, wins), 4) if wins > 0 else 0.0,
            "avg_gpu_seconds": round(float(row["total_gpu_seconds"]) / max(1, total), 2) if total > 0 else 0.0,
            "origin": row["origin"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def upsert_playbook(
        self,
        *,
        loop: str,
        kind: str,
        signature: str,
        title: str,
        pattern: str,
        gpu_tier: str = "ANY",
        hyperparams: dict | None = None,
        won: bool = True,
        gain: float = 0.0,
        gpu_seconds: float = 0.0,
        origin: str = "verified_run",
    ) -> dict:
        now = self._now()
        pb_id = _id("pbk")
        clean_title = title.strip()[:160]
        clean_pattern = pattern.strip()[:1500]
        hp_json = _json(hyperparams or {})
        inc_w = 1 if won else 0
        inc_l = 0 if won else 1
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT id FROM playbooks WHERE loop = ? AND kind = ? AND signature = ? AND title = ?",
                (loop, kind, signature, clean_title),
            ).fetchone()
            if existing is None:
                connection.execute(
                    """INSERT INTO playbooks
                       (id, loop, gpu_tier, kind, signature, title, pattern, hyperparams, wins, losses,
                        total_gain, total_gpu_seconds, origin, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        pb_id, loop, gpu_tier, kind, signature, clean_title, clean_pattern, hp_json,
                        inc_w, inc_l, float(gain), float(gpu_seconds), origin, now, now,
                    ),
                )
                target_id = pb_id
            else:
                target_id = existing["id"]
                connection.execute(
                    """UPDATE playbooks
                       SET wins = wins + ?, losses = losses + ?, total_gain = total_gain + ?,
                           total_gpu_seconds = total_gpu_seconds + ?, pattern = ?, hyperparams = ?, updated_at = ?
                       WHERE id = ?""",
                    (inc_w, inc_l, float(gain), float(gpu_seconds), clean_pattern, hp_json, now, target_id),
                )
            row = connection.execute("SELECT * FROM playbooks WHERE id = ?", (target_id,)).fetchone()
            return self._playbook_view(row)

    def record_playbook_feedback(self, playbook_ids: list[str], *, won: bool, gain: float = 0.0, gpu_seconds: float = 0.0) -> None:
        if not playbook_ids:
            return
        now = self._now()
        inc_w = 1 if won else 0
        inc_l = 0 if won else 1
        with self._transaction() as connection:
            for pb_id in playbook_ids:
                connection.execute(
                    """UPDATE playbooks
                       SET wins = wins + ?, losses = losses + ?, total_gain = total_gain + ?,
                           total_gpu_seconds = total_gpu_seconds + ?, updated_at = ?
                       WHERE id = ?""",
                    (inc_w, inc_l, float(gain if won else 0.0), float(gpu_seconds), now, pb_id),
                )

    def list_playbooks(self, *, loop: str | None = None, kind: str | None = None, limit: int = 50) -> list[dict]:
        clauses, params = [], []
        if loop:
            clauses.append("loop = ?")
            params.append(loop)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, min(200, int(limit))))
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                f"SELECT * FROM playbooks {where} ORDER BY wins DESC, total_gain DESC, updated_at DESC LIMIT ?",
                params,
            )
            return [self._playbook_view(row) for row in rows]

    def add_meta_trajectory(
        self,
        *,
        loop: str,
        gpu_tier: str,
        signature: str,
        input_context: str,
        winning_action: str,
        rejected_action: str | None = None,
        normalized_gain: float = 0.0,
        gpu_seconds: float = 0.0,
    ) -> str:
        traj_id = _id("trj")
        now = self._now()
        with self._transaction() as connection:
            connection.execute(
                """INSERT INTO meta_trajectories
                   (id, loop, gpu_tier, signature, input_context, winning_action, rejected_action,
                    normalized_gain, gpu_seconds, used_in_generation, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                (
                    traj_id, loop, gpu_tier, signature, input_context[:3000], winning_action[:3000],
                    rejected_action[:2000] if rejected_action else None, float(normalized_gain), float(gpu_seconds), now,
                ),
            )
        return traj_id

    def pending_meta_trajectories(self, limit: int = 64) -> list[dict]:
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                "SELECT * FROM meta_trajectories WHERE used_in_generation = 0 ORDER BY normalized_gain DESC, created_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            )
            return [dict(row) for row in rows]

    def all_meta_trajectories(self, limit: int = 64) -> list[dict]:
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                "SELECT * FROM meta_trajectories ORDER BY normalized_gain DESC, created_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            )
            return [dict(row) for row in rows]

    def mark_trajectories_used(self, trajectory_ids: list[str], generation: int) -> None:
        if not trajectory_ids:
            return
        with self._transaction() as connection:
            for tid in trajectory_ids:
                connection.execute(
                    "UPDATE meta_trajectories SET used_in_generation = ? WHERE id = ?",
                    (int(generation), tid),
                )

    def update_bandit_arm(
        self,
        *,
        arm_id: str,
        loop: str,
        gpu_tier: str,
        arm_type: str,
        arm_payload: dict,
        won: bool,
        gain: float,
        gain_per_dollar: float,
    ) -> dict:
        now = self._now()
        payload_json = _json(arm_payload)
        inc_w = 1 if won else 0
        with self._transaction() as connection:
            connection.execute(
                """INSERT INTO hyperparam_bandits
                   (arm_id, loop, gpu_tier, arm_type, arm_payload, trials, wins, total_gain, total_gain_per_dollar, updated_at)
                   VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                   ON CONFLICT(arm_id) DO UPDATE SET
                     trials = trials + 1,
                     wins = wins + excluded.wins,
                     total_gain = total_gain + excluded.total_gain,
                     total_gain_per_dollar = total_gain_per_dollar + excluded.total_gain_per_dollar,
                     arm_payload = excluded.arm_payload,
                     updated_at = excluded.updated_at""",
                (arm_id, loop, gpu_tier, arm_type, payload_json, inc_w, float(gain), float(gain_per_dollar), now),
            )
            row = connection.execute("SELECT * FROM hyperparam_bandits WHERE arm_id = ?", (arm_id,)).fetchone()
            return self._bandit_view(row)

    @staticmethod
    def _bandit_view(row: sqlite3.Row) -> dict:
        trials = int(row["trials"])
        wins = int(row["wins"])
        return {
            "arm_id": row["arm_id"],
            "loop": row["loop"],
            "gpu_tier": row["gpu_tier"],
            "arm_type": row["arm_type"],
            "arm_payload": json.loads(row["arm_payload"] or "{}"),
            "trials": trials,
            "wins": wins,
            "win_rate": round(wins / trials, 4) if trials > 0 else 0.5,
            "avg_gain": round(float(row["total_gain"]) / max(1, trials), 4),
            "avg_gain_per_dollar": round(float(row["total_gain_per_dollar"]) / max(1, trials), 2),
            "updated_at": row["updated_at"],
        }

    def list_bandit_arms(self, *, loop: str | None = None, arm_type: str | None = None, gpu_tier: str | None = None) -> list[dict]:
        clauses, params = [], []
        if loop:
            clauses.append("loop = ?")
            params.append(loop)
        if arm_type:
            clauses.append("arm_type = ?")
            params.append(arm_type)
        if gpu_tier:
            clauses.append("(gpu_tier = ? OR gpu_tier = 'ANY')")
            params.append(gpu_tier)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                f"SELECT * FROM hyperparam_bandits {where} ORDER BY wins DESC, total_gain DESC LIMIT 60",
                params,
            )
            return [self._bandit_view(row) for row in rows]

    @staticmethod
    def _generation_view(row: sqlite3.Row) -> dict:
        return {
            "generation": int(row["generation"]),
            "status": row["status"],
            "base_model": row["base_model"],
            "proposer_checkpoint_id": row["proposer_checkpoint_id"],
            "trajectories_trained": int(row["trajectories_trained"]),
            "benchmark_baseline": float(row["benchmark_baseline"]),
            "benchmark_candidate": float(row["benchmark_candidate"]),
            "benchmark_details": json.loads(row["benchmark_details"] or "{}"),
            "gpu_name": row["gpu_name"],
            "gpu_seconds": float(row["gpu_seconds"]),
            "notes": row["notes"],
            "created_at": row["created_at"],
        }

    def active_generation(self) -> dict | None:
        with self._transaction(write=False) as connection:
            row = connection.execute(
                "SELECT * FROM platform_generations WHERE status = 'active' ORDER BY generation DESC LIMIT 1"
            ).fetchone()
            return self._generation_view(row) if row is not None else None

    def list_generations(self, limit: int = 20) -> list[dict]:
        with self._transaction(write=False) as connection:
            rows = connection.execute(
                "SELECT * FROM platform_generations ORDER BY generation DESC LIMIT ?",
                (max(1, min(100, int(limit))),),
            )
            return [self._generation_view(row) for row in rows]

    def record_platform_generation(
        self,
        *,
        status: str,
        base_model: str,
        proposer_checkpoint_id: str | None,
        trajectories_trained: int,
        benchmark_baseline: float,
        benchmark_candidate: float,
        benchmark_details: dict | None = None,
        gpu_name: str | None = None,
        gpu_seconds: float = 0.0,
        notes: str = "",
    ) -> dict:
        now = self._now()
        with self._transaction() as connection:
            max_row = connection.execute("SELECT COALESCE(MAX(generation), 0) AS g FROM platform_generations").fetchone()
            next_gen = int(max_row["g"]) + 1
            if status == "active":
                connection.execute("UPDATE platform_generations SET status = 'superseded' WHERE status = 'active'")
            connection.execute(
                """INSERT INTO platform_generations
                   (generation, status, base_model, proposer_checkpoint_id, trajectories_trained,
                    benchmark_baseline, benchmark_candidate, benchmark_details, gpu_name, gpu_seconds, notes, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    next_gen, status, base_model, proposer_checkpoint_id, int(trajectories_trained),
                    float(benchmark_baseline), float(benchmark_candidate), _json(benchmark_details or {}),
                    gpu_name, float(gpu_seconds), notes[:1000], now,
                ),
            )
            row = connection.execute("SELECT * FROM platform_generations WHERE generation = ?", (next_gen,)).fetchone()
            return self._generation_view(row)

    def meta_stats(self) -> dict:
        with self._transaction(write=False) as connection:
            traj = connection.execute(
                """SELECT COUNT(*) AS total,
                          SUM(CASE WHEN used_in_generation = 0 THEN 1 ELSE 0 END) AS pending,
                          COALESCE(SUM(gpu_seconds), 0.0) AS gpu_seconds
                   FROM meta_trajectories"""
            ).fetchone()
            pb = connection.execute(
                """SELECT SUM(CASE WHEN kind = 'strategy' THEN 1 ELSE 0 END) AS strategies,
                          SUM(CASE WHEN kind = 'trap' THEN 1 ELSE 0 END) AS traps,
                          COALESCE(SUM(CASE WHEN kind = 'strategy' THEN wins ELSE 0 END), 0) AS total_wins
                   FROM playbooks"""
            ).fetchone()
            jobs_ok = connection.execute("SELECT COUNT(*) AS c FROM jobs WHERE state = 'succeeded'").fetchone()
        active = self.active_generation()
        return {
            "active_generation": active["generation"] if active else 1,
            "active_proposer_checkpoint_id": active["proposer_checkpoint_id"] if active else None,
            "active_benchmark_score": active["benchmark_candidate"] if active else 0.0,
            "total_trajectories": int(traj["total"] or 0),
            "pending_trajectories": int(traj["pending"] or 0),
            "gpu_seconds_learned": round(float(traj["gpu_seconds"] or 0.0), 1),
            "strategies_count": int(pb["strategies"] or 0),
            "traps_count": int(pb["traps"] or 0),
            "total_playbook_wins": int(pb["total_wins"] or 0),
            "succeeded_jobs": int(jobs_ok["c"] or 0),
        }
