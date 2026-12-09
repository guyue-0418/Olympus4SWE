"""SQLite WAL-mode authoritative state and append-only event store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import ValidationError

from olympus.core.contracts import (
    ApprovalDecision,
    ApprovalRecord,
    ApprovalTarget,
    BudgetLedger,
    BudgetPolicy,
    DesignSpec,
    GoalSpec,
    HermesDispatchedRun,
    HermesMessage,
    HermesThread,
    RunEvent,
    RunMode,
    RunStatus,
    TaskNode,
    TaskPlan,
    TaskStatus,
    new_id,
    utc_now,
)


class StoreError(RuntimeError):
    """Base persistence error."""


class ConcurrencyConflictError(StoreError):
    """Raised on optimistic state_revision mismatch."""


class NotFoundError(StoreError):
    """Raised when a run or task does not exist."""


class RunStateSnapshot(dict[str, Any]):
    """Typed convenience alias returned by get_run."""


ApprovalArtifact = GoalSpec | DesignSpec | TaskPlan
_APPROVAL_ARTIFACTS: dict[
    ApprovalTarget, tuple[str, type[ApprovalArtifact], str]
] = {
    ApprovalTarget.GOAL_SPEC: ("spec_json", GoalSpec, "spec_id"),
    ApprovalTarget.DESIGN_SPEC: ("design_json", DesignSpec, "design_id"),
    ApprovalTarget.TASK_PLAN: ("plan_json", TaskPlan, "plan_id"),
}
_ARTIFACT_TARGETS = {fields[0]: target for target, fields in _APPROVAL_ARTIFACTS.items()}
_APPROVED_DECISIONS = (ApprovalDecision.APPROVED, ApprovalDecision.ACCEPT_RISK)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    state_revision INTEGER NOT NULL,
    budget_policy_json TEXT NOT NULL,
    budget_ledger_json TEXT NOT NULL,
    spec_json TEXT,
    plan_json TEXT,
    design_json TEXT,
    workflow_name TEXT NOT NULL DEFAULT 'repo_fast_patch',
    provider_config_json TEXT,
    execution_drivers_json TEXT,
    workspace_root TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    event_seq INTEGER NOT NULL,
    event_id TEXT NOT NULL UNIQUE,
    stage TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    state_revision INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, event_seq)
);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    target TEXT NOT NULL,
    target_id TEXT NOT NULL,
    target_hash TEXT NOT NULL,
    commit_sha TEXT,
    approver TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_approvals_lookup
ON approvals (run_id, target, target_id, target_hash);

CREATE TABLE IF NOT EXISTS approval_artifacts (
    approval_id TEXT PRIMARY KEY REFERENCES approvals (approval_id),
    artifact_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS commands (
    operation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL UNIQUE,
    is_git_repo INTEGER NOT NULL,
    default_branch TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hermes_threads (
    thread_id TEXT PRIMARY KEY,
    workspace_id TEXT,
    workspace_root TEXT,
    scope_key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 1,
    generation INTEGER NOT NULL DEFAULT 0,
    pending_session_context_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hermes_threads_workspace
ON hermes_threads (workspace_id, workspace_root);

CREATE TABLE IF NOT EXISTS hermes_messages (
    message_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES hermes_threads (thread_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    dispatched_runs_json TEXT NOT NULL DEFAULT '[]',
    tool_trace_json TEXT NOT NULL DEFAULT '[]',
    token_usage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE (thread_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_hermes_messages_thread
ON hermes_messages (thread_id, seq);
"""


class RunStore:
    """Durable SQLite persistence for Olympus4SWE runs, events, approvals, and leases."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            self._migrate_legacy_zeus_tables(conn)
            conn.executescript(_SCHEMA_SQL)
            self._migrate_runs_columns(conn)
            self._migrate_hermes_threads_columns(conn)
        finally:
            conn.close()

    @staticmethod
    def _migrate_legacy_zeus_tables(conn: sqlite3.Connection) -> None:
        """Idempotently rename legacy per-project zeus_* tables to hermes_*."""
        tables = {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        needs_threads = "zeus_threads" in tables and "hermes_threads" not in tables
        needs_messages = "zeus_messages" in tables and "hermes_messages" not in tables
        if not (needs_threads or needs_messages):
            return
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute("DROP INDEX IF EXISTS idx_zeus_threads_workspace")
            conn.execute("DROP INDEX IF EXISTS idx_zeus_messages_thread")
            if needs_threads:
                conn.execute("ALTER TABLE zeus_threads RENAME TO hermes_threads")
            if needs_messages:
                conn.execute("ALTER TABLE zeus_messages RENAME TO hermes_messages")
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise

    def _migrate_hermes_threads_columns(self, conn: sqlite3.Connection) -> None:
        existing = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(hermes_threads)").fetchall()
        }
        additions: dict[str, str] = {
            "generation": "generation INTEGER NOT NULL DEFAULT 0",
            "pending_session_context_json": "pending_session_context_json TEXT",
        }
        for column, ddl in additions.items():
            if column in existing:
                continue
            conn.execute(f"ALTER TABLE hermes_threads ADD COLUMN {ddl}")

    def _migrate_runs_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add columns introduced after the initial schema shipped."""
        existing = {
            str(row["name"]) for row in conn.execute("PRAGMA table_info(runs)").fetchall()
        }
        additions: dict[str, str] = {
            "design_json": "design_json TEXT",
            "workflow_name": "workflow_name TEXT NOT NULL DEFAULT 'repo_fast_patch'",
            "provider_config_json": "provider_config_json TEXT",
            "execution_drivers_json": "execution_drivers_json TEXT",
            "workspace_root": "workspace_root TEXT",
            "workspace_id": "workspace_id TEXT",
            "workspace_mode": "workspace_mode TEXT NOT NULL DEFAULT 'brownfield'",
            "task_type": "task_type TEXT NOT NULL DEFAULT 'feature'",
            "base_ref": "base_ref TEXT",
            "scope_paths_json": "scope_paths_json TEXT",
        }
        for column, ddl in additions.items():
            if column in existing:
                continue
            conn.execute(f"ALTER TABLE runs ADD COLUMN {ddl}")

    @staticmethod
    def canonical_root(root_path: Path | str) -> str:
        """Canonical absolute workspace root used as the registry's unique key."""
        return str(Path(root_path).expanduser().resolve())

    @staticmethod
    def _workspace_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "workspace_id": row["workspace_id"],
            "name": row["name"],
            "root_path": row["root_path"],
            "is_git_repo": bool(row["is_git_repo"]),
            "default_branch": row["default_branch"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_workspaces(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT workspace_id, name, root_path, is_git_repo, default_branch,
                       created_at, updated_at
                FROM workspaces ORDER BY rowid ASC
                """
            ).fetchall()
            return [self._workspace_from_row(row) for row in rows]
        finally:
            conn.close()

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT workspace_id, name, root_path, is_git_repo, default_branch,
                       created_at, updated_at
                FROM workspaces WHERE workspace_id = ?
                """,
                (workspace_id,),
            ).fetchone()
            return self._workspace_from_row(row) if row is not None else None
        finally:
            conn.close()

    def get_workspace_by_root(self, root_path: Path | str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT workspace_id, name, root_path, is_git_repo, default_branch,
                       created_at, updated_at
                FROM workspaces WHERE root_path = ?
                """,
                (self.canonical_root(root_path),),
            ).fetchone()
            return self._workspace_from_row(row) if row is not None else None
        finally:
            conn.close()

    def register_workspace(
        self,
        *,
        name: str,
        root_path: Path | str,
        is_git_repo: bool,
        default_branch: str | None = None,
        exist_ok: bool = True,
    ) -> dict[str, Any]:
        """Register a workspace atomically; raises ValueError on duplicate when exist_ok=False."""
        canonical = self.canonical_root(root_path)
        with self._tx() as conn:
            existing = conn.execute(
                """
                SELECT workspace_id, name, root_path, is_git_repo, default_branch,
                       created_at, updated_at
                FROM workspaces WHERE root_path = ?
                """,
                (canonical,),
            ).fetchone()
            if existing is not None:
                if not exist_ok:
                    raise ValueError(f"Workspace already registered: {canonical}")
                return self._workspace_from_row(existing)
            workspace_id = new_id("ws")
            now = utc_now().isoformat()
            conn.execute(
                """
                INSERT INTO workspaces (
                    workspace_id, name, root_path, is_git_repo, default_branch,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    name,
                    canonical,
                    int(is_git_repo),
                    default_branch,
                    now,
                    now,
                ),
            )
            return {
                "workspace_id": workspace_id,
                "name": name,
                "root_path": canonical,
                "is_git_repo": bool(is_git_repo),
                "default_branch": default_branch,
                "created_at": now,
                "updated_at": now,
            }

    def delete_workspace(self, workspace_id: str) -> bool:
        """Remove a workspace registry row only; disk files and runs stay untouched."""
        with self._tx() as conn:
            cursor = conn.execute(
                "DELETE FROM workspaces WHERE workspace_id = ?", (workspace_id,)
            )
            return cursor.rowcount > 0

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _next_event_seq(self, conn: sqlite3.Connection, run_id: str) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(event_seq), 0) AS max_seq FROM events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return int(row["max_seq"]) + 1

    def _insert_event(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        stage: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
        state_revision: int,
    ) -> RunEvent:
        evt = RunEvent(
            event_seq=self._next_event_seq(conn, run_id),
            run_id=run_id,
            stage=stage,
            event_type=event_type,
            actor=actor,
            payload=payload,
            state_revision=state_revision,
        )
        conn.execute(
            """
            INSERT INTO events (
                run_id, event_seq, event_id, stage, event_type, actor,
                payload_json, state_revision, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evt.run_id,
                evt.event_seq,
                evt.event_id,
                evt.stage,
                evt.event_type,
                evt.actor,
                json.dumps(evt.payload, ensure_ascii=False, sort_keys=True),
                evt.state_revision,
                evt.created_at.isoformat(),
            ),
        )
        return evt

    def append_event_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        stage: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
        state_revision: int,
    ) -> RunEvent:
        """Append an event inside an active transaction."""
        return self._insert_event(
            conn,
            run_id=run_id,
            stage=stage,
            event_type=event_type,
            actor=actor,
            payload=payload,
            state_revision=state_revision,
        )

    def promote_workflow_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        cur_rev: int,
        workflow_name: str,
        status: RunStatus,
        budget_policy: BudgetPolicy,
        actor: str,
        payload: dict[str, Any],
    ) -> int:
        """Promote a run's bound workflow and budget policy inside a transaction."""
        new_rev = cur_rev + 1
        conn.execute(
            """
            UPDATE runs
            SET workflow_name = ?, status = ?, budget_policy_json = ?,
                state_revision = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (
                workflow_name,
                status.value,
                budget_policy.model_dump_json(),
                new_rev,
                utc_now().isoformat(),
                run_id,
            ),
        )
        self.append_event_in_tx(
            conn,
            run_id=run_id,
            stage="graph",
            event_type="run.workflow_promoted",
            actor=actor,
            payload=payload,
            state_revision=new_rev,
        )
        return new_rev

    def update_status_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        cur_rev: int,
        status: RunStatus,
        stage: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> int:
        """Set runs.status and append the status event inside an active transaction."""
        new_rev = cur_rev + 1
        conn.execute(
            """
            UPDATE runs
            SET status = ?, state_revision = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (status.value, new_rev, utc_now().isoformat(), run_id),
        )
        self._insert_event(
            conn,
            run_id=run_id,
            stage=stage,
            event_type=event_type,
            actor=actor,
            payload=payload,
            state_revision=new_rev,
        )
        return new_rev

    def update_plan_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        cur_rev: int,
        mutator: Callable[[TaskPlan], TaskPlan],
        stage: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> int:
        """Transform stored TaskPlan and append an audit event inside an active tx."""
        row = self._get_run_row(conn, run_id)
        if not row["plan_json"]:
            raise NotFoundError(f"Run {run_id} has no TaskPlan")
        plan = TaskPlan.model_validate_json(row["plan_json"])
        updated = mutator(plan)
        new_rev = self._bump_run_field(
            conn,
            run_id=run_id,
            column="plan_json",
            value=updated.model_dump_json(),
            cur_rev=cur_rev,
        )
        self._insert_event(
            conn,
            run_id=run_id,
            stage=stage,
            event_type=event_type,
            actor=actor,
            payload=payload,
            state_revision=new_rev,
        )
        return new_rev

    def append_event(
        self,
        *,
        run_id: str,
        stage: str,
        event_type: str,
        actor: str,
        payload: dict[str, Any] | None = None,
        expected_state_revision: int | None = None,
    ) -> RunEvent:
        """Atomically record a non-mutating audit/trace event for a run."""
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            cur_rev = int(row["state_revision"])
            if expected_state_revision is not None and cur_rev != expected_state_revision:
                raise ConcurrencyConflictError(
                    f"Run {run_id} changed while recording {event_type}"
                )
            return self._insert_event(
                conn,
                run_id=run_id,
                stage=stage,
                event_type=event_type,
                actor=actor,
                payload=payload or {},
                state_revision=cur_rev,
            )

    def _get_run_row(self, conn: sqlite3.Connection, run_id: str) -> sqlite3.Row:
        row = cast(
            sqlite3.Row | None,
            conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone(),
        )
        if row is None:
            raise NotFoundError(f"Unknown run_id: {run_id}")
        return row

    def create_run(
        self,
        *,
        title: str,
        mode: RunMode = RunMode.EXECUTION,
        budget_policy: BudgetPolicy | None = None,
        run_id: str | None = None,
        actor: str = "system",
        workflow_name: str = "product_blueprint",
        provider_config: dict[str, Any] | None = None,
        execution_drivers: dict[str, Any] | None = None,
        workspace_root: Path | str | None = None,
        workspace_id: str | None = None,
        workspace_mode: str = "brownfield",
        task_type: str = "feature",
        base_ref: str | None = None,
        scope_paths: Sequence[str] | None = None,
        hermes_turn_fence: tuple[str, int, int] | None = None,
    ) -> str:
        rid = run_id or new_id("run")
        policy = budget_policy or BudgetPolicy()
        ledger = BudgetLedger()
        now = utc_now().isoformat()
        provider_json = (
            json.dumps(provider_config, ensure_ascii=False, sort_keys=True)
            if provider_config is not None
            else None
        )
        ws_root = str(Path(workspace_root).resolve()) if workspace_root is not None else None
        cleaned_scope = [str(item) for item in (scope_paths or [])]
        scope_json = json.dumps(cleaned_scope, ensure_ascii=False) if cleaned_scope else None
        with self._tx() as conn:
            if hermes_turn_fence is not None:
                h_tid, h_gen, h_seq = hermes_turn_fence
                self._assert_hermes_turn_fresh_in_tx(
                    conn,
                    h_tid,
                    expected_generation=h_gen,
                    expected_prev_seq=h_seq,
                )
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, title, mode, status, state_revision,
                    budget_policy_json, budget_ledger_json,
                    spec_json, plan_json, design_json,
                    workflow_name, provider_config_json, execution_drivers_json, workspace_root,
                    workspace_id, workspace_mode, task_type, base_ref, scope_paths_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    title,
                    mode.value,
                    RunStatus.CREATED.value,
                    1,
                    policy.model_dump_json(),
                    ledger.model_dump_json(),
                    workflow_name,
                    provider_json,
                    json.dumps(execution_drivers) if execution_drivers is not None else None,
                    ws_root,
                    workspace_id,
                    workspace_mode,
                    task_type,
                    base_ref,
                    scope_json,
                    now,
                    now,
                ),
            )
            self._insert_event(
                conn,
                run_id=rid,
                stage="system",
                event_type="run.created",
                actor=actor,
                payload={
                    "title": title,
                    "mode": mode.value,
                    "workflow_name": workflow_name,
                    "workspace_root": ws_root,
                    "workspace_id": workspace_id,
                    "workspace_mode": workspace_mode,
                    "task_type": task_type,
                    "base_ref": base_ref,
                    "scope_paths": cleaned_scope,
                },
                state_revision=1,
            )
        return rid

    def _bump_run_field(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        column: str,
        value: str,
        cur_rev: int,
    ) -> int:
        allowed = {"status", "spec_json", "plan_json", "design_json", "budget_ledger_json"}
        if column not in allowed:
            raise ValueError(f"Unsupported run column update: {column}")
        if column in _ARTIFACT_TARGETS:
            self._preserve_legacy_approval(conn, run_id, _ARTIFACT_TARGETS[column])
        new_rev = cur_rev + 1
        conn.execute(
            f"UPDATE runs SET {column} = ?, state_revision = ?, updated_at = ? WHERE run_id = ?",
            (value, new_rev, utc_now().isoformat(), run_id),
        )
        return new_rev

    @staticmethod
    def _check_revision(current: int, expected: int | None) -> None:
        if expected is not None and current != expected:
            raise ConcurrencyConflictError(
                f"State revision mismatch: expected {expected}, got {current}"
            )

    def get_run(
        self, run_id: str, *, expected_revision: int | None = None,
        include_approval_baselines: bool = False,
    ) -> dict[str, Any]:
        conn = self._connect()
        try:
            if include_approval_baselines:
                conn.execute("BEGIN")
            row = self._get_run_row(conn, run_id)
            self._check_revision(int(row["state_revision"]), expected_revision)
            snapshot = self._snapshot_from_row(row)
            if include_approval_baselines:
                baselines: dict[ApprovalTarget, ApprovalArtifact | None] = {}
                approved = {}
                for target, (column, _, id_field) in _APPROVAL_ARTIFACTS.items():
                    artifact = snapshot[column.removesuffix("_json")]
                    approved[target] = artifact is not None and self._is_approved(
                        conn, run_id, target, getattr(artifact, id_field), artifact.content_hash
                    )
                    approval = self._latest_artifact_approval(conn, run_id, target)
                    if approval is not None:
                        baselines[target] = (
                            self._matching_artifact(target, approval, approval["artifact_json"])
                            or self._matching_artifact(target, approval, row[column])
                            or self._matching_archived_artifact(conn, run_id, target, approval)
                        )
                snapshot["approval_baselines"] = baselines
                snapshot["artifact_approved"] = approved
            return snapshot
        finally:
            conn.close()

    def get_run_in_tx(self, conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
        """Return the run snapshot as read inside an already open transaction."""
        return self._snapshot_from_row(self._get_run_row(conn, run_id))

    @staticmethod
    def _snapshot_from_row(row: sqlite3.Row) -> dict[str, Any]:
        spec = GoalSpec.model_validate_json(row["spec_json"]) if row["spec_json"] else None
        plan = TaskPlan.model_validate_json(row["plan_json"]) if row["plan_json"] else None
        design = (
            DesignSpec.model_validate_json(row["design_json"]) if row["design_json"] else None
        )
        return {
            "run_id": row["run_id"],
            "title": row["title"],
            "mode": RunMode(row["mode"]),
            "status": RunStatus(row["status"]),
            "state_revision": int(row["state_revision"]),
            "budget_policy": BudgetPolicy.model_validate_json(row["budget_policy_json"]),
            "budget_ledger": BudgetLedger.model_validate_json(row["budget_ledger_json"]),
            "spec": spec,
            "design": design,
            "plan": plan,
            "workflow_name": row["workflow_name"],
            "provider_config": (
                json.loads(row["provider_config_json"]) if row["provider_config_json"] else None
            ),
            "execution_drivers": (
                json.loads(row["execution_drivers_json"]) if row["execution_drivers_json"] else None
            ),
            "workspace_root": row["workspace_root"],
            "workspace_id": row["workspace_id"],
            "workspace_mode": row["workspace_mode"] or "brownfield",
            "task_type": row["task_type"] or "feature",
            "base_ref": row["base_ref"],
            "scope_paths": (
                json.loads(row["scope_paths_json"]) if row["scope_paths_json"] else []
            ),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def set_run_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        expected_revision: int | None = None,
        actor: str = "chronos",
        stage: str = "system",
        detail: dict[str, Any] | None = None,
    ) -> int:
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            cur_rev = int(row["state_revision"])
            if expected_revision is not None and cur_rev != expected_revision:
                raise ConcurrencyConflictError(
                    f"Revision mismatch: expected {expected_revision}, got {cur_rev}"
                )
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="status",
                value=status.value,
                cur_rev=cur_rev,
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage=stage,
                event_type="run.status_changed",
                actor=actor,
                payload={"from": row["status"], "to": status.value, **(detail or {})},
                state_revision=new_rev,
            )
            return new_rev

    def save_spec(
        self,
        run_id: str,
        spec: GoalSpec,
        *,
        actor: str = "align",
        expected_revision: int | None = None,
        approval: ApprovalRecord | None = None,
        extra_events: Sequence[tuple[str, str, dict[str, Any]]] = (),
    ) -> int:
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            cur_rev = int(row["state_revision"])
            self._check_revision(cur_rev, expected_revision)
            return self.save_spec_in_tx(
                conn,
                run_id=run_id,
                spec=spec,
                actor=actor,
                cur_rev=cur_rev,
                approval=approval,
                extra_events=extra_events,
            )

    def save_spec_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        spec: GoalSpec,
        actor: str,
        cur_rev: int,
        approval: ApprovalRecord | None = None,
        extra_events: Sequence[tuple[str, str, dict[str, Any]]] = (),
    ) -> int:
        """Persist a GoalSpec, its audit events, and any approval in one transaction."""
        new_rev = self._bump_run_field(
            conn,
            run_id=run_id,
            column="spec_json",
            value=spec.model_dump_json(),
            cur_rev=cur_rev,
        )
        self._insert_event(
            conn,
            run_id=run_id,
            stage="align",
            event_type="spec.saved",
            actor=actor,
            payload={
                "spec_id": spec.spec_id,
                "version": spec.version,
                "content_hash": spec.content_hash,
                "status": spec.status.value,
            },
            state_revision=new_rev,
        )
        for stage, event_type, payload in extra_events:
            self._insert_event(
                conn,
                run_id=run_id,
                stage=stage,
                event_type=event_type,
                actor=actor,
                payload=payload,
                state_revision=new_rev,
            )
        if approval is not None:
            return self._record_approval(conn, approval, new_rev)
        return new_rev

    def save_design(
        self,
        run_id: str,
        design: DesignSpec,
        *,
        actor: str = "design",
        expected_revision: int | None = None,
        approval: ApprovalRecord | None = None,
    ) -> int:
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            cur_rev = int(row["state_revision"])
            self._check_revision(cur_rev, expected_revision)
            return self.save_design_in_tx(
                conn,
                run_id=run_id,
                design=design,
                actor=actor,
                cur_rev=cur_rev,
                approval=approval,
            )

    def save_design_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        design: DesignSpec,
        actor: str,
        cur_rev: int,
        approval: ApprovalRecord | None = None,
    ) -> int:
        """Persist a DesignSpec, its audit event, and any approval in one transaction."""
        new_rev = self._bump_run_field(
            conn,
            run_id=run_id,
            column="design_json",
            value=design.model_dump_json(),
            cur_rev=cur_rev,
        )
        self._insert_event(
            conn,
            run_id=run_id,
            stage="design",
            event_type="design.saved",
            actor=actor,
            payload={
                "design_id": design.design_id,
                "version": design.version,
                "content_hash": design.content_hash,
                "module_count": len(design.modules),
                "status": design.status.value,
            },
            state_revision=new_rev,
        )
        if approval is not None:
            return self._record_approval(conn, approval, new_rev)
        return new_rev

    def save_plan(self, run_id: str, plan: TaskPlan, *, actor: str = "orchestrate") -> int:
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="plan_json",
                value=plan.model_dump_json(),
                cur_rev=int(row["state_revision"]),
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage="orchestrate",
                event_type="plan.saved",
                actor=actor,
                payload={
                    "plan_id": plan.plan_id,
                    "version": plan.version,
                    "content_hash": plan.content_hash,
                    "task_count": len(plan.tasks),
                },
                state_revision=new_rev,
            )
            return new_rev

    def reserve_llm_call(self, run_id: str, *, actor: str, purpose: str) -> BudgetLedger:
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            policy = BudgetPolicy.model_validate_json(row["budget_policy_json"])
            ledger = BudgetLedger.model_validate_json(row["budget_ledger_json"])
            updated = ledger.reserve(policy)
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="budget_ledger_json",
                value=updated.model_dump_json(),
                cur_rev=int(row["state_revision"]),
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage="budget",
                event_type="budget.reserved",
                actor=actor,
                payload={"purpose": purpose, "reserved": updated.llm_calls_reserved},
                state_revision=new_rev,
            )
            return updated

    def settle_llm_call(
        self,
        run_id: str,
        *,
        actor: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        unknown: bool = False,
        cancelled: bool = False,
    ) -> BudgetLedger:
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            ledger = BudgetLedger.model_validate_json(row["budget_ledger_json"])
            if cancelled:
                if ledger.llm_calls_reserved == 0:
                    raise ValueError("Cannot release budget without an active reservation")
                updated = ledger.model_copy(
                    update={"llm_calls_reserved": ledger.llm_calls_reserved - 1}
                )
            else:
                updated = ledger.settle(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    reasoning_tokens=reasoning_tokens,
                    unknown=unknown,
                )
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="budget_ledger_json",
                value=updated.model_dump_json(),
                cur_rev=int(row["state_revision"]),
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage="budget",
                event_type="budget.released" if cancelled else "budget.settled",
                actor=actor,
                payload={
                    "used": updated.llm_calls_used,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "cache_write_tokens": cache_write_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "unknown": unknown,
                },
                state_revision=new_rev,
            )
            return updated

    def record_external_llm_usage(
        self,
        run_id: str,
        *,
        actor: str,
        purpose: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> bool:
        """Record external-harness LLM usage monotonically; return True if budget was exceeded."""
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            policy = BudgetPolicy.model_validate_json(row["budget_policy_json"])
            ledger = BudgetLedger.model_validate_json(row["budget_ledger_json"])
            over_budget = not ledger.can_reserve(policy)
            updated = ledger.model_copy(
                update={
                    "llm_calls_used": ledger.llm_calls_used + 1,
                    "input_tokens": ledger.input_tokens + max(0, input_tokens),
                    "output_tokens": ledger.output_tokens + max(0, output_tokens),
                    "cache_read_tokens": ledger.cache_read_tokens + max(0, cache_read_tokens),
                    "cache_write_tokens": ledger.cache_write_tokens + max(0, cache_write_tokens),
                    "reasoning_tokens": ledger.reasoning_tokens + max(0, reasoning_tokens),
                }
            )
            if (
                policy.max_total_tokens is not None
                and updated.total_tokens > policy.max_total_tokens
            ):
                over_budget = True
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="budget_ledger_json",
                value=updated.model_dump_json(),
                cur_rev=int(row["state_revision"]),
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage="budget",
                event_type="budget.settled",
                actor=actor,
                payload={
                    "purpose": purpose,
                    "used": updated.llm_calls_used,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "cache_write_tokens": cache_write_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "over_budget": over_budget,
                },
                state_revision=new_rev,
            )
            return over_budget

    def acquire_task_lease(self, run_id: str, task_id: str, *, actor: str = "chronos") -> TaskNode:
        """Atomically transition a task to RUNNING with an incremented lease_generation."""
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            if not row["plan_json"]:
                raise NotFoundError(f"Run {run_id} has no TaskPlan")
            plan = TaskPlan.model_validate_json(row["plan_json"])
            updated_tasks: list[TaskNode] = []
            leased_task: TaskNode | None = None
            for task in plan.tasks:
                if task.task_id == task_id:
                    if task.status not in (TaskStatus.WAITING, TaskStatus.READY):
                        raise ConcurrencyConflictError(
                            f"Task {task_id} cannot acquire lease from status {task.status.value}"
                        )
                    leased_task = task.model_copy(
                        update={
                            "status": TaskStatus.RUNNING,
                            "attempt": task.attempt + 1,
                            "lease_generation": task.lease_generation + 1,
                        }
                    )
                    updated_tasks.append(leased_task)
                else:
                    updated_tasks.append(task)
            if leased_task is None:
                raise NotFoundError(f"Task {task_id} not found in run {run_id}")
            new_plan = plan.model_copy(update={"tasks": updated_tasks})
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="plan_json",
                value=new_plan.model_dump_json(),
                cur_rev=int(row["state_revision"]),
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage="orchestrate",
                event_type="task.leased",
                actor=actor,
                payload={
                    "task_id": task_id,
                    "attempt": leased_task.attempt,
                    "lease_generation": leased_task.lease_generation,
                },
                state_revision=new_rev,
            )
            return leased_task

    def update_task_with_lease(
        self,
        run_id: str,
        task_id: str,
        *,
        expected_lease_generation: int,
        mutator: Callable[[TaskNode], TaskNode],
        actor: str,
        event_type: str,
        reject_if_run_inactive: bool = False,
    ) -> TaskNode:
        """Update task state only if the caller still holds the active lease_generation."""
        with self._tx() as conn:
            row = self._get_run_row(conn, run_id)
            if reject_if_run_inactive and row["status"] in (
                RunStatus.PAUSED.value,
                RunStatus.CANCELLED.value,
            ):
                raise ConcurrencyConflictError(
                    f"Run {run_id} is {row['status']}; refusing {event_type} for {task_id}"
                )
            if not row["plan_json"]:
                raise NotFoundError(f"Run {run_id} has no TaskPlan")
            plan = TaskPlan.model_validate_json(row["plan_json"])
            updated_tasks: list[TaskNode] = []
            target_after: TaskNode | None = None
            for task in plan.tasks:
                if task.task_id == task_id:
                    if task.lease_generation != expected_lease_generation:
                        raise ConcurrencyConflictError(
                            f"Stale lease for {task_id}: expected "
                            f"{expected_lease_generation}, active {task.lease_generation}"
                        )
                    target_after = mutator(task)
                    updated_tasks.append(target_after)
                else:
                    updated_tasks.append(task)
            if target_after is None:
                raise NotFoundError(f"Task {task_id} not found in run {run_id}")
            new_plan = plan.model_copy(update={"tasks": updated_tasks})
            new_rev = self._bump_run_field(
                conn,
                run_id=run_id,
                column="plan_json",
                value=new_plan.model_dump_json(),
                cur_rev=int(row["state_revision"]),
            )
            self._insert_event(
                conn,
                run_id=run_id,
                stage="orchestrate",
                event_type=event_type,
                actor=actor,
                payload={
                    "task_id": task_id,
                    "status": target_after.status.value,
                    "lease_generation": target_after.lease_generation,
                },
                state_revision=new_rev,
            )
            return target_after

    def record_approval(
        self, record: ApprovalRecord, *, expected_revision: int | None = None
    ) -> int:
        with self._tx() as conn:
            row = self._get_run_row(conn, record.run_id)
            cur_rev = int(row["state_revision"])
            self._check_revision(cur_rev, expected_revision)
            return self._record_approval(conn, record, cur_rev)

    def record_approval_in_tx(
        self, conn: sqlite3.Connection, record: ApprovalRecord, *, cur_rev: int
    ) -> int:
        """Record an approval and bump the run revision inside an open transaction."""
        return self._record_approval(conn, record, cur_rev)

    @staticmethod
    def _latest_artifact_approval(
        conn: sqlite3.Connection, run_id: str, target: ApprovalTarget
    ) -> sqlite3.Row | None:
        return cast(sqlite3.Row | None, conn.execute(
            """
            SELECT a.approval_id, a.target_id, a.target_hash, s.artifact_json
            FROM approvals a LEFT JOIN approval_artifacts s USING (approval_id)
            WHERE a.run_id = ? AND a.target = ? AND a.decision IN (?, ?)
            ORDER BY a.rowid DESC LIMIT 1
            """,
            (run_id, target, *_APPROVED_DECISIONS),
        ).fetchone())

    @staticmethod
    def _matching_artifact(
        target: ApprovalTarget, approval: sqlite3.Row | ApprovalRecord, raw: str | None
    ) -> ApprovalArtifact | None:
        if raw is None:
            return None
        _, model, id_field = _APPROVAL_ARTIFACTS[target]
        try:
            artifact = model.model_validate_json(raw)
        except ValidationError:
            return None
        target_id, target_hash = (
            (approval.target_id, approval.target_hash) if isinstance(approval, ApprovalRecord)
            else (approval["target_id"], approval["target_hash"])
        )
        if getattr(artifact, id_field) == target_id and artifact.content_hash == target_hash:
            return artifact
        return None

    def _matching_archived_artifact(
        self, conn: sqlite3.Connection, run_id: str, target: ApprovalTarget, approval: sqlite3.Row
    ) -> ApprovalArtifact | None:
        rows = conn.execute(
            """
            SELECT s.artifact_json FROM approvals a JOIN approval_artifacts s USING (approval_id)
            WHERE a.run_id = ? AND a.target = ? AND a.target_id = ? AND a.target_hash = ?
              AND a.approval_id != ?
            ORDER BY a.rowid DESC
            """,
            (
                run_id, target, approval["target_id"], approval["target_hash"],
                approval["approval_id"],
            ),
        )
        for row in rows:
            artifact = self._matching_artifact(target, approval, row["artifact_json"])
            if artifact is not None:
                return artifact
        return None

    def _preserve_legacy_approval(
        self, conn: sqlite3.Connection, run_id: str, target: ApprovalTarget
    ) -> None:
        approval = self._latest_artifact_approval(conn, run_id, target)
        if approval is None or approval["artifact_json"] is not None:
            return
        column, _, _ = _APPROVAL_ARTIFACTS[target]
        raw = self._get_run_row(conn, run_id)[column]
        if self._matching_artifact(target, approval, raw) is not None:
            conn.execute(
                "INSERT INTO approval_artifacts (approval_id, artifact_json) VALUES (?, ?)",
                (approval["approval_id"], raw),
            )

    def _record_approval(
        self, conn: sqlite3.Connection, record: ApprovalRecord, cur_rev: int
    ) -> int:
        new_rev = cur_rev + 1
        conn.execute(
            """
            INSERT INTO approvals (
                approval_id, run_id, target, target_id, target_hash,
                commit_sha, approver, decision, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.approval_id,
                record.run_id,
                record.target.value,
                record.target_id,
                record.target_hash,
                record.commit_sha,
                record.approver,
                record.decision.value,
                record.reason,
                record.created_at.isoformat(),
            ),
        )
        conn.execute(
            "UPDATE runs SET state_revision = ?, updated_at = ? WHERE run_id = ?",
            (new_rev, utc_now().isoformat(), record.run_id),
        )
        if record.target in _APPROVAL_ARTIFACTS and record.decision in _APPROVED_DECISIONS:
            column, _, _ = _APPROVAL_ARTIFACTS[record.target]
            raw = self._get_run_row(conn, record.run_id)[column]
            if self._matching_artifact(record.target, record, raw) is not None:
                conn.execute(
                    "INSERT INTO approval_artifacts (approval_id, artifact_json) VALUES (?, ?)",
                    (record.approval_id, raw),
                )
        self._insert_event(
            conn,
            run_id=record.run_id,
            stage="gate",
            event_type="approval.recorded",
            actor=record.approver,
            payload={
                "approval_id": record.approval_id,
                "target": record.target.value,
                "target_id": record.target_id,
                "target_hash": record.target_hash,
                "commit_sha": record.commit_sha,
                "decision": record.decision.value,
            },
            state_revision=new_rev,
        )
        return new_rev

    def is_approved(
        self,
        *,
        run_id: str,
        target: ApprovalTarget,
        target_id: str,
        target_hash: str,
        commit_sha: str | None = None,
    ) -> bool:
        """Return True if the latest matching approval for the hash/commit is approved."""
        conn = self._connect()
        try:
            return self._is_approved(conn, run_id, target, target_id, target_hash, commit_sha)
        finally:
            conn.close()

    def latest_approval_rowid(
        self,
        *,
        run_id: str,
        target: ApprovalTarget,
        target_id: str,
        target_hash: str,
    ) -> int | None:
        """Return the latest approved rowid for the exact artifact hash, or None."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT rowid, decision FROM approvals
                WHERE run_id = ? AND target = ? AND target_id = ? AND target_hash = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (run_id, target, target_id, target_hash),
            ).fetchone()
            if row is None or row["decision"] not in _APPROVED_DECISIONS:
                return None
            return int(row["rowid"])
        finally:
            conn.close()

    @staticmethod
    def _is_approved(
        conn: sqlite3.Connection, run_id: str, target: ApprovalTarget,
        target_id: str, target_hash: str, commit_sha: str | None = None,
    ) -> bool:
        row = conn.execute(
            """
            SELECT decision FROM approvals
            WHERE run_id = ? AND target = ? AND target_id = ? AND target_hash = ?
              AND (? IS NULL OR commit_sha = ?)
            ORDER BY rowid DESC LIMIT 1
            """,
            (run_id, target, target_id, target_hash, commit_sha, commit_sha),
        ).fetchone()
        return bool(row is not None and row["decision"] in _APPROVED_DECISIONS)

    def list_runs(
        self,
        *,
        limit: int | None = 50,
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
        unbound_only: bool = False,
        workspace_mode: str | None = None,
        task_type: str | None = None,
        include_archived: bool = True,
    ) -> list[dict[str, Any]]:
        """List runs newest-first with optional Scope/Type/archive filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if unbound_only:
            clauses.append("r.workspace_id IS NULL AND r.workspace_root IS NULL")
        if workspace_id is not None:
            clauses.append(
                "(r.workspace_id = ? OR (r.workspace_id IS NULL AND r.workspace_root = "
                "(SELECT root_path FROM workspaces WHERE workspace_id = ?)))"
            )
            params.extend((workspace_id, workspace_id))
        if workspace_root is not None:
            clauses.append("r.workspace_root = ?")
            params.append(self.canonical_root(workspace_root))
        if workspace_mode is not None:
            clauses.append("r.workspace_mode = ?")
            params.append(workspace_mode)
        if task_type is not None:
            clauses.append("r.task_type = ?")
            params.append(task_type)
        if not include_archived:
            clauses.append("r.status != ?")
            params.append(RunStatus.CANCELLED.value)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        limit_sql = "LIMIT ?" if limit is not None else ""
        if limit is not None:
            params.append(limit)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT r.run_id, r.title, r.mode, r.status, r.state_revision, r.workflow_name,
                       r.created_at, r.updated_at, r.workspace_id, r.workspace_mode,
                       r.task_type, r.workspace_root,
                       COALESCE(w.name, wr.name) AS workspace_name
                FROM runs AS r
                LEFT JOIN workspaces AS w ON w.workspace_id = r.workspace_id
                LEFT JOIN workspaces AS wr
                  ON r.workspace_id IS NULL AND wr.root_path = r.workspace_root
                {where}ORDER BY r.rowid DESC {limit_sql}
                """,
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def active_worktree_paths(self) -> list[str]:
        """Return distinct non-empty task worktree paths on non-archived runs."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT plan_json FROM runs WHERE status != ? AND plan_json IS NOT NULL",
                (RunStatus.CANCELLED.value,),
            ).fetchall()
        finally:
            conn.close()
        paths: list[str] = []
        seen: set[str] = set()
        for row in rows:
            try:
                data = json.loads(row["plan_json"])
            except json.JSONDecodeError:
                continue
            for task in data.get("tasks") or ():
                raw = task.get("worktree_path")
                if isinstance(raw, str) and raw.strip() and raw not in seen:
                    seen.add(raw)
                    paths.append(raw)
        return paths

    def board_fingerprint(self, *, workspace_id: str | None = None) -> tuple[Any, ...]:
        """Lightweight SQLite change token for board SSE polling without full replay."""
        conn = self._connect()
        try:
            run_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COALESCE(MAX(rowid), 0) AS max_rowid,
                       COALESCE(SUM(state_revision), 0) AS rev_sum,
                       COALESCE(MAX(updated_at), '') AS max_updated
                FROM runs
                """
            ).fetchone()
            ev_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(rowid), 0) AS max_rowid FROM events"
            ).fetchone()
            ap_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(rowid), 0) AS max_rowid FROM approvals"
            ).fetchone()
            ws_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COALESCE(MAX(rowid), 0) AS max_rowid,
                       COALESCE(MAX(updated_at), '') AS max_updated
                FROM workspaces
                """
            ).fetchone()
            return (
                workspace_id,
                int(run_row["cnt"]),
                int(run_row["max_rowid"]),
                int(run_row["rev_sum"]),
                str(run_row["max_updated"]),
                int(ev_row["cnt"]),
                int(ev_row["max_rowid"]),
                int(ap_row["cnt"]),
                int(ap_row["max_rowid"]),
                int(ws_row["cnt"]),
                int(ws_row["max_rowid"]),
                str(ws_row["max_updated"]),
            )
        finally:
            conn.close()

    def lookup_command(
        self,
        *,
        operation_id: str,
        run_id: str,
        action: str,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Return a previously recorded command result, enforcing operation identity.

        Reusing an ``operation_id`` for a different run, action, or payload is a
        conflict rather than a silent replay of unrelated work.
        """
        conn = self._connect()
        try:
            existing = conn.execute(
                """
                SELECT run_id, action, payload_json, result_json
                FROM commands WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()
        finally:
            conn.close()
        if existing is None:
            return None
        self._assert_command_identity(
            existing,
            operation_id=operation_id,
            run_id=run_id,
            action=action,
            payload=payload,
        )
        result: dict[str, Any] = json.loads(existing["result_json"])
        return {**result, "deduplicated": True}

    @staticmethod
    def _assert_command_identity(
        existing: sqlite3.Row,
        *,
        operation_id: str,
        run_id: str,
        action: str,
        payload: dict[str, Any],
    ) -> None:
        canonical_payload = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        recorded = (
            str(existing["run_id"]),
            str(existing["action"]),
            str(existing["payload_json"]),
        )
        if recorded != (run_id, action, canonical_payload):
            raise ConcurrencyConflictError(
                f"operation_id '{operation_id}' was already used for "
                f"action '{existing['action']}' on run '{existing['run_id']}' "
                "with a different payload"
            )

    def apply_idempotent_command(
        self,
        *,
        operation_id: str,
        run_id: str,
        actor: str,
        action: str,
        expected_state_revision: int | None,
        payload: dict[str, Any],
        handler: Callable[[sqlite3.Connection, int], dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute a console/CLI command once per operation_id and enforce state_revision."""
        canonical_payload = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._tx() as conn:
            existing = conn.execute(
                """
                SELECT run_id, action, payload_json, result_json
                FROM commands WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()
            if existing is not None:
                self._assert_command_identity(
                    existing,
                    operation_id=operation_id,
                    run_id=run_id,
                    action=action,
                    payload=payload,
                )
                result: dict[str, Any] = json.loads(existing["result_json"])
                return {**result, "deduplicated": True}

            row = self._get_run_row(conn, run_id)
            cur_rev = int(row["state_revision"])
            if expected_state_revision is not None and cur_rev != expected_state_revision:
                raise ConcurrencyConflictError(
                    f"Command {action} rejected: expected revision "
                    f"{expected_state_revision}, got {cur_rev}"
                )

            result = handler(conn, cur_rev)
            conn.execute(
                """
                INSERT INTO commands (
                    operation_id, run_id, actor, action, payload_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    operation_id,
                    run_id,
                    actor,
                    action,
                    canonical_payload,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    utc_now().isoformat(),
                ),
            )
            return {**result, "deduplicated": False}

    def list_events_in_tx(
        self, conn: sqlite3.Connection, run_id: str, *, after_seq: int = 0
    ) -> list[RunEvent]:
        rows = conn.execute(
            """
            SELECT * FROM events
            WHERE run_id = ? AND event_seq > ?
            ORDER BY event_seq ASC
            """,
            (run_id, after_seq),
        ).fetchall()
        return [
            RunEvent(
                event_seq=int(r["event_seq"]),
                event_id=r["event_id"],
                run_id=r["run_id"],
                stage=r["stage"],
                event_type=r["event_type"],
                actor=r["actor"],
                payload=json.loads(r["payload_json"]),
                state_revision=int(r["state_revision"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def list_events(self, run_id: str, *, after_seq: int = 0) -> list[RunEvent]:
        conn = self._connect()
        try:
            return self.list_events_in_tx(conn, run_id, after_seq=after_seq)
        finally:
            conn.close()

    # ------------------------------------------------------------------ Hermes threads

    @classmethod
    def _hermes_scope_key(
        cls,
        *,
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
    ) -> tuple[str, str | None, str | None]:
        cleaned_id = (
            workspace_id.strip()
            if isinstance(workspace_id, str) and workspace_id.strip()
            else None
        )
        canonical_root = cls.canonical_root(workspace_root) if workspace_root is not None else None
        if cleaned_id is not None:
            return f"ws:{cleaned_id}", cleaned_id, canonical_root
        if canonical_root is not None:
            return f"root:{canonical_root}", None, canonical_root
        return "global", None, None

    @staticmethod
    def _hermes_thread_from_row(row: sqlite3.Row) -> HermesThread:
        return HermesThread(
            thread_id=str(row["thread_id"]),
            workspace_id=row["workspace_id"],
            workspace_root=row["workspace_root"],
            title=str(row["title"]),
            pinned=bool(row["pinned"]),
            generation=int(row["generation"]),
            message_count=int(row["message_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _hermes_message_from_row(row: sqlite3.Row) -> HermesMessage:
        raw_runs = json.loads(row["dispatched_runs_json"] or "[]")
        raw_trace = json.loads(row["tool_trace_json"] or "[]")
        raw_usage = json.loads(row["token_usage_json"] or "{}")
        return HermesMessage(
            message_id=str(row["message_id"]),
            thread_id=str(row["thread_id"]),
            seq=int(row["seq"]),
            role=cast(Literal["user", "assistant"], row["role"]),
            content=str(row["content"]),
            dispatched_runs=[HermesDispatchedRun.model_validate(item) for item in raw_runs],
            tool_trace=list(raw_trace) if isinstance(raw_trace, list) else [],
            token_usage={
                str(k): int(v)
                for k, v in (raw_usage.items() if isinstance(raw_usage, dict) else ())
            },
            created_at=row["created_at"],
        )

    def get_or_create_hermes_thread(
        self,
        *,
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
        title: str | None = None,
    ) -> HermesThread:
        """Return the pinned Hermes conversation for a workspace scope, creating it idempotently."""
        scope_key, cleaned_id, canonical_root = self._hermes_scope_key(
            workspace_id=workspace_id,
            workspace_root=workspace_root,
        )
        default_title = title.strip() if isinstance(title, str) and title.strip() else ""
        if not default_title:
            if canonical_root:
                default_title = f"[Hermes] {Path(canonical_root).name}"
            elif cleaned_id:
                default_title = f"[Hermes] {cleaned_id}"
            else:
                default_title = "[Hermes] Global"
        now = utc_now().isoformat()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT t.*, (SELECT COUNT(*) FROM hermes_messages m WHERE m.thread_id = t.thread_id)
                       AS message_count
                FROM hermes_threads AS t
                WHERE t.scope_key = ?
                """,
                (scope_key,),
            ).fetchone()
            if row is not None:
                if canonical_root and not row["workspace_root"]:
                    conn.execute(
                        """
                        UPDATE hermes_threads
                        SET workspace_root = ?, updated_at = ?
                        WHERE thread_id = ?
                        """,
                        (canonical_root, now, row["thread_id"]),
                    )
                    row = conn.execute(
                        """
                        SELECT t.*,
                               (SELECT COUNT(*) FROM hermes_messages m
                                WHERE m.thread_id = t.thread_id) AS message_count
                        FROM hermes_threads AS t
                        WHERE t.thread_id = ?
                        """,
                        (row["thread_id"],),
                    ).fetchone()
                return self._hermes_thread_from_row(row)

            thread_id = new_id("hermes")
            conn.execute(
                """
                INSERT INTO hermes_threads (
                    thread_id, workspace_id, workspace_root, scope_key,
                    title, pinned, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (thread_id, cleaned_id, canonical_root, scope_key, default_title, now, now),
            )
            created = conn.execute(
                """
                SELECT t.*, 0 AS message_count
                FROM hermes_threads AS t
                WHERE t.thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            return self._hermes_thread_from_row(created)

    def get_hermes_thread(self, thread_id: str) -> HermesThread | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT t.*, (SELECT COUNT(*) FROM hermes_messages m WHERE m.thread_id = t.thread_id)
                       AS message_count
                FROM hermes_threads AS t
                WHERE t.thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
            return self._hermes_thread_from_row(row) if row is not None else None
        finally:
            conn.close()

    def list_hermes_threads(
        self,
        *,
        workspace_id: str | None = None,
        limit: int = 50,
    ) -> list[HermesThread]:
        clauses: list[str] = []
        params: list[Any] = []
        if workspace_id is not None:
            clauses.append("t.workspace_id = ?")
            params.append(workspace_id)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        params.append(limit)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT t.*, (SELECT COUNT(*) FROM hermes_messages m WHERE m.thread_id = t.thread_id)
                       AS message_count
                FROM hermes_threads AS t
                {where}ORDER BY t.pinned DESC, t.updated_at DESC, t.rowid DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [self._hermes_thread_from_row(row) for row in rows]
        finally:
            conn.close()

    def _assert_hermes_turn_fresh_in_tx(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        *,
        expected_generation: int,
        expected_prev_seq: int,
    ) -> None:
        thread_row = conn.execute(
            "SELECT generation FROM hermes_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if thread_row is None:
            raise NotFoundError(f"Hermes thread '{thread_id}' not found")
        current_gen = int(thread_row["generation"])
        if current_gen != expected_generation:
            raise ConcurrencyConflictError(
                f"Hermes thread '{thread_id}' generation changed "
                f"(expected {expected_generation}, actual {current_gen})"
            )
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM hermes_messages WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        current_max_seq = int(row["max_seq"])
        if current_max_seq != expected_prev_seq:
            raise ConcurrencyConflictError(
                f"Hermes thread '{thread_id}' advanced concurrently "
                f"(expected seq {expected_prev_seq}, actual {current_max_seq})"
            )

    def assert_hermes_turn_fresh(
        self,
        thread_id: str,
        *,
        expected_generation: int,
        expected_prev_seq: int,
    ) -> None:
        """Verify that a Hermes thread has not reset or advanced before side-effecting dispatch."""
        conn = self._connect()
        try:
            self._assert_hermes_turn_fresh_in_tx(
                conn,
                thread_id,
                expected_generation=expected_generation,
                expected_prev_seq=expected_prev_seq,
            )
        finally:
            conn.close()

    def append_hermes_message(
        self,
        thread_id: str,
        *,
        role: Literal["user", "assistant"],
        content: str,
        dispatched_runs: Sequence[HermesDispatchedRun] = (),
        tool_trace: Sequence[Mapping[str, Any]] = (),
        token_usage: Mapping[str, int] | None = None,
        expected_generation: int | None = None,
        expected_prev_seq: int | None = None,
    ) -> HermesMessage:
        now = utc_now().isoformat()
        message_id = new_id("hmsg")
        runs_json = json.dumps(
            [item.model_dump(mode="json") for item in dispatched_runs],
            ensure_ascii=False,
        )
        trace_json = json.dumps([dict(item) for item in tool_trace], ensure_ascii=False)
        usage_json = json.dumps(
            {str(k): int(v) for k, v in (token_usage or {}).items()},
            ensure_ascii=False,
        )
        with self._tx() as conn:
            thread_row = conn.execute(
                "SELECT generation FROM hermes_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if thread_row is None:
                raise NotFoundError(f"Hermes thread '{thread_id}' not found")
            current_gen = int(thread_row["generation"])
            if expected_generation is not None and current_gen != expected_generation:
                raise ConcurrencyConflictError(
                    f"Hermes thread '{thread_id}' generation changed "
                    f"(expected {expected_generation}, actual {current_gen})"
                )
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM hermes_messages WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            current_max_seq = int(row["max_seq"])
            if expected_prev_seq is not None and current_max_seq != expected_prev_seq:
                raise ConcurrencyConflictError(
                    f"Hermes thread '{thread_id}' advanced concurrently "
                    f"(expected seq {expected_prev_seq}, actual {current_max_seq})"
                )
            next_seq = current_max_seq + 1
            conn.execute(
                """
                INSERT INTO hermes_messages (
                    message_id, thread_id, seq, role, content,
                    dispatched_runs_json, tool_trace_json, token_usage_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    thread_id,
                    next_seq,
                    role,
                    content,
                    runs_json,
                    trace_json,
                    usage_json,
                    now,
                ),
            )
            conn.execute(
                "UPDATE hermes_threads SET updated_at = ? WHERE thread_id = ?",
                (now, thread_id),
            )
            created = conn.execute(
                "SELECT * FROM hermes_messages WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            return self._hermes_message_from_row(created)

    def list_hermes_messages(
        self,
        thread_id: str,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[HermesMessage]:
        params: list[Any] = [thread_id, after_seq]
        limit_sql = ""
        if limit is not None:
            limit_sql = " LIMIT ?"
            params.append(limit)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT * FROM hermes_messages
                WHERE thread_id = ? AND seq > ?
                ORDER BY seq ASC{limit_sql}
                """,
                tuple(params),
            ).fetchall()
            return [self._hermes_message_from_row(row) for row in rows]
        finally:
            conn.close()

    def set_hermes_pending_session_context(
        self,
        thread_id: str,
        context: Mapping[str, Any] | None,
    ) -> None:
        """Persist or clear pending ``session start --workflow auto`` options on a Hermes thread."""
        now = utc_now().isoformat()
        encoded = (
            json.dumps(dict(context), ensure_ascii=False, sort_keys=True)
            if context is not None
            else None
        )
        with self._tx() as conn:
            exists = conn.execute(
                "SELECT 1 FROM hermes_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if exists is None:
                raise NotFoundError(f"Hermes thread '{thread_id}' not found")
            conn.execute(
                """
                UPDATE hermes_threads
                SET pending_session_context_json = ?, updated_at = ?
                WHERE thread_id = ?
                """,
                (encoded, now, thread_id),
            )

    def get_hermes_pending_session_context(self, thread_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT pending_session_context_json FROM hermes_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None or not row["pending_session_context_json"]:
                return None
            parsed = json.loads(row["pending_session_context_json"])
            return dict(parsed) if isinstance(parsed, dict) else None
        finally:
            conn.close()

    def reset_hermes_thread(self, thread_id: str) -> int:
        """Clear all messages in a Hermes thread, incrementing generation to fence stale turns."""
        now = utc_now().isoformat()
        with self._tx() as conn:
            exists = conn.execute(
                "SELECT 1 FROM hermes_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if exists is None:
                raise NotFoundError(f"Hermes thread '{thread_id}' not found")
            cursor = conn.execute(
                "DELETE FROM hermes_messages WHERE thread_id = ?",
                (thread_id,),
            )
            conn.execute(
                """
                UPDATE hermes_threads
                SET generation = generation + 1,
                    pending_session_context_json = NULL,
                    updated_at = ?
                WHERE thread_id = ?
                """,
                (now, thread_id),
            )
            return int(cursor.rowcount)
