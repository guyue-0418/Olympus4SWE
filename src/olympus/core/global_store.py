"""Deterministic SQLite GlobalStore for Olympus projects, Zeus threads, and delegations."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from olympus.core.contracts import (
    DelegationRecord,
    DelegationStatus,
    ProjectRecord,
    ProjectStatus,
    WorkspaceModeName,
    ZeusMessage,
    ZeusThread,
    new_id,
    utc_now,
)


class GlobalStoreError(Exception):
    """Base error raised by GlobalStore persistence operations."""


class ProjectNotFoundError(GlobalStoreError):
    """Raised when a requested project cannot be resolved in GlobalStore."""


class ProjectConflictError(GlobalStoreError):
    """Raised when a project insert violates a uniqueness constraint."""


def resolve_olympus_home(home: Path | str | None = None) -> Path:
    """Resolve Olympus home directory: explicit arg > OLYMPUS_HOME > ~/.olympus."""
    if home is not None:
        return Path(home).expanduser().resolve()
    env_home = os.environ.get("OLYMPUS_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".olympus").resolve()


_GLOBAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL UNIQUE,
    state_dir TEXT NOT NULL UNIQUE,
    context_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    is_git_repo INTEGER NOT NULL DEFAULT 0,
    default_branch TEXT,
    default_workspace_mode TEXT NOT NULL DEFAULT 'brownfield',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS zeus_threads (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 1,
    generation INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS zeus_messages (
    message_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES zeus_threads(thread_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    delegations_json TEXT NOT NULL DEFAULT '[]',
    tool_trace_json TEXT NOT NULL DEFAULT '[]',
    token_usage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(thread_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_zeus_messages_thread
ON zeus_messages (thread_id, seq);

CREATE TABLE IF NOT EXISTS delegations (
    delegation_id TEXT PRIMARY KEY,
    zeus_thread_id TEXT NOT NULL REFERENCES zeus_threads(thread_id) ON DELETE CASCADE,
    zeus_message_id TEXT,
    project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
    kind TEXT NOT NULL,
    objective TEXT NOT NULL,
    constraints_json TEXT NOT NULL DEFAULT '[]',
    depends_on_json TEXT NOT NULL DEFAULT '[]',
    target_hermes_thread_id TEXT,
    dispatched_run_ids_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'dispatched',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_delegations_thread
ON delegations (zeus_thread_id, created_at);

CREATE INDEX IF NOT EXISTS idx_delegations_project
ON delegations (project_id);
"""


def open_sqlite_readonly(db_path: Path | str, *, timeout: float = 5.0) -> sqlite3.Connection:
    """Open an existing SQLite DB in read-only mode without creating WAL sidecars when idle."""
    resolved = Path(db_path).expanduser().resolve()
    wal_path = Path(f"{resolved}-wal")
    shm_path = Path(f"{resolved}-shm")
    try:
        has_wal = wal_path.stat().st_size > 0
    except FileNotFoundError:
        has_wal = False
    has_shm = shm_path.exists()

    def _connect_uri(uri: str) -> sqlite3.Connection:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        return conn

    base_uri = resolved.as_uri()
    if not has_wal and not has_shm:
        return _connect_uri(f"{base_uri}?mode=ro&immutable=1")

    try:
        return _connect_uri(f"{base_uri}?mode=ro")
    except sqlite3.OperationalError:
        try:
            still_has_wal = wal_path.stat().st_size > 0
        except FileNotFoundError:
            still_has_wal = False
        if not still_has_wal:
            return _connect_uri(f"{base_uri}?mode=ro&immutable=1")
        raise


class GlobalStore:
    """Durable SQLite registry for global projects, Zeus threads, messages, and delegations."""

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        if not read_only:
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
            self._migrate_legacy_tables(conn)
            conn.executescript(_GLOBAL_SCHEMA_SQL)
            self._migrate_zeus_messages_columns(conn)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_zeus_messages_generation "
                "ON zeus_messages (thread_id, generation, seq)"
            )
        finally:
            conn.close()

    @staticmethod
    def _normalize_legacy_delegation_dict(raw: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        item = dict(raw)
        changed = False
        if "ccos_thread_id" in item and "zeus_thread_id" not in item:
            item["zeus_thread_id"] = item.pop("ccos_thread_id")
            changed = True
        if "ccos_message_id" in item and "zeus_message_id" not in item:
            item["zeus_message_id"] = item.pop("ccos_message_id")
            changed = True
        if "target_zeus_thread_id" in item and "target_hermes_thread_id" not in item:
            item["target_hermes_thread_id"] = item.pop("target_zeus_thread_id")
            changed = True
        if item.get("kind") == "project_zeus":
            item["kind"] = "project_hermes"
            changed = True
        return item, changed

    @classmethod
    def _migrate_legacy_tables(cls, conn: sqlite3.Connection) -> None:
        """Idempotently upgrade legacy ccos_* tables/columns and project_zeus rows."""
        tables = {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        has_legacy_tables = (
            ("ccos_threads" in tables and "zeus_threads" not in tables)
            or ("ccos_messages" in tables and "zeus_messages" not in tables)
        )
        delegation_cols: set[str] = set()
        if "delegations" in tables:
            delegation_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(delegations)").fetchall()
            }
        has_legacy_delegation_cols = bool(
            {"ccos_thread_id", "ccos_message_id", "target_zeus_thread_id"} & delegation_cols
        )
        has_legacy_kinds = False
        if "delegations" in tables:
            row = conn.execute(
                "SELECT 1 FROM delegations WHERE kind = 'project_zeus' LIMIT 1"
            ).fetchone()
            has_legacy_kinds = row is not None

        if not (has_legacy_tables or has_legacy_delegation_cols or has_legacy_kinds):
            return

        conn.execute("BEGIN IMMEDIATE;")
        try:
            if "ccos_threads" in tables and "zeus_threads" not in tables:
                conn.execute("DROP INDEX IF EXISTS idx_ccos_messages_thread")
                conn.execute("DROP INDEX IF EXISTS idx_ccos_messages_generation")
                conn.execute("DROP INDEX IF EXISTS idx_delegations_thread")
                conn.execute("ALTER TABLE ccos_threads RENAME TO zeus_threads")
                tables.add("zeus_threads")
            if "ccos_messages" in tables and "zeus_messages" not in tables:
                conn.execute("DROP INDEX IF EXISTS idx_ccos_messages_thread")
                conn.execute("DROP INDEX IF EXISTS idx_ccos_messages_generation")
                conn.execute("ALTER TABLE ccos_messages RENAME TO zeus_messages")
                tables.add("zeus_messages")

            if "delegations" in tables:
                if "ccos_thread_id" in delegation_cols and "zeus_thread_id" not in delegation_cols:
                    conn.execute("DROP INDEX IF EXISTS idx_delegations_thread")
                    conn.execute(
                        "ALTER TABLE delegations RENAME COLUMN ccos_thread_id TO zeus_thread_id"
                    )
                if (
                    "ccos_message_id" in delegation_cols
                    and "zeus_message_id" not in delegation_cols
                ):
                    conn.execute(
                        "ALTER TABLE delegations RENAME COLUMN ccos_message_id TO zeus_message_id"
                    )
                if (
                    "target_zeus_thread_id" in delegation_cols
                    and "target_hermes_thread_id" not in delegation_cols
                ):
                    conn.execute(
                        "ALTER TABLE delegations "
                        "RENAME COLUMN target_zeus_thread_id TO target_hermes_thread_id"
                    )
                conn.execute(
                    "UPDATE delegations SET kind = 'project_hermes' WHERE kind = 'project_zeus'"
                )

            if "zeus_messages" in tables:
                msg_rows = conn.execute(
                    "SELECT message_id, delegations_json FROM zeus_messages "
                    "WHERE delegations_json IS NOT NULL AND delegations_json != '[]'"
                ).fetchall()
                for msg_row in msg_rows:
                    raw_items = json.loads(str(msg_row["delegations_json"] or "[]"))
                    if not isinstance(raw_items, list):
                        continue
                    updated_items: list[Any] = []
                    any_changed = False
                    for entry in raw_items:
                        if isinstance(entry, dict):
                            norm, changed = cls._normalize_legacy_delegation_dict(entry)
                            updated_items.append(norm)
                            any_changed = any_changed or changed
                        else:
                            updated_items.append(entry)
                    if any_changed:
                        conn.execute(
                            "UPDATE zeus_messages SET delegations_json = ? WHERE message_id = ?",
                            (json.dumps(updated_items, ensure_ascii=False), msg_row["message_id"]),
                        )

            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise

    @staticmethod
    def _zeus_messages_has_generation(conn: sqlite3.Connection) -> bool:
        rows = conn.execute("PRAGMA table_info(zeus_messages)").fetchall()
        return any(str(row["name"]) == "generation" for row in rows)

    @classmethod
    def _migrate_zeus_messages_columns(cls, conn: sqlite3.Connection) -> None:
        """Idempotently add the generation column to pre-existing zeus_messages tables."""
        if not cls._zeus_messages_has_generation(conn):
            conn.execute(
                "ALTER TABLE zeus_messages ADD COLUMN generation INTEGER NOT NULL DEFAULT 0"
            )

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

    @staticmethod
    def canonical_path(path: Path | str) -> str:
        """Return canonical absolute path string."""
        return str(Path(path).expanduser().resolve())

    @staticmethod
    def find_active_project_state_dir_readonly(
        db_path: Path | str, root_path: Path | str
    ) -> Path | None:
        """Read-only lookup for an active project's state_dir without creating/mutating the DB."""
        candidate_db = Path(db_path)
        if not candidate_db.is_file():
            return None
        canonical = GlobalStore.canonical_path(root_path)
        conn: sqlite3.Connection | None = None
        try:
            conn = open_sqlite_readonly(candidate_db, timeout=5.0)
            row = conn.execute(
                "SELECT state_dir FROM projects WHERE root_path = ? AND status = 'active'",
                (canonical,),
            ).fetchone()
            if row is None or not row["state_dir"]:
                return None
            return Path(str(row["state_dir"])).expanduser().resolve()
        except sqlite3.Error as exc:
            raise GlobalStoreError(
                f"Failed to read global registry {candidate_db}: {exc}"
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def _project_from_row(row: sqlite3.Row) -> ProjectRecord:
        return ProjectRecord(
            project_id=str(row["project_id"]),
            slug=str(row["slug"]),
            name=str(row["name"]),
            root_path=str(row["root_path"]),
            state_dir=str(row["state_dir"]),
            context_path=str(row["context_path"]),
            status=row["status"],
            is_git_repo=bool(row["is_git_repo"]),
            default_branch=row["default_branch"],
            default_workspace_mode=row["default_workspace_mode"],
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    @staticmethod
    def _zeus_thread_from_row(row: sqlite3.Row, message_count: int) -> ZeusThread:
        return ZeusThread(
            thread_id=str(row["thread_id"]),
            title=str(row["title"]),
            pinned=bool(row["pinned"]),
            generation=int(row["generation"]),
            message_count=message_count,
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    @classmethod
    def _zeus_message_from_row(cls, row: sqlite3.Row) -> ZeusMessage:
        raw_delegations = json.loads(str(row["delegations_json"] or "[]"))
        raw_trace = json.loads(str(row["tool_trace_json"] or "[]"))
        raw_usage = json.loads(str(row["token_usage_json"] or "{}"))
        delegations: list[DelegationRecord] = []
        for item in raw_delegations:
            if isinstance(item, dict):
                item, _ = cls._normalize_legacy_delegation_dict(item)
            delegations.append(DelegationRecord.model_validate(item))
        return ZeusMessage(
            message_id=str(row["message_id"]),
            thread_id=str(row["thread_id"]),
            seq=int(row["seq"]),
            role=row["role"],
            content=str(row["content"]),
            delegations=delegations,
            tool_trace=list(raw_trace),
            token_usage={str(k): int(v) for k, v in dict(raw_usage).items()},
            created_at=datetime.fromisoformat(str(row["created_at"])),
        )

    @staticmethod
    def _delegation_from_row(row: sqlite3.Row) -> DelegationRecord:
        return DelegationRecord(
            delegation_id=str(row["delegation_id"]),
            zeus_thread_id=str(row["zeus_thread_id"]),
            zeus_message_id=row["zeus_message_id"],
            project_id=row["project_id"],
            kind=row["kind"],
            objective=str(row["objective"]),
            constraints=list(json.loads(str(row["constraints_json"] or "[]"))),
            depends_on=list(json.loads(str(row["depends_on_json"] or "[]"))),
            target_hermes_thread_id=row["target_hermes_thread_id"],
            dispatched_run_ids=list(json.loads(str(row["dispatched_run_ids_json"] or "[]"))),
            status=row["status"],
            summary=str(row["summary"] or ""),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    # ---- Projects ---------------------------------------------------------

    def create_project(self, project: ProjectRecord) -> ProjectRecord:
        """Persist a new ProjectRecord; raises ProjectConflictError on uniqueness conflict."""
        canonical_root = self.canonical_path(project.root_path)
        canonical_state = self.canonical_path(project.state_dir)
        canonical_context = self.canonical_path(project.context_path)
        now = utc_now()
        record = project.model_copy(
            update={
                "root_path": canonical_root,
                "state_dir": canonical_state,
                "context_path": canonical_context,
                "created_at": project.created_at or now,
                "updated_at": project.updated_at or now,
            }
        )
        try:
            with self._tx() as conn:
                conn.execute(
                    """
                    INSERT INTO projects (
                        project_id, slug, name, root_path, state_dir, context_path,
                        status, is_git_repo, default_branch, default_workspace_mode,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.project_id,
                        record.slug,
                        record.name,
                        record.root_path,
                        record.state_dir,
                        record.context_path,
                        record.status,
                        int(record.is_git_repo),
                        record.default_branch,
                        record.default_workspace_mode,
                        record.created_at.isoformat(),
                        record.updated_at.isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ProjectConflictError(
                f"Project conflict for id={record.project_id!r}, "
                f"slug={record.slug!r}, root={record.root_path!r}: {exc}"
            ) from exc
        return record

    def find_project(self, ref: str | Path) -> ProjectRecord | None:
        """Resolve a project by project_id, slug, or canonical root_path."""
        raw = str(ref).strip()
        if not raw or not self.db_path.is_file():
            return None
        canonical: str | None = None
        try:
            canonical = self.canonical_path(ref)
        except OSError:
            canonical = None

        conn = open_sqlite_readonly(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT * FROM projects
                WHERE project_id = ? OR slug = ? OR root_path = ? OR root_path = ?
                LIMIT 1
                """,
                (raw, raw, raw, canonical or raw),
            ).fetchone()
            return self._project_from_row(row) if row is not None else None
        finally:
            conn.close()

    def get_project(self, ref: str | Path) -> ProjectRecord:
        """Resolve a project by project_id, slug, or canonical root_path, or raise."""
        project = self.find_project(ref)
        if project is None:
            raise ProjectNotFoundError(f"Project {str(ref)!r} not found")
        return project

    def get_project_by_root(self, root_path: Path | str) -> ProjectRecord | None:
        """Lookup a project strictly by canonical root_path."""
        if not self.db_path.is_file():
            return None
        canonical = self.canonical_path(root_path)
        conn = open_sqlite_readonly(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM projects WHERE root_path = ? LIMIT 1",
                (canonical,),
            ).fetchone()
            return self._project_from_row(row) if row is not None else None
        finally:
            conn.close()

    def list_projects(
        self,
        *,
        include_archived: bool = False,
        status: ProjectStatus | None = None,
    ) -> list[ProjectRecord]:
        """List registered projects ordered deterministically by creation time."""
        if not self.db_path.is_file():
            return []
        conn = open_sqlite_readonly(self.db_path)
        try:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM projects WHERE status = ? "
                    "ORDER BY created_at ASC, project_id ASC",
                    (status,),
                ).fetchall()
            elif include_archived:
                rows = conn.execute(
                    "SELECT * FROM projects ORDER BY created_at ASC, project_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM projects WHERE status != 'archived' "
                    "ORDER BY created_at ASC, project_id ASC"
                ).fetchall()
            return [self._project_from_row(row) for row in rows]
        finally:
            conn.close()

    def update_project_status(self, project_id: str, status: ProjectStatus) -> ProjectRecord:
        """Update a project's lifecycle status."""
        return self.update_project(project_id, status=status)

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        status: ProjectStatus | None = None,
        is_git_repo: bool | None = None,
        default_branch: str | None = None,
        update_default_branch: bool = False,
        default_workspace_mode: WorkspaceModeName | None = None,
    ) -> ProjectRecord:
        """Update mutable project metadata fields."""
        now = utc_now().isoformat()
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if existing is None:
                raise ProjectNotFoundError(f"Project {project_id!r} not found")
            new_name = name if name is not None else str(existing["name"])
            new_status = status if status is not None else str(existing["status"])
            new_is_git = (
                int(is_git_repo)
                if is_git_repo is not None
                else int(existing["is_git_repo"])
            )
            new_branch = (
                default_branch
                if (update_default_branch or default_branch is not None)
                else existing["default_branch"]
            )
            new_mode = (
                default_workspace_mode
                if default_workspace_mode is not None
                else str(existing["default_workspace_mode"])
            )
            conn.execute(
                """
                UPDATE projects
                SET name = ?, status = ?, is_git_repo = ?, default_branch = ?,
                    default_workspace_mode = ?, updated_at = ?
                WHERE project_id = ?
                """,
                (new_name, new_status, new_is_git, new_branch, new_mode, now, project_id),
            )
            updated = conn.execute(
                "SELECT * FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            assert updated is not None
            return self._project_from_row(updated)

    def delete_project_record(self, project_id: str) -> bool:
        """Delete a project registry row (used for provisioning crash rollback)."""
        with self._tx() as conn:
            cursor = conn.execute(
                "DELETE FROM projects WHERE project_id = ?",
                (project_id,),
            )
            return cursor.rowcount > 0

    # ---- Zeus Threads & Messages ------------------------------------------

    def _thread_message_count(self, conn: sqlite3.Connection, thread_id: str) -> int:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM zeus_messages WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_or_create_zeus_thread(
        self,
        *,
        thread_id: str | None = None,
        title: str = "Zeus",
        pinned: bool = True,
    ) -> ZeusThread:
        """Fetch an existing Zeus thread or atomically create one."""
        with self._tx() as conn:
            if thread_id is not None:
                row = conn.execute(
                    "SELECT * FROM zeus_threads WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row is not None:
                    count = self._thread_message_count(conn, thread_id)
                    return self._zeus_thread_from_row(row, count)
                target_id = thread_id
            else:
                row = conn.execute(
                    "SELECT * FROM zeus_threads WHERE pinned = 1 "
                    "ORDER BY created_at ASC, thread_id ASC LIMIT 1"
                ).fetchone()
                if row is not None:
                    tid = str(row["thread_id"])
                    return self._zeus_thread_from_row(row, self._thread_message_count(conn, tid))
                target_id = new_id("zeus")

            now = utc_now().isoformat()
            conn.execute(
                """
                INSERT INTO zeus_threads (
                    thread_id, title, pinned, generation, created_at, updated_at
                ) VALUES (?, ?, ?, 0, ?, ?)
                """,
                (target_id, title, int(pinned), now, now),
            )
            created = conn.execute(
                "SELECT * FROM zeus_threads WHERE thread_id = ?",
                (target_id,),
            ).fetchone()
            assert created is not None
            return self._zeus_thread_from_row(created, 0)

    def find_zeus_thread(self, thread_id: str) -> ZeusThread | None:
        """Return a Zeus thread by ID in read-only mode, or None when absent."""
        if not self.db_path.is_file():
            return None
        conn = open_sqlite_readonly(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM zeus_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return None
            return self._zeus_thread_from_row(row, self._thread_message_count(conn, thread_id))
        finally:
            conn.close()

    def get_zeus_thread(self, thread_id: str) -> ZeusThread:
        """Return a Zeus thread by ID or raise GlobalStoreError."""
        thread = self.find_zeus_thread(thread_id)
        if thread is None:
            raise GlobalStoreError(f"Zeus thread {thread_id!r} not found")
        return thread

    def list_zeus_threads(self) -> list[ZeusThread]:
        """List all Zeus threads with message counts in strict read-only mode."""
        if not self.db_path.is_file():
            return []
        conn = open_sqlite_readonly(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT t.*, COALESCE(m.cnt, 0) AS message_count
                FROM zeus_threads t
                LEFT JOIN (
                    SELECT thread_id, COUNT(*) AS cnt
                    FROM zeus_messages
                    GROUP BY thread_id
                ) m ON m.thread_id = t.thread_id
                ORDER BY t.pinned DESC, t.updated_at DESC, t.thread_id ASC
                """
            ).fetchall()
            return [
                self._zeus_thread_from_row(row, int(row["message_count"]))
                for row in rows
            ]
        finally:
            conn.close()

    def increment_zeus_generation(self, thread_id: str) -> ZeusThread:
        """Atomically increment a Zeus thread's generation counter to fence stale turns."""
        now = utc_now().isoformat()
        with self._tx() as conn:
            cursor = conn.execute(
                """
                UPDATE zeus_threads
                SET generation = generation + 1, updated_at = ?
                WHERE thread_id = ?
                """,
                (now, thread_id),
            )
            if cursor.rowcount == 0:
                raise GlobalStoreError(f"Zeus thread {thread_id!r} not found")
            row = conn.execute(
                "SELECT * FROM zeus_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            assert row is not None
            return self._zeus_thread_from_row(row, self._thread_message_count(conn, thread_id))

    def append_zeus_message(
        self,
        *,
        thread_id: str,
        role: Literal["user", "assistant"],
        content: str,
        delegations: Sequence[DelegationRecord] = (),
        tool_trace: Sequence[dict[str, Any]] = (),
        token_usage: Mapping[str, int] | None = None,
        message_id: str | None = None,
        generation: int | None = None,
    ) -> ZeusMessage:
        """Append a sequenced message to a Zeus thread, tagged with its generation."""
        msg_id = message_id or new_id("zmsg")
        now = utc_now().isoformat()
        delegations_json = json.dumps(
            [item.model_dump(mode="json") for item in delegations],
            ensure_ascii=False,
        )
        trace_json = json.dumps(list(tool_trace), ensure_ascii=False)
        usage_json = json.dumps(
            {str(k): int(v) for k, v in (token_usage or {}).items()},
            ensure_ascii=False,
        )
        with self._tx() as conn:
            thread_row = conn.execute(
                "SELECT generation FROM zeus_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if thread_row is None:
                raise GlobalStoreError(f"Zeus thread {thread_id!r} not found")
            effective_generation = (
                int(thread_row["generation"]) if generation is None else int(generation)
            )
            seq_row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM zeus_messages WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            next_seq = int(seq_row["max_seq"]) + 1
            conn.execute(
                """
                INSERT INTO zeus_messages (
                    message_id, thread_id, seq, generation, role, content,
                    delegations_json, tool_trace_json, token_usage_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    thread_id,
                    next_seq,
                    effective_generation,
                    role,
                    content,
                    delegations_json,
                    trace_json,
                    usage_json,
                    now,
                ),
            )
            conn.execute(
                "UPDATE zeus_threads SET updated_at = ? WHERE thread_id = ?",
                (now, thread_id),
            )
            created = conn.execute(
                "SELECT * FROM zeus_messages WHERE message_id = ?",
                (msg_id,),
            ).fetchone()
            assert created is not None
            return self._zeus_message_from_row(created)

    def list_zeus_messages(
        self,
        thread_id: str,
        *,
        after_seq: int = 0,
        generation: int | None = None,
        limit: int | None = None,
    ) -> list[ZeusMessage]:
        """List messages in a Zeus thread ordered by sequence number (read-only)."""
        if not self.db_path.is_file():
            return []
        conn = open_sqlite_readonly(self.db_path)
        try:
            clauses = ["thread_id = ?", "seq > ?"]
            params: list[Any] = [thread_id, after_seq]
            if generation is not None:
                if self._zeus_messages_has_generation(conn):
                    clauses.append("generation = ?")
                    params.append(int(generation))
                elif int(generation) != 0:
                    return []
            limit_sql = ""
            if limit is not None:
                limit_sql = " LIMIT ?"
                params.append(limit)
            where_sql = " AND ".join(clauses)
            rows = conn.execute(
                f"""
                SELECT * FROM zeus_messages
                WHERE {where_sql}
                ORDER BY seq ASC{limit_sql}
                """,
                tuple(params),
            ).fetchall()
            return [self._zeus_message_from_row(row) for row in rows]
        finally:
            conn.close()

    # ---- Delegations ------------------------------------------------------

    def create_delegation(self, delegation: DelegationRecord) -> DelegationRecord:
        """Persist a new Zeus delegation record."""
        try:
            with self._tx() as conn:
                conn.execute(
                    """
                    INSERT INTO delegations (
                        delegation_id, zeus_thread_id, zeus_message_id, project_id,
                        kind, objective, constraints_json, depends_on_json,
                        target_hermes_thread_id, dispatched_run_ids_json,
                        status, summary, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        delegation.delegation_id,
                        delegation.zeus_thread_id,
                        delegation.zeus_message_id,
                        delegation.project_id,
                        delegation.kind,
                        delegation.objective,
                        json.dumps(delegation.constraints, ensure_ascii=False),
                        json.dumps(delegation.depends_on, ensure_ascii=False),
                        delegation.target_hermes_thread_id,
                        json.dumps(delegation.dispatched_run_ids, ensure_ascii=False),
                        delegation.status,
                        delegation.summary,
                        delegation.created_at.isoformat(),
                        delegation.updated_at.isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise GlobalStoreError(
                f"Failed to create delegation {delegation.delegation_id!r}: {exc}"
            ) from exc
        return delegation

    def find_delegation(self, delegation_id: str) -> DelegationRecord | None:
        """Fetch a delegation record by ID in read-only mode, or return None when absent."""
        if not self.db_path.is_file():
            return None
        conn = open_sqlite_readonly(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM delegations WHERE delegation_id = ?",
                (delegation_id,),
            ).fetchone()
            if row is None:
                return None
            return self._delegation_from_row(row)
        finally:
            conn.close()

    def get_delegation(self, delegation_id: str) -> DelegationRecord:
        """Fetch a delegation record by ID or raise GlobalStoreError."""
        record = self.find_delegation(delegation_id)
        if record is None:
            raise GlobalStoreError(f"Delegation {delegation_id!r} not found")
        return record

    def list_delegations(
        self,
        *,
        zeus_thread_id: str | None = None,
        project_id: str | None = None,
        status: DelegationStatus | None = None,
    ) -> list[DelegationRecord]:
        """Query delegation records filtered by thread, project, or status (read-only)."""
        if not self.db_path.is_file():
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if zeus_thread_id is not None:
            clauses.append("zeus_thread_id = ?")
            params.append(zeus_thread_id)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = open_sqlite_readonly(self.db_path)
        try:
            rows = conn.execute(
                f"SELECT * FROM delegations{where_sql} ORDER BY created_at ASC, delegation_id ASC",
                tuple(params),
            ).fetchall()
            return [self._delegation_from_row(row) for row in rows]
        finally:
            conn.close()

    def update_delegation(
        self,
        delegation_id: str,
        *,
        status: DelegationStatus | None = None,
        target_hermes_thread_id: str | None = None,
        dispatched_run_ids: Sequence[str] | None = None,
        summary: str | None = None,
    ) -> DelegationRecord:
        """Update delegation lifecycle state and linked run/thread IDs."""
        now = utc_now().isoformat()
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT * FROM delegations WHERE delegation_id = ?",
                (delegation_id,),
            ).fetchone()
            if existing is None:
                raise GlobalStoreError(f"Delegation {delegation_id!r} not found")
            new_status = status if status is not None else str(existing["status"])
            new_hermes = (
                target_hermes_thread_id
                if target_hermes_thread_id is not None
                else existing["target_hermes_thread_id"]
            )
            new_runs_json = (
                json.dumps(list(dispatched_run_ids), ensure_ascii=False)
                if dispatched_run_ids is not None
                else str(existing["dispatched_run_ids_json"])
            )
            new_summary = summary if summary is not None else str(existing["summary"] or "")
            conn.execute(
                """
                UPDATE delegations
                SET status = ?, target_hermes_thread_id = ?, dispatched_run_ids_json = ?,
                    summary = ?, updated_at = ?
                WHERE delegation_id = ?
                """,
                (new_status, new_hermes, new_runs_json, new_summary, now, delegation_id),
            )
            updated = conn.execute(
                "SELECT * FROM delegations WHERE delegation_id = ?",
                (delegation_id,),
            ).fetchone()
            assert updated is not None
            return self._delegation_from_row(updated)
