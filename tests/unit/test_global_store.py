"""Behavior-driven unit tests for GlobalStore and resolve_olympus_home."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from olympus.core.contracts import DelegationRecord, ProjectRecord
from olympus.core.global_store import (
    GlobalStore,
    GlobalStoreError,
    ProjectConflictError,
    ProjectNotFoundError,
    resolve_olympus_home,
)


def test_resolve_olympus_home_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_home = tmp_path / "env-home"
    explicit_home = tmp_path / "explicit-home"

    monkeypatch.setenv("OLYMPUS_HOME", str(env_home))
    assert resolve_olympus_home(explicit_home) == explicit_home.resolve()
    assert resolve_olympus_home() == env_home.resolve()

    monkeypatch.setenv("OLYMPUS_HOME", "   ")
    assert resolve_olympus_home() == (Path.home() / ".olympus").resolve()

    monkeypatch.delenv("OLYMPUS_HOME", raising=False)
    assert resolve_olympus_home() == (Path.home() / ".olympus").resolve()


def test_project_crud_resolution_and_conflicts(tmp_path: Path) -> None:
    store = GlobalStore(tmp_path / "global.db")
    root_a = tmp_path / "projects" / "alpha"
    root_a.mkdir(parents=True)
    state_a = tmp_path / "state" / "proj-a"
    ctx_a = tmp_path / "context" / "projects" / "alpha.md"

    created = store.create_project(
        ProjectRecord(
            slug="alpha",
            name="Alpha App",
            root_path=str(root_a),
            state_dir=str(state_a),
            context_path=str(ctx_a),
            is_git_repo=True,
            default_branch="main",
            default_workspace_mode="greenfield",
        )
    )

    assert store.get_project(created.project_id) == created
    assert store.get_project("alpha") == created
    assert store.get_project(str(root_a)) == created
    assert store.get_project(root_a / "." / "") == created
    assert store.get_project_by_root(root_a) == created

    # Duplicate slug rejected
    with pytest.raises(ProjectConflictError):
        store.create_project(
            ProjectRecord(
                slug="alpha",
                name="Duplicate Slug",
                root_path=str(tmp_path / "projects" / "alpha-2"),
                state_dir=str(tmp_path / "state" / "proj-a2"),
                context_path=str(ctx_a),
            )
        )

    # Duplicate root_path rejected
    with pytest.raises(ProjectConflictError):
        store.create_project(
            ProjectRecord(
                slug="alpha-other",
                name="Duplicate Root",
                root_path=str(root_a),
                state_dir=str(tmp_path / "state" / "proj-a3"),
                context_path=str(tmp_path / "context" / "projects" / "alpha-other.md"),
            )
        )

    # Archive & list filtering
    archived = store.update_project_status(created.project_id, "archived")
    assert archived.status == "archived"
    assert store.list_projects(include_archived=False) == []
    assert [p.project_id for p in store.list_projects(include_archived=True)] == [
        created.project_id
    ]
    assert [p.project_id for p in store.list_projects(status="archived")] == [
        created.project_id
    ]

    # Delete record for rollback
    assert store.delete_project_record(created.project_id) is True
    assert store.delete_project_record(created.project_id) is False
    with pytest.raises(ProjectNotFoundError):
        store.get_project(created.project_id)


def test_find_active_project_state_dir_readonly_has_no_side_effects(tmp_path: Path) -> None:
    missing_db = tmp_path / "nonexistent" / "global.db"
    repo = tmp_path / "repo"
    repo.mkdir()

    assert GlobalStore.find_active_project_state_dir_readonly(missing_db, repo) is None
    assert not missing_db.exists()
    assert not missing_db.parent.exists()

    store = GlobalStore(missing_db)
    state_dir = tmp_path / "state" / "proj_1"
    rec = store.create_project(
        ProjectRecord(
            slug="repo",
            name="Repo",
            root_path=str(repo),
            state_dir=str(state_dir),
            context_path=str(tmp_path / "context" / "projects" / "repo.md"),
        )
    )

    assert (
        GlobalStore.find_active_project_state_dir_readonly(missing_db, repo)
        == state_dir.resolve()
    )

    store.update_project_status(rec.project_id, "archived")
    assert GlobalStore.find_active_project_state_dir_readonly(missing_db, repo) is None


def test_zeus_threads_messages_generation_and_delegations(tmp_path: Path) -> None:
    store = GlobalStore(tmp_path / "global.db")
    project = store.create_project(
        ProjectRecord(
            slug="beta",
            name="Beta",
            root_path=str(tmp_path / "beta"),
            state_dir=str(tmp_path / "state" / "beta"),
            context_path=str(tmp_path / "context" / "projects" / "beta.md"),
        )
    )

    thread = store.get_or_create_zeus_thread()
    same_thread = store.get_or_create_zeus_thread()
    assert thread.thread_id == same_thread.thread_id
    assert thread.thread_id.startswith("zeus-")
    assert thread.title == "Zeus"
    assert thread.generation == 0
    assert thread.message_count == 0

    delegation = DelegationRecord(
        zeus_thread_id=thread.thread_id,
        project_id=project.project_id,
        objective="Implement feature X",
        constraints=["Keep core pure"],
        depends_on=[],
    )
    msg1 = store.append_zeus_message(
        thread_id=thread.thread_id,
        role="user",
        content="Ship feature X in beta",
    )
    msg2 = store.append_zeus_message(
        thread_id=thread.thread_id,
        role="assistant",
        content="Delegated to Beta Hermes",
        delegations=[delegation],
        tool_trace=[{"tool": "delegate_to_project", "ok": True}],
        token_usage={"input_tokens": 120, "output_tokens": 45},
    )
    assert msg1.seq == 1
    assert msg2.seq == 2
    assert msg2.delegations[0].delegation_id == delegation.delegation_id
    assert msg2.token_usage == {"input_tokens": 120, "output_tokens": 45}

    fetched_messages = store.list_zeus_messages(thread.thread_id)
    assert [m.seq for m in fetched_messages] == [1, 2]
    assert [m.seq for m in store.list_zeus_messages(thread.thread_id, after_seq=1)] == [2]

    updated_thread = store.increment_zeus_generation(thread.thread_id)
    assert updated_thread.generation == 1
    assert updated_thread.message_count == 2
    assert store.list_zeus_threads()[0].message_count == 2

    saved_del = store.create_delegation(
        delegation.model_copy(update={"zeus_message_id": msg2.message_id})
    )
    assert store.get_delegation(saved_del.delegation_id).objective == "Implement feature X"
    updated_del = store.update_delegation(
        saved_del.delegation_id,
        status="running",
        target_hermes_thread_id="hermes_123",
        dispatched_run_ids=["run_1", "run_2"],
        summary="In progress",
    )
    assert updated_del.status == "running"
    assert updated_del.target_hermes_thread_id == "hermes_123"
    assert updated_del.dispatched_run_ids == ["run_1", "run_2"]
    assert len(store.list_delegations(project_id=project.project_id, status="running")) == 1

    # Deleting project sets delegation.project_id = NULL via FK ON DELETE SET NULL
    store.delete_project_record(project.project_id)
    assert store.get_delegation(saved_del.delegation_id).project_id is None

    with pytest.raises(GlobalStoreError):
        store.get_zeus_thread("zeus_missing")


def test_global_store_idempotent_legacy_ccos_migration(tmp_path: Path) -> None:
    """Pre-existing global.db files using legacy ccos_* tables/columns upgrade without data loss."""
    db_path = tmp_path / "global.db"
    now = "2026-12-01T00:00:00+00:00"
    legacy_delegation_json = json.dumps(
        [
            {
                "delegation_id": "del_legacy1",
                "ccos_thread_id": "ccos_legacy1",
                "ccos_message_id": "cmsg_legacy1",
                "project_id": "proj_legacy1",
                "kind": "project_zeus",
                "objective": "Fix legacy bug",
                "constraints": ["no regressions"],
                "depends_on": [],
                "target_zeus_thread_id": "zeus_proj1",
                "dispatched_run_ids": ["run_legacy1"],
                "status": "running",
                "summary": "In flight",
                "created_at": now,
                "updated_at": now,
            }
        ]
    )

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE projects (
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
            CREATE TABLE ccos_threads (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 1,
                generation INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE ccos_messages (
                message_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES ccos_threads(thread_id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                delegations_json TEXT NOT NULL DEFAULT '[]',
                tool_trace_json TEXT NOT NULL DEFAULT '[]',
                token_usage_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                UNIQUE(thread_id, seq)
            );
            CREATE INDEX idx_ccos_messages_thread ON ccos_messages (thread_id, seq);
            CREATE TABLE delegations (
                delegation_id TEXT PRIMARY KEY,
                ccos_thread_id TEXT NOT NULL REFERENCES ccos_threads(thread_id) ON DELETE CASCADE,
                ccos_message_id TEXT,
                project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
                kind TEXT NOT NULL,
                objective TEXT NOT NULL,
                constraints_json TEXT NOT NULL DEFAULT '[]',
                depends_on_json TEXT NOT NULL DEFAULT '[]',
                target_zeus_thread_id TEXT,
                dispatched_run_ids_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'dispatched',
                summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX idx_delegations_thread ON delegations (ccos_thread_id, created_at);
            """
        )
        conn.execute(
            """
            INSERT INTO projects VALUES (
                'proj_legacy1', 'alpha', 'Alpha', ?, ?, ?, 'active', 1, 'main', 'brownfield', ?, ?
            )
            """,
            (
                str((tmp_path / "alpha").resolve()),
                str((tmp_path / "state" / "alpha").resolve()),
                str((tmp_path / "context" / "alpha.md").resolve()),
                now,
                now,
            ),
        )
        conn.execute(
            "INSERT INTO ccos_threads VALUES ('ccos_legacy1', 'CCoS', 1, 0, ?, ?)",
            (now, now),
        )
        conn.execute(
            """
            INSERT INTO ccos_messages (
                message_id, thread_id, seq, role, content, delegations_json,
                tool_trace_json, token_usage_json, created_at
            ) VALUES ('cmsg_legacy1', 'ccos_legacy1', 1, 'assistant', 'Delegated', ?, '[]', '{}', ?)
            """,
            (legacy_delegation_json, now),
        )
        conn.execute(
            """
            INSERT INTO delegations VALUES (
                'del_legacy1', 'ccos_legacy1', 'cmsg_legacy1', 'proj_legacy1', 'project_zeus',
                'Fix legacy bug', '["no regressions"]', '[]', 'zeus_proj1', '["run_legacy1"]',
                'running', 'In flight', ?, ?
            )
            """,
            (now, now),
        )
        conn.commit()
    finally:
        conn.close()

    # First open upgrades schema + rows cleanly; second open is a no-op (idempotent).
    store = GlobalStore(db_path)
    store_again = GlobalStore(db_path)

    threads = store_again.list_zeus_threads()
    assert len(threads) == 1
    assert threads[0].thread_id == "ccos_legacy1"
    assert threads[0].message_count == 1

    messages = store_again.list_zeus_messages("ccos_legacy1", generation=0)
    assert len(messages) == 1
    assert messages[0].delegations[0].zeus_thread_id == "ccos_legacy1"
    assert messages[0].delegations[0].target_hermes_thread_id == "zeus_proj1"
    assert messages[0].delegations[0].kind == "project_hermes"

    delegations = store_again.list_delegations(zeus_thread_id="ccos_legacy1")
    assert len(delegations) == 1
    assert delegations[0].kind == "project_hermes"
    assert delegations[0].zeus_message_id == "cmsg_legacy1"
    assert delegations[0].target_hermes_thread_id == "zeus_proj1"

    # Verify foreign keys remain intact and legacy tables are gone.
    check_conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in check_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "zeus_threads" in tables
        assert "zeus_messages" in tables
        assert "ccos_threads" not in tables
        assert "ccos_messages" not in tables
        assert check_conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        check_conn.close()
    assert store.db_path == store_again.db_path
