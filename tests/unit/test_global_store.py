"""Behavior-driven unit tests for GlobalStore and resolve_olympus_home."""

from __future__ import annotations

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


def test_ccos_threads_messages_generation_and_delegations(tmp_path: Path) -> None:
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

    thread = store.get_or_create_ccos_thread()
    same_thread = store.get_or_create_ccos_thread()
    assert thread.thread_id == same_thread.thread_id
    assert thread.generation == 0
    assert thread.message_count == 0

    delegation = DelegationRecord(
        ccos_thread_id=thread.thread_id,
        project_id=project.project_id,
        objective="Implement feature X",
        constraints=["Keep core pure"],
        depends_on=[],
    )
    msg1 = store.append_ccos_message(
        thread_id=thread.thread_id,
        role="user",
        content="Ship feature X in beta",
    )
    msg2 = store.append_ccos_message(
        thread_id=thread.thread_id,
        role="assistant",
        content="Delegated to Beta Zeus",
        delegations=[delegation],
        tool_trace=[{"tool": "delegate_project", "ok": True}],
        token_usage={"input_tokens": 120, "output_tokens": 45},
    )
    assert msg1.seq == 1
    assert msg2.seq == 2
    assert msg2.delegations[0].delegation_id == delegation.delegation_id
    assert msg2.token_usage == {"input_tokens": 120, "output_tokens": 45}

    fetched_messages = store.list_ccos_messages(thread.thread_id)
    assert [m.seq for m in fetched_messages] == [1, 2]
    assert [m.seq for m in store.list_ccos_messages(thread.thread_id, after_seq=1)] == [2]

    updated_thread = store.increment_ccos_generation(thread.thread_id)
    assert updated_thread.generation == 1
    assert updated_thread.message_count == 2
    assert store.list_ccos_threads()[0].message_count == 2

    saved_del = store.create_delegation(
        delegation.model_copy(update={"ccos_message_id": msg2.message_id})
    )
    assert store.get_delegation(saved_del.delegation_id).objective == "Implement feature X"
    updated_del = store.update_delegation(
        saved_del.delegation_id,
        status="running",
        target_zeus_thread_id="zeus_123",
        dispatched_run_ids=["run_1", "run_2"],
        summary="In progress",
    )
    assert updated_del.status == "running"
    assert updated_del.target_zeus_thread_id == "zeus_123"
    assert updated_del.dispatched_run_ids == ["run_1", "run_2"]
    assert len(store.list_delegations(project_id=project.project_id, status="running")) == 1

    # Deleting project sets delegation.project_id = NULL via FK ON DELETE SET NULL
    store.delete_project_record(project.project_id)
    assert store.get_delegation(saved_del.delegation_id).project_id is None

    with pytest.raises(GlobalStoreError):
        store.get_ccos_thread("ccos_missing")
