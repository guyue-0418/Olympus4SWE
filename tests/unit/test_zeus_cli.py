"""Typer CliRunner tests for ``olympus zeus`` commands and read-only safety."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from olympus.cli.app import app
from olympus.core.contracts import DelegationRecord, RunMode, RunStatus
from olympus.core.store import RunStore
from olympus.providers.types import LLMResponse, MockLLMProvider, UsageStats
from olympus.session.provisioning import ProjectProvisioner


def test_zeus_cli_end_to_end_ask_threads_history_handoff_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "olympus_home"
    responses = [
        LLMResponse(
            content="First turn acknowledged.",
            usage=UsageStats(input_tokens=12, output_tokens=6),
        ),
        LLMResponse(
            content="Post-handoff turn acknowledged.",
            usage=UsageStats(input_tokens=14, output_tokens=7),
        ),
    ]
    fake_provider = MockLLMProvider(responses=responses)
    monkeypatch.setattr(
        "olympus.cli.zeus_cmd.build_session_provider",
        lambda **kwargs: fake_provider,
    )

    runner = CliRunner()

    # Empty home: read-only threads & history create zero files
    empty_threads = runner.invoke(app, ["zeus", "threads", "--home", str(home), "--json"])
    assert empty_threads.exit_code == 0, empty_threads.output
    assert json.loads(empty_threads.output) == []
    assert not home.exists()

    empty_history = runner.invoke(app, ["zeus", "history", "--home", str(home), "--json"])
    assert empty_history.exit_code == 0, empty_history.output
    assert json.loads(empty_history.output) == []
    assert not home.exists()

    # Turn 1 via ask
    ask1 = runner.invoke(
        app,
        ["zeus", "ask", "Hello Zeus", "--home", str(home), "--record-only", "--json"],
    )
    assert ask1.exit_code == 0, ask1.output
    turn1 = json.loads(ask1.output)
    thread_id = turn1["thread"]["thread_id"]
    assert thread_id.startswith("zeus-")
    assert turn1["thread"]["title"] == "Zeus"
    assert turn1["thread"]["generation"] == 0
    assert turn1["assistant_message"]["content"] == "First turn acknowledged."

    # threads lists the thread
    threads_res = runner.invoke(app, ["zeus", "threads", "--home", str(home), "--json"])
    assert threads_res.exit_code == 0, threads_res.output
    threads = json.loads(threads_res.output)
    assert len(threads) == 1
    assert threads[0]["thread_id"] == thread_id

    # handoff increments generation and writes handoff.md
    handoff_res = runner.invoke(
        app,
        [
            "zeus",
            "handoff",
            "--home",
            str(home),
            "--summary",
            "Handoff note for gen1",
            "--json",
        ],
    )
    assert handoff_res.exit_code == 0, handoff_res.output
    handoff_data = json.loads(handoff_res.output)
    assert handoff_data["previous_generation"] == 0
    assert handoff_data["new_generation"] == 1
    assert Path(handoff_data["handoff_path"]).read_text(encoding="utf-8") == "Handoff note for gen1"

    # Turn 2 in generation 1
    ask2 = runner.invoke(
        app,
        ["zeus", "ask", "-m", "Continue work", "--home", str(home), "--record-only", "--json"],
    )
    assert ask2.exit_code == 0, ask2.output
    assert json.loads(ask2.output)["thread"]["generation"] == 1

    # history defaults to current generation (2 msgs); --all-generations returns all 4
    hist_curr = runner.invoke(app, ["zeus", "history", "--home", str(home), "--json"])
    assert hist_curr.exit_code == 0, hist_curr.output
    assert len(json.loads(hist_curr.output)) == 2

    hist_all = runner.invoke(
        app,
        ["zeus", "history", "--all-generations", "--home", str(home), "--json"],
    )
    assert hist_all.exit_code == 0, hist_all.output
    assert len(json.loads(hist_all.output)) == 4

    # reset increments generation without overwriting handoff.md
    reset_res = runner.invoke(app, ["zeus", "reset", "--home", str(home), "--json"])
    assert reset_res.exit_code == 0, reset_res.output
    reset_data = json.loads(reset_res.output)
    assert reset_data["generation"] == 2
    assert (home / "context" / "handoff.md").read_text(encoding="utf-8") == "Handoff note for gen1"


def test_zeus_cli_delegations_refresh_updates_live_status(tmp_path: Path) -> None:
    home = tmp_path / "olympus_home"
    projects_root = tmp_path / "projects"
    projects_root.mkdir()

    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=(projects_root,))
    proj = provisioner.create_project(
        name="Backend", slug="backend", parent_dir=projects_root
    ).project
    run_store = RunStore(Path(proj.state_dir) / "olympus.db")
    run_id = run_store.create_run(
        title="Fix auth",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_bugfix",
        workspace_root=proj.root_path,
    )
    run_store.set_run_status(run_id, RunStatus.COMPLETED)

    thread = provisioner.store.get_or_create_zeus_thread()
    delegation = provisioner.store.create_delegation(
        DelegationRecord(
            zeus_thread_id=thread.thread_id,
            project_id=proj.project_id,
            kind="project_hermes",
            objective="Fix auth token refresh",
            dispatched_run_ids=[run_id],
            status="dispatched",
        )
    )

    runner = CliRunner()
    # Non-refresh list shows stored status
    res_plain = runner.invoke(
        app,
        ["zeus", "delegations", "--project", "backend", "--home", str(home), "--json"],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert json.loads(res_plain.output)[0]["status"] == "dispatched"

    # --refresh pulls live completed status from project RunStore
    res_refreshed = runner.invoke(
        app,
        [
            "zeus",
            "delegations",
            "--project",
            "backend",
            "--refresh",
            "--home",
            str(home),
            "--json",
        ],
    )
    assert res_refreshed.exit_code == 0, res_refreshed.output
    receipts = json.loads(res_refreshed.output)
    assert len(receipts) == 1
    assert receipts[0]["status"] == "completed"
    assert provisioner.store.get_delegation(delegation.delegation_id).status == "completed"


def test_zeus_cli_threads_and_history_succeed_on_readonly_0555_home(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root bypasses POSIX 0555 read-only permissions")

    home = tmp_path / "ro_home"
    provisioner = ProjectProvisioner(olympus_home=home)
    thread = provisioner.store.get_or_create_zeus_thread()
    provisioner.store.append_zeus_message(
        thread_id=thread.thread_id,
        role="user",
        content="Status check",
    )
    provisioner.store.append_zeus_message(
        thread_id=thread.thread_id,
        role="assistant",
        content="All systems nominal.",
    )

    # Checkpoint and remove WAL/SHM sidecars before locking home directory to 0555
    db_path = home / "global.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)

    db_path.chmod(0o444)
    home.chmod(0o555)
    runner = CliRunner()
    try:
        res_threads = runner.invoke(app, ["zeus", "threads", "--home", str(home), "--json"])
        assert res_threads.exit_code == 0, res_threads.output
        assert len(json.loads(res_threads.output)) == 1

        res_history = runner.invoke(app, ["zeus", "history", "--home", str(home), "--json"])
        assert res_history.exit_code == 0, res_history.output
        assert len(json.loads(res_history.output)) == 2

        res_refresh = runner.invoke(
            app, ["zeus", "delegations", "--refresh", "--home", str(home), "--json"]
        )
        assert res_refresh.exit_code == 0, res_refresh.output

        assert not Path(f"{db_path}-wal").exists()
        assert not Path(f"{db_path}-shm").exists()
    finally:
        home.chmod(0o755)
        db_path.chmod(0o644)


def test_handoff_commands_and_readonly_hermes_project_queries(tmp_path: Path) -> None:
    import shlex

    from olympus.core.store import RunStore
    from olympus.providers.types import ToolCall
    from olympus.session.provisioning import ProjectProvisioner
    from olympus.session.zeus import (
        ZeusConfig,
        ZeusProjectDelegationResult,
        ZeusService,
    )

    home = tmp_path / "custom home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])
    proj = provisioner.create_project(name="Pulse App", slug="pulse-app", init_git=False).project

    # Seed one Hermes thread in the project's RunStore and checkpoint WAL
    proj_db = Path(proj.state_dir) / "olympus.db"
    proj_store = RunStore(proj_db)
    hthread = proj_store.get_or_create_hermes_thread(workspace_root=Path(proj.root_path))
    proj_store.append_hermes_message(thread_id=hthread.thread_id, role="user", content="Hi Hermes")
    conn = sqlite3.connect(proj_db)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{proj_db}{suffix}").unlink(missing_ok=True)

    service = ZeusService(
        provider=MockLLMProvider(
            responses=[
                LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="delegate_to_project",
                            arguments={"project_ref": "pulse-app", "objective": "Check status"},
                        ),
                        ToolCall(
                            id="tc2",
                            name="run_general_task",
                            arguments={"prompt": "Write a standalone CSV helper script."},
                        ),
                    ),
                ),
                LLMResponse(content="Delegated both."),
            ]
        ),
        config=ZeusConfig(olympus_home=home, allowed_roots=(allowed,), record_only=True),
        project_bridge=lambda p, _o, _c, _m: ZeusProjectDelegationResult(
            hermes_thread_id=hthread.thread_id,
            dispatched_run_ids=[],
            status="dispatched",
            summary="Delegated",
            assistant_reply="Ok",
        ),
    )
    turn = service.send_message("Delegate and run chore.")
    assert len(turn.delegations) == 2
    proj_del = next(d for d in turn.delegations if d.kind == "project_hermes")
    scratch_del = next(d for d in turn.delegations if d.kind == "general_scratch")

    proj_receipt = service.refresh_delegation(proj_del.delegation_id)
    scratch_receipt = service.refresh_delegation(scratch_del.delegation_id)

    # Checkpoint global.db & scratch DB, then verify handoff commands & read-only Hermes CLI on 0555
    for db_file in (
        home / "global.db",
        home / "scratch" / scratch_del.delegation_id / "state" / "olympus.db",
    ):
        c = sqlite3.connect(db_file)
        c.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        c.close()
        for suffix in ("-wal", "-shm"):
            Path(f"{db_file}{suffix}").unlink(missing_ok=True)

    proj_state_dir = Path(proj.state_dir)
    proj_state_dir.chmod(0o555)
    home.chmod(0o555)
    runner = CliRunner()
    try:
        proj_argv = shlex.split(proj_receipt["handoff_command"])
        assert proj_argv[0] == "olympus"
        assert proj_argv[1] == "hermes"
        res_proj_cmd = runner.invoke(app, proj_argv[1:])
        assert res_proj_cmd.exit_code == 0, res_proj_cmd.output
        assert "Hi Hermes" in res_proj_cmd.output

        scratch_argv = shlex.split(scratch_receipt["handoff_command"])
        assert scratch_argv[0] == "olympus"
        res_scratch_cmd = runner.invoke(app, scratch_argv[1:])
        assert res_scratch_cmd.exit_code == 0, res_scratch_cmd.output

        res_hermes_threads = runner.invoke(
            app, ["hermes", "threads", "--project", "pulse-app", "--home", str(home), "--json"]
        )
        assert res_hermes_threads.exit_code == 0, res_hermes_threads.output
        assert len(json.loads(res_hermes_threads.output)) == 1
    finally:
        home.chmod(0o755)
        proj_state_dir.chmod(0o755)


def test_hermes_readonly_cli_respects_scope_key_and_legacy_db_without_hermes_tables(
    tmp_path: Path,
) -> None:
    from olympus.core.store import RunStore

    ws = tmp_path / "repo"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    db_path = state_dir / "olympus.db"
    store = RunStore(db_path)

    # Create two scopes sharing the same workspace_root: ws:custom and root:<ws>
    t_root = store.get_or_create_hermes_thread(workspace_root=ws)
    store.append_hermes_message(thread_id=t_root.thread_id, role="user", content="root-scope-msg")
    t_ws = store.get_or_create_hermes_thread(workspace_id="ws-custom", workspace_root=ws)
    store.append_hermes_message(thread_id=t_ws.thread_id, role="user", content="ws-scope-msg")

    runner = CliRunner()
    res_hist = runner.invoke(
        app,
        ["hermes", "history", "--workspace", str(ws), "--state-dir", str(state_dir), "--json"],
    )
    assert res_hist.exit_code == 0, res_hist.output
    msgs = json.loads(res_hist.output)
    assert [m["content"] for m in msgs] == ["root-scope-msg"]

    # Legacy pre-Hermes SQLite DB without hermes_threads/hermes_messages returns empty cleanly
    legacy_state = tmp_path / "legacy-state"
    legacy_state.mkdir()
    legacy_db = legacy_state / "olympus.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()

    res_legacy_threads = runner.invoke(
        app,
        ["hermes", "threads", "--workspace", str(ws), "--state-dir", str(legacy_state), "--json"],
    )
    assert res_legacy_threads.exit_code == 0, res_legacy_threads.output
    assert json.loads(res_legacy_threads.output) == []

    res_legacy_hist = runner.invoke(
        app,
        ["hermes", "history", "--workspace", str(ws), "--state-dir", str(legacy_state), "--json"],
    )
    assert res_legacy_hist.exit_code == 0, res_legacy_hist.output
    assert json.loads(res_legacy_hist.output) == []
