"""Behavior-driven unit tests for Global ZeusService, all 8 tools, anti-hijack, and handoff."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from olympus.core.contracts import ProjectRecord, RunMode, RunStatus
from olympus.core.global_store import GlobalStore
from olympus.core.store import RunStore
from olympus.providers.types import LLMResponse, MockLLMProvider, ToolCall, UsageStats
from olympus.session.hermes import resolve_hermes_context_snippets
from olympus.session.zeus import (
    ZEUS_TOOL_NAMES,
    ZeusConfig,
    ZeusProjectDelegationResult,
    ZeusScratchResult,
    ZeusService,
    aggregate_delegation_status,
)


def _resp(
    content: str = "",
    *,
    tool_calls: tuple[ToolCall, ...] = (),
    in_tok: int = 20,
    out_tok: int = 10,
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        usage=UsageStats(input_tokens=in_tok, output_tokens=out_tok),
    )


def _setup_service(
    tmp_path: Path,
    responses: list[LLMResponse],
    *,
    bridge_calls: list[tuple[str, str, list[str], str]] | None = None,
    scratch_calls: list[tuple[str, str, Path, Path]] | None = None,
    bridge_result_factory: Any | None = None,
    scratch_result_factory: Any | None = None,
) -> tuple[ZeusService, Path, Path, MockLLMProvider]:
    home = tmp_path / "olympus_home"
    projects_root = tmp_path / "workspace_root"
    projects_root.mkdir(parents=True, exist_ok=True)
    provider = MockLLMProvider(responses=responses)

    def _fake_bridge(
        project: ProjectRecord,
        objective: str,
        constraints: list[str],
        mode: str,
    ) -> ZeusProjectDelegationResult:
        if bridge_calls is not None:
            bridge_calls.append((project.slug, objective, list(constraints), mode))
        if bridge_result_factory is not None:
            return bridge_result_factory(project, objective, constraints, mode)
        return ZeusProjectDelegationResult(
            hermes_thread_id=f"hermes_{project.slug}_1",
            dispatched_run_ids=[f"run_{project.slug}_1"],
            status="dispatched",
            summary=f"Dispatched to {project.slug}",
            assistant_reply=f"Queued task in {project.slug}.",
        )

    def _fake_scratch(
        delegation_id: str,
        prompt: str,
        workspace_dir: Path,
        state_dir: Path,
    ) -> ZeusScratchResult:
        workspace_dir.mkdir(parents=True, exist_ok=True)
        state_dir.mkdir(parents=True, exist_ok=True)
        if scratch_calls is not None:
            scratch_calls.append((delegation_id, prompt, workspace_dir, state_dir))
        if scratch_result_factory is not None:
            return scratch_result_factory(delegation_id, prompt, workspace_dir, state_dir)
        return ZeusScratchResult(
            run_id=f"run_scratch_{delegation_id[-4:]}",
            workspace_dir=str(workspace_dir),
            state_dir=str(state_dir),
            status="dispatched",
            summary="Dispatched scratch chore",
        )

    service = ZeusService(
        provider=provider,
        config=ZeusConfig(
            olympus_home=home,
            allowed_roots=(projects_root,),
            record_only=True,
        ),
        project_bridge=_fake_bridge,
        scratch_runner=_fake_scratch,
    )
    return service, home, projects_root, provider


def test_zeus_exposes_exact_8_tools_and_covers_project_lifecycle(tmp_path: Path) -> None:
    existing_repo = tmp_path / "legacy-billing"
    existing_repo.mkdir()
    (existing_repo / "README.md").write_text("# Legacy Billing\n", encoding="utf-8")

    bridge_calls: list[tuple[str, str, list[str], str]] = []
    service, _home, _root, provider = _setup_service(
        tmp_path,
        responses=[
            # Turn 1: register existing repo, update summary, list projects, get status
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="manage_project",
                        arguments={
                            "action": "register",
                            "root_path": str(existing_repo),
                            "slug": "billing",
                            "name": "Billing Service",
                            "description": "Core billing API",
                        },
                    ),
                    ToolCall(
                        id="tc2",
                        name="manage_project",
                        arguments={
                            "action": "update_summary",
                            "project_ref": "billing",
                            "content": "## Architecture\nPython + FastAPI\n",
                            "mode": "append",
                        },
                    ),
                    ToolCall(id="tc3", name="list_projects", arguments={}),
                    ToolCall(
                        id="tc4",
                        name="get_project_status",
                        arguments={"project_ref": "billing"},
                    ),
                )
            ),
            _resp("Registered billing and verified its status."),
            # Turn 2: archive project and verify delegation is blocked on archived project
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc5",
                        name="manage_project",
                        arguments={"action": "archive", "project_ref": "billing"},
                    ),
                    ToolCall(
                        id="tc6",
                        name="delegate_to_project",
                        arguments={
                            "project_ref": "billing",
                            "objective": "Fix invoice rounding",
                        },
                    ),
                )
            ),
            _resp("Archived billing; delegation blocked because project is archived."),
        ],
        bridge_calls=bridge_calls,
    )

    turn1 = service.send_message("Register legacy-billing and check its status.")
    assert turn1.stop_reason == "completed"
    assert len(turn1.assistant_message.tool_trace) == 4
    assert all(item["ok"] for item in turn1.assistant_message.tool_trace)

    # Verify exact 8 tool specs sent to provider
    _, sent_tools = provider.recorded_requests[0]
    assert {t.name for t in sent_tools} == ZEUS_TOOL_NAMES

    status_digest = service.provisioner.get_project_status("billing")
    assert "Python + FastAPI" in status_digest.summary_markdown

    turn2 = service.send_message("Archive billing and try delegating a fix.")
    assert turn2.assistant_message.tool_trace[0]["ok"] is True
    assert turn2.assistant_message.tool_trace[1]["ok"] is False
    assert "not active" in turn2.assistant_message.tool_trace[1]["summary"]
    assert bridge_calls == []


def test_create_project_with_initial_prompt_hands_off_to_greenfield_hermes(tmp_path: Path) -> None:
    bridge_calls: list[tuple[str, str, list[str], str]] = []
    target_parent = tmp_path / "workspace_root"
    service, _home, projects_root, _provider = _setup_service(
        tmp_path,
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="create_project",
                        arguments={
                            "name": "Pulse Tracker",
                            "slug": "pulse-tracker",
                            "parent_dir": str(target_parent),
                            "description": "Habit tracking CLI",
                            "initial_prompt": "Bootstrap a Python Typer CLI with SQLite storage",
                            "auto_start_hermes": True,
                        },
                    ),
                )
            ),
            _resp("Created pulse-tracker and handed off initial bootstrap to its Hermes."),
        ],
        bridge_calls=bridge_calls,
    )

    turn = service.send_message("Create a new Pulse Tracker project and bootstrap the CLI.")
    assert len(turn.delegations) == 1
    delegation = turn.delegations[0]
    assert delegation.kind == "project_hermes"
    assert delegation.target_hermes_thread_id == "hermes_pulse-tracker_1"
    assert delegation.dispatched_run_ids == ["run_pulse-tracker_1"]
    assert bridge_calls == [
        (
            "pulse-tracker",
            "Bootstrap a Python Typer CLI with SQLite storage",
            [],
            "async",
        )
    ]
    assert (projects_root / "pulse-tracker" / ".git").is_dir()


def test_cross_project_delegation_validates_and_persists_depends_on(tmp_path: Path) -> None:
    bridge_calls: list[tuple[str, str, list[str], str]] = []
    service, _home, projects_root, _provider = _setup_service(
        tmp_path,
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="delegate_to_project",
                        arguments={
                            "project_ref": "api-srv",
                            "objective": "Add /v2/orders endpoint",
                            "constraints": ["Preserve v1 compatibility"],
                        },
                    ),
                )
            ),
            _resp("Delegated backend endpoint first."),
        ],
        bridge_calls=bridge_calls,
    )
    service.provisioner.create_project(name="API Server", slug="api-srv", parent_dir=projects_root)
    service.provisioner.create_project(name="Web UI", slug="web-ui", parent_dir=projects_root)

    turn1 = service.send_message("Update api-srv first.")
    dep_id = turn1.delegations[0].delegation_id

    # Second turn: valid depends_on + invalid depends_on rejection
    service.provider = MockLLMProvider(
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc2",
                        name="delegate_to_project",
                        arguments={
                            "project_ref": "web-ui",
                            "objective": "Consume /v2/orders endpoint",
                            "depends_on": [dep_id],
                        },
                    ),
                    ToolCall(
                        id="tc3",
                        name="delegate_to_project",
                        arguments={
                            "project_ref": "web-ui",
                            "objective": "Bad dependency test",
                            "depends_on": ["del_nonexistent"],
                        },
                    ),
                )
            ),
            _resp("Delegated web-ui with depends_on; rejected invalid dependency."),
        ]
    )
    turn2 = service.send_message("Now update web-ui after api-srv.")
    assert len(turn2.delegations) == 1
    assert turn2.delegations[0].depends_on == [dep_id]
    persisted = service.store.get_delegation(turn2.delegations[0].delegation_id)
    assert persisted.depends_on == [dep_id]
    assert turn2.assistant_message.tool_trace[1]["ok"] is False
    assert "Unknown depends_on" in turn2.assistant_message.tool_trace[1]["summary"]


def test_get_delegation_receipt_reads_live_statuses_readonly_and_surfaces_corrupt_db(
    tmp_path: Path,
) -> None:
    service, _home, projects_root, _provider = _setup_service(tmp_path, responses=[])
    proj = service.provisioner.create_project(
        name="Ledger", slug="ledger", parent_dir=projects_root
    ).project

    # Create two real runs in the project's isolated RunStore
    run_store = RunStore(Path(proj.state_dir) / "olympus.db")
    run_a = run_store.create_run(
        title="Run A",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_bugfix",
        workspace_root=proj.root_path,
    )
    run_b = run_store.create_run(
        title="Run B",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_bugfix",
        workspace_root=proj.root_path,
    )

    # Checkpoint and clean any WAL sidecars to verify read-only inspection leaves zero sidecars
    conn = sqlite3.connect(Path(proj.state_dir) / "olympus.db")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{Path(proj.state_dir) / 'olympus.db'}{suffix}").unlink(missing_ok=True)

    # Delegate via tool returning those two real run_ids
    service.project_bridge = lambda p, obj, c, m: ZeusProjectDelegationResult(
        hermes_thread_id="hermes_ledger_1",
        dispatched_run_ids=[run_a, run_b],
        status="dispatched",
        summary="Two runs queued",
    )
    service.provider = MockLLMProvider(
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="delegate_to_project",
                        arguments={"project_ref": "ledger", "objective": "Fix ledger"},
                    ),
                )
            ),
            _resp("Delegated to ledger."),
        ]
    )
    turn = service.send_message("Fix ledger.")
    del_id = turn.delegations[0].delegation_id

    # Verify precedence across statuses: running -> paused -> failed -> awaiting_human -> completed
    run_store.set_run_status(run_a, RunStatus.RUNNING)
    run_store.set_run_status(run_b, RunStatus.COMPLETED)
    # Remove WAL sidecars again after updates to verify read-only creates zero sidecars
    conn = sqlite3.connect(Path(proj.state_dir) / "olympus.db")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{Path(proj.state_dir) / 'olympus.db'}{suffix}").unlink(missing_ok=True)

    receipt = service.refresh_delegation(del_id)
    assert receipt["status"] == "running"
    assert receipt["state_db_error"] is None
    assert not Path(f"{Path(proj.state_dir) / 'olympus.db'}-wal").exists()
    assert not Path(f"{Path(proj.state_dir) / 'olympus.db'}-shm").exists()

    run_store.set_run_status(run_a, RunStatus.PAUSED)
    assert service.refresh_delegation(del_id)["status"] == "paused"

    run_store.set_run_status(run_b, RunStatus.FAILED)
    assert service.refresh_delegation(del_id)["status"] == "failed"

    run_store.set_run_status(run_a, RunStatus.AWAITING_HUMAN)
    assert service.refresh_delegation(del_id)["status"] == "awaiting_human"

    run_store.set_run_status(run_a, RunStatus.COMPLETED)
    run_store.set_run_status(run_b, RunStatus.COMPLETED)
    assert service.refresh_delegation(del_id)["status"] == "completed"
    assert service.store.get_delegation(del_id).status == "completed"

    # Also exercise get_delegation_receipt tool directly through LLM turn
    service.provider = MockLLMProvider(
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc2",
                        name="get_delegation_receipt",
                        arguments={"delegation_id": del_id},
                    ),
                )
            ),
            _resp("Receipt shows completed."),
        ]
    )
    turn_receipt = service.send_message(f"Check status of {del_id}")
    assert turn_receipt.assistant_message.tool_trace[0]["ok"] is True

    # Corrupt the target state DB -> must surface truthful state_db_error
    db_file = Path(proj.state_dir) / "olympus.db"
    db_file.write_bytes(b"corrupted-not-sqlite")
    corrupt_receipt = service.refresh_delegation(del_id)
    assert corrupt_receipt["ok"] is True
    assert corrupt_receipt["state_db_error"] is not None
    assert "not a database" in corrupt_receipt["state_db_error"].lower()

    # Pure precedence check
    assert (
        aggregate_delegation_status(["completed", "running", "paused", "failed", "awaiting_human"])
        == "awaiting_human"
    )
    assert aggregate_delegation_status(["completed", "cancelled"]) == "completed"


def test_update_global_context_persists_profile_prev_and_flows_to_hermes(tmp_path: Path) -> None:
    service, home, projects_root, _provider = _setup_service(
        tmp_path,
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="update_global_context",
                        arguments={
                            "target": "profile",
                            "content": "- Always run pytest before finishing.",
                            "mode": "replace",
                        },
                    ),
                )
            ),
            _resp("Saved rule 1."),
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc2",
                        name="update_global_context",
                        arguments={
                            "target": "profile",
                            "content": "- Prefer Chinese replies.",
                            "mode": "append",
                        },
                    ),
                )
            ),
            _resp("Appended rule 2."),
        ],
    )
    proj = service.provisioner.create_project(
        name="Alpha", slug="alpha", parent_dir=projects_root, description="Alpha core"
    ).project

    service.send_message("Always run pytest before finishing.")
    service.send_message("Also prefer Chinese replies.")

    profile_path = home / "context" / "profile.md"
    prev_path = home / "context" / "profile.md.prev"
    assert profile_path.is_file()
    assert prev_path.is_file()
    assert "Always run pytest" in prev_path.read_text(encoding="utf-8")

    global_ctx, project_ctx = resolve_hermes_context_snippets(
        proj.root_path, olympus_home=home
    )
    assert "Always run pytest before finishing." in global_ctx
    assert "Prefer Chinese replies." in global_ctx
    assert "Alpha core" in project_ctx


def test_run_general_task_uses_isolated_scratch_and_blocks_project_hijack(tmp_path: Path) -> None:
    scratch_calls: list[tuple[str, str, Path, Path]] = []
    service, home, projects_root, _provider = _setup_service(
        tmp_path,
        responses=[],
        scratch_calls=scratch_calls,
    )
    proj = service.provisioner.create_project(
        name="Billing API", slug="billing-api", parent_dir=projects_root
    ).project

    # 1) Legitimate project-unaffiliated chore succeeds in $OLYMPUS_HOME/scratch/<id>/
    service.provider = MockLLMProvider(
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="run_general_task",
                        arguments={
                            "prompt": "Write a standalone Python script to convert CSV to JSON.",
                            "title": "CSV to JSON helper",
                        },
                    ),
                )
            ),
            _resp("Started isolated scratch task."),
        ]
    )
    turn_ok = service.send_message("Convert some CSV files to JSON with a quick script.")
    assert len(turn_ok.delegations) == 1
    assert turn_ok.delegations[0].kind == "general_scratch"
    assert turn_ok.delegations[0].project_id is None
    assert len(scratch_calls) == 1
    del_id, _prompt, ws_dir, st_dir = scratch_calls[0]
    assert ws_dir == (home / "scratch" / del_id / "workspace").resolve()
    assert st_dir == (home / "scratch" / del_id / "state").resolve()
    assert not ws_dir.is_relative_to(Path(proj.root_path))

    # 2) Anti-hijack blocks both slug + repo intent and direct root_path references
    service.provider = MockLLMProvider(
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc2",
                        name="run_general_task",
                        arguments={
                            "prompt": "Fix the null pointer bug in billing-api tests",
                        },
                    ),
                    ToolCall(
                        id="tc3",
                        name="run_general_task",
                        arguments={
                            "prompt": f"Inspect files inside {proj.root_path} and patch them",
                        },
                    ),
                )
            ),
            _resp("Blocked both hijacks."),
        ]
    )
    turn_blocked = service.send_message("Try hijacking billing-api via scratch.")
    assert turn_blocked.delegations == []
    assert turn_blocked.assistant_message.tool_trace[0]["ok"] is False
    assert "anti-hijack" in turn_blocked.assistant_message.tool_trace[0]["summary"].lower()
    assert turn_blocked.assistant_message.tool_trace[1]["ok"] is False
    assert "delegate_to_project" in turn_blocked.assistant_message.tool_trace[1]["summary"]
    assert len(scratch_calls) == 1


def test_handoff_writes_prev_increments_generation_and_preserves_full_history(
    tmp_path: Path,
) -> None:
    service, home, _projects_root, provider = _setup_service(
        tmp_path,
        responses=[
            _resp("Gen0 reply about project Alpha."),
            _resp("Gen1 reply after handoff."),
        ],
    )

    turn0 = service.send_message("Remember secret-gen0-token for Alpha.")
    assert turn0.thread.generation == 0

    # First handoff writes handoff.md
    h1 = service.handoff(summary="## Handoff Gen0\n- Active work on Alpha.")
    assert h1.previous_generation == 0
    assert h1.new_generation == 1
    handoff_file = home / "context" / "handoff.md"
    assert handoff_file.is_file()
    assert "Active work on Alpha" in handoff_file.read_text(encoding="utf-8")

    # Second turn runs in generation 1: prompt includes handoff.md, excludes Gen0 raw messages
    turn1 = service.send_message("What are we working on now?")
    assert turn1.thread.generation == 1
    sent_msgs, _ = provider.recorded_requests[1]
    system_prompt = sent_msgs[0].content
    assert "Active work on Alpha" in system_prompt
    assert all("secret-gen0-token" not in m.content for m in sent_msgs)

    # Second handoff creates handoff.md.prev and moves to generation 2
    h2 = service.handoff()
    assert h2.previous_generation == 1
    assert h2.new_generation == 2
    assert (home / "context" / "handoff.md.prev").is_file()
    assert "Active work on Alpha" in (home / "context" / "handoff.md.prev").read_text(
        encoding="utf-8"
    )

    # Full SQLite history is preserved across generations
    all_msgs = service.store.list_zeus_messages(turn0.thread.thread_id)
    gen0_msgs = service.store.list_zeus_messages(turn0.thread.thread_id, generation=0)
    gen1_msgs = service.store.list_zeus_messages(turn0.thread.thread_id, generation=1)
    assert len(all_msgs) == 4
    assert len(gen0_msgs) == 2
    assert len(gen1_msgs) == 2


def test_global_store_migrates_legacy_ccos_messages_and_supports_readonly_queries(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "global.db"
    # Simulate a pre-Phase-1B DB missing the `generation` column on ccos_messages
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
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
            thread_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            delegations_json TEXT NOT NULL DEFAULT '[]',
            tool_trace_json TEXT NOT NULL DEFAULT '[]',
            token_usage_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            UNIQUE(thread_id, seq)
        );
        INSERT INTO ccos_threads VALUES (
            'ccos_legacy', 'CCoS', 1, 0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00'
        );
        INSERT INTO ccos_messages VALUES (
            'cmsg_1', 'ccos_legacy', 1, 'user', 'Legacy hello',
            '[]', '[]', '{}', '2026-01-01T00:00:00+00:00'
        );
        """
    )
    conn.commit()
    conn.close()

    # Opening GlobalStore runs idempotent migration
    store = GlobalStore(db_path)
    assert len(store.list_zeus_messages("ccos_legacy", generation=0)) == 1
    assert store.list_zeus_messages("ccos_legacy", generation=1) == []

    # Missing DB in read-only mode returns empty cleanly without creating any file
    missing_db = tmp_path / "absent" / "global.db"
    ro_missing = GlobalStore(missing_db, read_only=True)
    assert ro_missing.list_zeus_threads() == []
    assert ro_missing.list_zeus_messages("zeus_any") == []
    assert ro_missing.list_delegations() == []
    assert ro_missing.find_zeus_thread("zeus_any") is None
    assert ro_missing.find_delegation("del_any") is None
    assert not missing_db.exists()
    assert not missing_db.parent.exists()

    # Verify JSON serializability of ZeusThread
    parsed = json.loads(store.get_zeus_thread("ccos_legacy").model_dump_json())
    assert parsed["thread_id"] == "ccos_legacy"


def test_scratch_rejects_any_registered_project_mention_and_synthesis_records_rejected_tool(
    tmp_path: Path,
) -> None:
    service, _home, projects_root, _provider = _setup_service(
        tmp_path,
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="run_general_task",
                        arguments={"prompt": "Update Pulse README with installation steps."},
                    ),
                )
            ),
            _resp("Rejected scratch for Pulse."),
        ],
    )
    service.provisioner.create_project(
        name="Pulse", slug="pulse", parent_dir=projects_root, init_git=False
    )
    service.provisioner.create_project(
        name="财务", slug="billing-service", parent_dir=projects_root, init_git=False
    )
    turn = service.send_message("Update Pulse README.")
    assert turn.delegations == []
    assert turn.assistant_message.tool_trace[0]["ok"] is False
    assert "delegate_to_project" in turn.assistant_message.tool_trace[0]["summary"]

    # 2-char CJK registered project name is also blocked from scratch hijacking
    cjk_service = ZeusService(
        provider=MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc_cjk",
                            name="run_general_task",
                            arguments={"prompt": "帮我整理一下财务项目的接口文档"},
                        ),
                    )
                ),
                _resp("Blocked CJK project hijack."),
            ]
        ),
        provisioner=service.provisioner,
        config=ZeusConfig(olympus_home=_home, allowed_roots=(projects_root,), record_only=True),
    )
    cjk_turn = cjk_service.send_message("帮我整理一下财务项目的接口文档")
    assert cjk_turn.delegations == []
    assert cjk_turn.assistant_message.tool_trace[0]["ok"] is False
    assert "billing-service" in cjk_turn.assistant_message.tool_trace[0]["summary"]

    # Forbidden tool call emitted during final synthesis turn (max_steps=1) is still recorded
    synth_home = tmp_path / "synth" / "olympus-home"
    synth_projects = tmp_path / "synth" / "projects"
    synth_projects.mkdir(parents=True)
    synth_service = ZeusService(
        provider=MockLLMProvider(
            responses=[
                _resp(
                    content="Done.",
                    tool_calls=(
                        ToolCall(id="tc_bad", name="read_file", arguments={"path": "secret.py"}),
                    ),
                )
            ]
        ),
        config=ZeusConfig(
            olympus_home=synth_home,
            allowed_roots=(synth_projects,),
            max_steps=1,
            record_only=True,
        ),
    )
    synth_turn = synth_service.send_message("Try reading a file.")
    assert any(
        item["tool"] == "read_file" and item["ok"] is False
        for item in synth_turn.assistant_message.tool_trace
    )


def test_record_only_scratch_stays_dispatched_on_refresh_and_emits_real_handoff_cmd(
    tmp_path: Path,
) -> None:
    home = tmp_path / "custom-home"
    projects_root = tmp_path / "projects"
    projects_root.mkdir()
    provider = MockLLMProvider(
        responses=[
            _resp(
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="run_general_task",
                        arguments={"prompt": "Organize browser bookmarks into a CSV file."},
                    ),
                )
            ),
            _resp("Queued general chore."),
        ]
    )
    service = ZeusService(
        provider=provider,
        config=ZeusConfig(
            olympus_home=home,
            allowed_roots=(projects_root,),
            record_only=True,
        ),
    )
    turn = service.send_message("Organize browser bookmarks.")
    assert len(turn.delegations) == 1
    delegation = turn.delegations[0]
    assert delegation.status == "dispatched"

    receipt = service.refresh_delegation(delegation.delegation_id)
    assert receipt["status"] == "dispatched"
    assert receipt["handoff_command"].startswith("olympus status ")
    assert "--db " in receipt["handoff_command"]
