"""Unit and contract tests for the zero-boundary native ``direct_agent`` workflow."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from olympus.core.contracts import BudgetPolicy, RunMode, RunStatus
from olympus.core.store import RunStore
from olympus.graph.loader import list_builtin_workflows, load_workflow
from olympus.harness.driver import (
    ActiveTurnHandle,
    DriverEvent,
    DriverTurnRequest,
    TurnOutcome,
    register_external_driver,
    unregister_external_driver,
)
from olympus.harness.opencode import (
    _build_agent_permissions,
    _OpenCodeTurn,
    _prepare_opencode_runtime,
)
from olympus.harness.pi import _PiTurn, _prepare_gateway_config
from olympus.providers.base import MockLLMProvider
from olympus.session.contracts import SessionStatus
from olympus.session.hermes import (
    HermesToolkit,
    load_workflow_catalog,
    summarize_workflow_catalog,
)
from olympus.session.runner import SessionConfig, SessionRunner


def _init_git_repo(repo_root: Path) -> None:
    repo_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    (repo_root / "README.md").write_text("# Demo Repo\n", encoding="utf-8")
    (repo_root / "notes.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )


class _RecordingDirectDriver:
    """Deterministic fake AgentDriver recording exact requests and mutating workspace."""

    name = "fake_direct"

    def __init__(
        self,
        *,
        replies: list[str],
        on_turn: Callable[[int, DriverTurnRequest], None] | None = None,
        native_session_turns: set[int] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.on_turn = on_turn
        self.native_session_turns = native_session_turns or set()
        self.requests: list[DriverTurnRequest] = []

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome:
        del on_event, on_handle
        turn_idx = len(self.requests) + 1
        self.requests.append(request)
        if self.on_turn is not None:
            self.on_turn(turn_idx, request)
        reply = self.replies[min(turn_idx - 1, len(self.replies) - 1)]
        return TurnOutcome(
            completed=True,
            stop_reason="completed",
            final_content=reply,
            steps_taken=2,
            total_input_tokens=100,
            total_output_tokens=40,
            driver_name=self.name,
            native_session_persisted=turn_idx in self.native_session_turns,
        )


def test_direct_agent_manifest_loads_and_sorts_last_in_hermes_catalog() -> None:
    assert "direct_agent" in list_builtin_workflows()
    definition = load_workflow("direct_agent")
    assert definition.name == "direct_agent"
    assert definition.family == "direct"
    assert definition.autonomy == "autonomous_hard_stops"
    assert definition.stop_after == "execute"
    assert definition.continuation_mode == "conversational"
    assert len(definition.nodes) == 1
    assert definition.nodes[0].type == "build_direct"
    assert definition.nodes[0].params["isolation_profile"] == "native"
    assert definition.nodes[0].params["skip_diff_gate"] is True
    assert definition.nodes[0].params["max_steps"] is None

    catalog = load_workflow_catalog()
    summary = summarize_workflow_catalog(catalog)
    assert summary[-1]["name"] == "direct_agent"


def test_direct_agent_worktree_multiturn_native_and_fallback_recap(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_git_repo(repo)

    def _turn_action(turn_idx: int, req: DriverTurnRequest) -> None:
        # Turn 1 writes an arbitrary untracked file in the worktree (no DiffGate block),
        # plus a non-session log file inside session_dir that must NOT fool native-session probe.
        if turn_idx == 1:
            assert req.session_dir is not None
            req.session_dir.mkdir(parents=True, exist_ok=True)
            (req.session_dir / "runtime.log").write_text("debug log line\n", encoding="utf-8")
            (req.session_dir / "runtime.jsonl").write_text('{"debug": true}\n', encoding="utf-8")
            (req.workspace_path / "scratch_out.json").write_text('{"ok": true}\n', encoding="utf-8")
        elif turn_idx == 2:
            # Turn 2 creates native session state so Turn 3 tests native-session clean pass-through.
            assert req.session_dir is not None
            req.session_dir.mkdir(parents=True, exist_ok=True)
            (req.session_dir / "session.jsonl").write_text('{"turn": 2}\n', encoding="utf-8")
            (req.workspace_path / "scratch_out.json").write_text(
                '{"ok": true, "v": 2}\n', encoding="utf-8"
            )

    driver_name = "fake_direct_mt"
    fake_driver = _RecordingDirectDriver(
        replies=[
            "Created scratch_out.json in the isolated worktree.",
            "Updated scratch_out.json to v2.",
            "Confirmed v2 is present.",
        ],
        on_turn=_turn_action,
        native_session_turns={2, 3},
    )
    register_external_driver(driver_name, lambda *_args, **_kwargs: fake_driver)
    try:
        runner = SessionRunner(
            SessionConfig(
                workspace_root=repo,
                state_dir=state_dir,
                workflow="direct_agent",
                worker_driver=driver_name,
                provider_builder=lambda *_a, **_kw: MockLLMProvider(responses=[]),
            )
        )

        # Turn 1: starts in an isolated worktree by default without touching host repo.
        env1 = runner.start(goal="Generate a quick scratch_out.json file with ok=true")
        assert env1.status == SessionStatus.COMPLETED, env1.error
        assert env1.message == "Created scratch_out.json in the isolated worktree."
        assert "scratch_out.json" in env1.changed_files
        assert not (repo / "scratch_out.json").exists(), "Host checkout must remain untouched"

        req1 = fake_driver.requests[0]
        assert req1.isolation_profile == "native"
        assert req1.strict_scope is False
        assert req1.write_scope == []
        assert req1.max_steps is None
        assert req1.session_dir is not None
        assert req1.session_id == f"olympus-{env1.run_id}"
        assert req1.workspace_path != repo
        assert "Hephaestus" not in req1.system_prompt
        assert "Bugfix" not in req1.system_prompt

        # Turn 2: natural conversational follow-up (no 'revise:' prefix) reuses worktree.
        env2 = runner.reply(run_id=env1.run_id, message="Now bump scratch_out.json to v2")
        assert env2.status == SessionStatus.COMPLETED, env2.error
        assert env2.message == "Updated scratch_out.json to v2."
        req2 = fake_driver.requests[1]
        assert req2.workspace_path == req1.workspace_path
        assert req2.session_dir == req1.session_dir
        # Because Turn 1 created no native session file, Turn 2 gets deterministic fallback recap.
        assert "Previous turns in this session:" in req2.user_prompt
        assert "Created scratch_out.json" in req2.user_prompt
        assert "Now bump scratch_out.json to v2" in req2.user_prompt

        # Turn 3: because Turn 2 created a native session file, Turn 3 sends ONLY the new follow-up.
        env3 = runner.reply(run_id=env1.run_id, message="Check that v2 is written")
        assert env3.status == SessionStatus.COMPLETED, env3.error
        assert env3.message == "Confirmed v2 is present."
        req3 = fake_driver.requests[2]
        assert req3.workspace_path == req1.workspace_path
        assert "Previous turns in this session:" not in req3.user_prompt
        assert req3.user_prompt == "Check that v2 is written"

        # Hermes receipt helper surfaces direct_agent's assistant_reply & workspace_path cleanly.
        toolkit = HermesToolkit(
            store=runner.store,
            workspace_root=repo,
            catalog=load_workflow_catalog(),
            run_dispatcher=lambda _req: (_ for _ in ()).throw(AssertionError("unexpected")),
        )
        receipt = toolkit.execute("get_run_receipt", {"run_id": env1.run_id})
        parsed = json.loads(receipt)
        assert parsed["changed_files"] == ["scratch_out.json"]
        latest_comp = parsed["verification_summary"]["latest_completion"]
        assert latest_comp["summary"]["assistant_reply"] == "Confirmed v2 is present."
        assert latest_comp["summary"]["workspace_isolation"] == "worktree"
    finally:
        unregister_external_driver(driver_name)


def test_direct_agent_shared_workspace_and_zero_edit_qa_turn(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_git_repo(repo)

    driver_name = "fake_direct_shared"
    fake_driver = _RecordingDirectDriver(replies=["The repo contains README.md and notes.txt."])
    register_external_driver(driver_name, lambda *_args, **_kwargs: fake_driver)
    try:
        runner = SessionRunner(
            SessionConfig(
                workspace_root=repo,
                state_dir=state_dir,
                workflow="direct_agent",
                workspace_isolation="shared",
                worker_driver=driver_name,
                provider_builder=lambda *_a, **_kw: MockLLMProvider(responses=[]),
            )
        )

        env = runner.start(goal="What files are in this directory?")
        assert env.status == SessionStatus.COMPLETED, env.error
        assert env.message == "The repo contains README.md and notes.txt."
        assert env.changed_files == []

        req = fake_driver.requests[0]
        assert req.workspace_path == repo
        assert req.system_prompt == ""
        assert req.isolation_profile == "native"
    finally:
        unregister_external_driver(driver_name)


def test_pi_driver_native_vs_hermetic_command_and_ambient_assets(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "olympus.db")
    store.create_run(
        run_id="run-pi-test",
        title="pi native test",
        workflow_name="direct_agent",
        mode=RunMode.EXECUTION,
        budget_policy=BudgetPolicy(),
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    session_dir = tmp_path / "driver_session"

    # Hermetic default preserves full isolation flags.
    hermetic_req = DriverTurnRequest(
        workspace_path=ws,
        env_root=ws,
        system_prompt="sys",
        user_prompt="hi",
        actor="hephaestus:build",
        strict_scope=True,
        write_scope=["README.md"],
    )
    scope_guard = tmp_path / "pi_scope_guard.ts"
    scope_guard.write_text("// stub guard\n", encoding="utf-8")

    hermetic_session = _PiTurn(
        request=hermetic_req,
        binary="pi",
        supports_rpc=True,
        store=store,
        run_id="run-pi-test",
        provider=None,
        pi_provider=None,
        thinking_level=None,
        context_window=None,
        cancel_grace_seconds=1.0,
        term_grace_seconds=1.0,
        scope_guard_path=scope_guard,
        emit=None,
    )
    hermetic_cmd = hermetic_session._build_command()
    for flag in (
        "--no-session",
        "--no-mcp",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
    ):
        assert flag in hermetic_cmd
    assert "--tools" in hermetic_cmd
    assert "--extension" in hermetic_cmd

    # Native profile removes isolation flags and wires --session-dir / --session-id.
    native_req = DriverTurnRequest(
        workspace_path=ws,
        env_root=ws,
        system_prompt="",
        user_prompt="hi",
        actor="hephaestus:direct",
        strict_scope=False,
        isolation_profile="native",
        session_dir=session_dir,
        session_id="olympus-run-pi-test",
    )
    native_session = _PiTurn(
        request=native_req,
        binary="pi",
        supports_rpc=True,
        store=store,
        run_id="run-pi-test",
        provider=None,
        pi_provider=None,
        thinking_level=None,
        context_window=None,
        cancel_grace_seconds=1.0,
        term_grace_seconds=1.0,
        scope_guard_path=scope_guard,
        emit=None,
    )
    native_cmd = native_session._build_command()
    for flag in (
        "--no-session",
        "--no-approve",
        "--no-mcp",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
        "--tools",
        "--extension",
    ):
        assert flag not in native_cmd
    assert "--approve" in native_cmd
    assert "--session-dir" in native_cmd
    assert str(session_dir) in native_cmd
    assert "--session-id" in native_cmd
    assert "olympus-run-pi-test" in native_cmd

    # Native gateway config symlinks ambient ~/.pi/agent assets while keeping Olympus models.json.
    fake_home = tmp_path / "home"
    ambient = fake_home / ".pi" / "agent"
    (ambient / "skills").mkdir(parents=True)
    (ambient / "settings.json").write_text('{"theme": "dark"}\n', encoding="utf-8")
    (ambient / "models.json").write_text('{"providers": {}}\n', encoding="utf-8")
    env = {
        "HOME": str(fake_home),
        "OPENAI_API_KEY": "sk-test-123",
        "OPENAI_BASE_URL": "https://api.example.com/v1",
    }
    _, _, cfg_dir, _ = _prepare_gateway_config(
        env,
        "gpt-4o-mini",
        isolation_profile="native",
    )
    assert cfg_dir is not None
    assert (cfg_dir / "settings.json").is_symlink()
    assert (cfg_dir / "skills").is_symlink()
    assert not (cfg_dir / "models.json").is_symlink()
    assert "olympus-gateway" in (cfg_dir / "models.json").read_text(encoding="utf-8")


def test_opencode_driver_native_profile_and_persistent_session_dir(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "olympus.db")
    store.create_run(
        run_id="run-oc-test",
        title="opencode native test",
        workflow_name="direct_agent",
        mode=RunMode.EXECUTION,
        budget_policy=BudgetPolicy(),
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    session_dir = tmp_path / "oc_session"

    native_req = DriverTurnRequest(
        workspace_path=ws,
        env_root=ws,
        system_prompt="",
        user_prompt="hello",
        actor="hephaestus:direct",
        strict_scope=False,
        isolation_profile="native",
        session_dir=session_dir,
        model="openrouter/anthropic/claude-sonnet-4",
    )
    assert _build_agent_permissions(native_req) == {"*": "allow"}

    env, effective_model, state_dir, _ = _prepare_opencode_runtime(
        native_req,
        provider=None,
        context_window=None,
    )
    assert effective_model == "openrouter/anthropic/claude-sonnet-4"
    assert state_dir == session_dir
    assert env["XDG_DATA_HOME"] == str(session_dir / "data")
    assert env["XDG_STATE_HOME"] == str(session_dir / "state")
    assert "OPENCODE_DISABLE_DEFAULT_PLUGINS" not in env
    assert "OPENCODE_DISABLE_PROJECT_CONFIG" not in env
    config_doc = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert "mcp" not in config_doc

    turn = _OpenCodeTurn(
        request=native_req,
        binary="opencode",
        store=store,
        run_id="run-oc-test",
        provider=None,
        context_window=None,
        cancel_grace_seconds=1.0,
        term_grace_seconds=1.0,
        on_event=None,
    )
    turn._state_dir = session_dir
    turn._owns_state_dir = False
    turn._handle_record({"type": "step_start", "sessionID": "ses_abc123"})
    assert (session_dir / "session_id.txt").read_text(encoding="utf-8").strip() == "ses_abc123"
    cmd_turn2 = turn._build_command()
    assert "--archived" not in cmd_turn2
    assert "--session" in cmd_turn2
    assert "ses_abc123" in cmd_turn2

    # _reap must NOT delete caller-managed persistent session_dir.
    turn._reap()
    assert session_dir.is_dir()
    assert (session_dir / "session_id.txt").is_file()
    assert store.get_run("run-oc-test")["status"] == RunStatus.CREATED


def test_direct_agent_codex_r1_regressions(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_git_repo(repo)
    # Pre-existing untracked host file must NOT leak into isolated worktree changed_files.
    (repo / "host_dirty.tmp").write_text("host only\n", encoding="utf-8")

    long_tail = "END_MARKER_5020"
    long_reply = ("A" * 5005) + long_tail

    driver_name = "fake_direct_r1"
    fake_driver = _RecordingDirectDriver(replies=[long_reply, "continued cleanly"])
    register_external_driver(driver_name, lambda *_a, **_kw: fake_driver)
    try:
        wt_runner = SessionRunner(
            SessionConfig(
                workspace_root=repo,
                state_dir=state_dir,
                workflow="direct_agent",
                worker_driver=driver_name,
                provider_builder=lambda *_a, **_kw: MockLLMProvider(responses=[]),
            )
        )
        env1 = wt_runner.start(goal="Answer with a long report")
        assert env1.status == SessionStatus.COMPLETED, env1.error
        # Fix #6: full reply preserved without 4000-char truncation.
        assert env1.message == long_reply
        assert env1.message.endswith(long_tail)
        # Fix #7a: host dirty file is NOT reported for isolated worktree zero-edit run.
        assert env1.changed_files == []

        # Fix #1 (reverse) + Fix #2: reply via a shared-configured runner stays in worktree,
        # and a 2-char Chinese follow-up ("继续") reopens cleanly without 'revise:' gate.
        shared_runner = SessionRunner(
            SessionConfig(
                workspace_root=repo,
                state_dir=state_dir,
                workflow="direct_agent",
                workspace_isolation="shared",
                worker_driver=driver_name,
                provider_builder=lambda *_a, **_kw: MockLLMProvider(responses=[]),
            )
        )
        env2 = shared_runner.reply(run_id=env1.run_id, message="继续")
        assert env2.status == SessionStatus.COMPLETED, env2.error
        assert fake_driver.requests[1].workspace_path == fake_driver.requests[0].workspace_path
        assert fake_driver.requests[1].workspace_path != repo
    finally:
        unregister_external_driver(driver_name)

    # Fix #1 (forward) + Fix #7b: shared run stays shared across default runner reply,
    # and committed edits in shared mode are still captured in changed_files and diff.patch.
    def _commit_edit(turn_idx: int, req: DriverTurnRequest) -> None:
        if turn_idx == 1:
            (req.workspace_path / "notes.txt").write_text("v2 committed\n", encoding="utf-8")
            (req.workspace_path / "船名.txt").write_text("海巡01\n", encoding="utf-8")
            subprocess.run(
                ["git", "add", "notes.txt", "船名.txt"],
                cwd=req.workspace_path,
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "commit", "-m", "agent commit"],
                cwd=req.workspace_path,
                check=True,
                capture_output=True,
            )

    driver_shared = "fake_direct_r1_shared"
    shared_fake = _RecordingDirectDriver(
        replies=["Committed notes.txt", "Still in shared"],
        on_turn=_commit_edit,
    )
    register_external_driver(driver_shared, lambda *_a, **_kw: shared_fake)
    try:
        s_runner = SessionRunner(
            SessionConfig(
                workspace_root=repo,
                state_dir=state_dir,
                workflow="direct_agent",
                workspace_isolation="shared",
                worker_driver=driver_shared,
                provider_builder=lambda *_a, **_kw: MockLLMProvider(responses=[]),
            )
        )
        s_env1 = s_runner.start(goal="Update and commit notes.txt")
        assert s_env1.status == SessionStatus.COMPLETED, s_env1.error
        assert "notes.txt" in s_env1.changed_files
        assert "船名.txt" in s_env1.changed_files
        patch_file = state_dir / "runs" / s_env1.run_id / "craft" / "diff.patch"
        assert "v2 committed" in patch_file.read_text(encoding="utf-8")

        default_runner = SessionRunner(
            SessionConfig(
                workspace_root=repo,
                state_dir=state_dir,
                workflow="direct_agent",
                worker_driver=driver_shared,
                provider_builder=lambda *_a, **_kw: MockLLMProvider(responses=[]),
            )
        )
        s_env2 = default_runner.reply(run_id=s_env1.run_id, message="继续")
        assert s_env2.status == SessionStatus.COMPLETED, s_env2.error
        assert shared_fake.requests[1].workspace_path == repo
    finally:
        unregister_external_driver(driver_shared)

    # Fix #5: OpenCode native runtime preserves caller OPENCODE_CONFIG / OPENCODE_CONFIG_DIR.
    custom_cfg = tmp_path / "custom-opencode.json"
    custom_cfg.write_text('{"plugin": []}\n', encoding="utf-8")
    custom_dir = tmp_path / "custom-oc-dir"
    custom_dir.mkdir()
    monkeypatch.setenv("OPENCODE_CONFIG", str(custom_cfg))
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(custom_dir))
    oc_env, _, _, _ = _prepare_opencode_runtime(
        DriverTurnRequest(
            workspace_path=repo,
            env_root=repo,
            system_prompt="",
            user_prompt="hi",
            actor="hephaestus:direct",
            strict_scope=False,
            isolation_profile="native",
            session_dir=tmp_path / "oc_sess",
            model="openrouter/anthropic/claude-sonnet-4",
        ),
        provider=None,
        context_window=None,
    )
    assert oc_env.get("OPENCODE_CONFIG") == str(custom_cfg)
    assert oc_env.get("OPENCODE_CONFIG_DIR") == str(custom_dir)
