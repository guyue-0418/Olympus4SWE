"""Behavioral tests for Hermes workspace-scoped CoS master router (Issue #228)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from olympus.cli.app import app as root_cli_app
from olympus.cli.hermes_cmd import hermes_app
from olympus.cli.session_cmd import session_app
from olympus.core.contracts import (
    HermesDispatchedRun,
    RunMode,
    RunStatus,
)
from olympus.core.store import ConcurrencyConflictError, NotFoundError, RunStore
from olympus.graph.loader import load_workflow
from olympus.providers.base import (
    ChatMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolSpec,
    UsageStats,
)
from olympus.session.contracts import PauseKind, SessionStatus, StepMode
from olympus.session.hermes import (
    HermesConfig,
    HermesDispatchRequest,
    HermesService,
    HermesToolkit,
    load_workflow_catalog,
    summarize_workflow_catalog,
)
from olympus.session.runner import SessionConfig, SessionRunner
from olympus.web.schemas import CreateRunRequest
from olympus.web.server import AriadneApp, create_fastapi_app
from olympus.web.supervisor import RunSupervisor


class ScriptedProvider(LLMProvider):
    """Deterministic multi-turn provider replaying scripted tool calls and responses."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.model_name = "scripted-hermes-test"

    def complete(
        self,
        *,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": [t.name for t in tools],
                "temperature": temperature,
            }
        )
        if not self._responses:
            return LLMResponse(content="Fallback response.", usage=UsageStats(10, 5))
        return self._responses.pop(0)


def _sample_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "repo"
    (ws / "src" / "auth").mkdir(parents=True)
    (ws / "src" / "auth" / "login.py").write_text(
        "def login(user: str) -> bool:\n    return bool(user)\n",
        encoding="utf-8",
    )
    (ws / "bench").mkdir(parents=True)
    (ws / "bench" / "perf.py").write_text("print('ms=12.5')\n", encoding="utf-8")
    return ws


def test_hermes_store_workspace_scoped_threads_and_messages(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "olympus.db")
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    t1 = store.get_or_create_hermes_thread(workspace_id="ws-1", workspace_root=ws_a)
    t1_again = store.get_or_create_hermes_thread(workspace_id="ws-1", workspace_root=ws_a)
    t2 = store.get_or_create_hermes_thread(workspace_id="ws-2", workspace_root=ws_b)
    t_root = store.get_or_create_hermes_thread(workspace_root=ws_a)
    t_global = store.get_or_create_hermes_thread()

    assert t1.thread_id == t1_again.thread_id
    assert t1.pinned is True
    assert len({t1.thread_id, t2.thread_id, t_root.thread_id, t_global.thread_id}) == 4

    m1 = store.append_hermes_message(t1.thread_id, role="user", content="fix login")
    card = HermesDispatchedRun(
        run_id="run-123",
        title="Fix login",
        workflow_name="pstack_bugfix",
        workflow_family="pstack",
        dispatch_mode="autonomous",
        status="created",
        scope_paths=["src/auth/login.py"],
        rationale="unknown-cause bug",
    )
    m2 = store.append_hermes_message(
        t1.thread_id,
        role="assistant",
        content="Dispatched pstack_bugfix.",
        dispatched_runs=[card],
        tool_trace=[{"tool": "dispatch_run", "ok": True}],
        token_usage={"input_tokens": 120, "output_tokens": 45},
    )

    assert m1.seq == 1
    assert m2.seq == 2
    loaded = store.list_hermes_messages(t1.thread_id)
    assert [m.seq for m in loaded] == [1, 2]
    assert loaded[1].dispatched_runs == [card]
    assert loaded[1].token_usage == {"input_tokens": 120, "output_tokens": 45}

    threads = store.list_hermes_threads(workspace_id="ws-1")
    assert len(threads) == 1
    assert threads[0].message_count == 2

    deleted = store.reset_hermes_thread(t1.thread_id)
    assert deleted == 2
    assert store.list_hermes_messages(t1.thread_id) == []
    assert store.get_hermes_thread(t1.thread_id) is not None

    with pytest.raises(NotFoundError):
        store.append_hermes_message("hermes-missing", role="user", content="hi")
    with pytest.raises(NotFoundError):
        store.reset_hermes_thread("hermes-missing")


def test_investigate_manifest_is_read_only_and_catalog_exposes_all_10_workflows() -> None:
    investigate = load_workflow("investigate")
    assert investigate.autonomy == "read_only"

    catalog = load_workflow_catalog()
    ordered_summary = summarize_workflow_catalog(catalog)
    assert ordered_summary[-1]["name"] == "direct_agent"
    summary = {entry["name"]: entry for entry in ordered_summary}
    assert set(summary) == {
        "full_sdlc_tdd",
        "product_blueprint",
        "deliberative_blueprint",
        "repo_fast_patch",
        "investigate",
        "pstack_bugfix",
        "pstack_craft",
        "pstack_arena",
        "pstack_hillclimb",
        "direct_agent",
    }
    assert summary["direct_agent"]["family"] == "direct"
    assert summary["direct_agent"]["mutates_workspace"] is True
    assert summary["direct_agent"]["dispatch_mode"] == "autonomous"
    assert summary["direct_agent"]["default_scope_enforcement"] == "advisory"
    assert summary["investigate"]["mutates_workspace"] is False
    assert summary["investigate"]["autonomy"] == "read_only"
    assert summary["investigate"]["cost_tier"] == "low"
    assert summary["product_blueprint"]["mutates_workspace"] is False
    assert summary["product_blueprint"]["dispatch_mode"] == "collaborative"
    assert summary["product_blueprint"]["cost_tier"] == "medium"
    assert summary["deliberative_blueprint"]["mutates_workspace"] is False
    assert summary["deliberative_blueprint"]["dispatch_mode"] == "collaborative"
    assert summary["deliberative_blueprint"]["cost_tier"] == "very_high"
    assert summary["full_sdlc_tdd"]["dispatch_mode"] == "collaborative"
    assert summary["pstack_bugfix"]["dispatch_mode"] == "autonomous"
    assert summary["pstack_bugfix"]["default_scope_enforcement"] == "advisory"
    assert summary["repo_fast_patch"]["default_scope_enforcement"] == "strict"
    assert summary["pstack_hillclimb"]["requires_hillclimb_config"] is True
    assert summary["pstack_hillclimb"]["default_scope_enforcement"] == "strict"
    for entry in summary.values():
        assert entry["routing_cue"], f"Missing routing_cue on {entry['name']}"


def test_hermes_toolkit_is_strictly_read_only_and_blocks_write_or_shell_tools(
    tmp_path: Path,
) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    dispatched: list[HermesDispatchRequest] = []

    def _dispatch(req: HermesDispatchRequest) -> HermesDispatchedRun:
        dispatched.append(req)
        return HermesDispatchedRun(
            run_id="run-1",
            title=req.title,
            workflow_name=req.workflow_name,
            workflow_family=req.workflow_family,
            dispatch_mode=req.dispatch_mode,
        )

    toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=_dispatch,
        workspace_root=ws,
    )
    names = {spec.name for spec in toolkit.tool_specs()}
    assert names == {
        "read_file",
        "glob_files",
        "grep_files",
        "list_workflows",
        "dispatch_run",
        "list_runs",
        "get_run_receipt",
    }
    assert "write_file" not in names
    assert "edit_file" not in names
    assert "run_bash" not in names

    # Positive read-only control
    hook = toolkit.as_pre_tool_hook()
    login_path = str((ws / "src" / "auth" / "login.py").resolve())
    assert hook("read_file", {"path": login_path})[0] is True
    assert "def login" in toolkit.execute("read_file", {"path": login_path})

    # Negative controls: write/bash tools and path escape must be blocked
    for forbidden in ("write_file", "edit_file", "run_bash"):
        allowed, reason = hook(forbidden, {"path": login_path, "command": "rm -rf /"})
        assert allowed is False
        assert "read-only" in reason.lower()
        assert toolkit.execute(forbidden, {"path": login_path}).startswith("Error:")

    outside = str((tmp_path / "outside.txt").resolve())
    allowed_out, _ = hook("read_file", {"path": outside})
    assert allowed_out is False


def test_hermes_dispatch_run_deterministic_guards(tmp_path: Path) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    captured: list[HermesDispatchRequest] = []

    def _dispatch(req: HermesDispatchRequest) -> HermesDispatchedRun:
        captured.append(req)
        return HermesDispatchedRun(
            run_id=f"run-{len(captured)}",
            title=req.title,
            workflow_name=req.workflow_name,
            workflow_family=req.workflow_family,
            dispatch_mode=req.dispatch_mode,
            scope_paths=list(req.scope_paths),
        )

    toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=_dispatch,
        workspace_root=ws,
    )

    # 1. Unknown workflow
    out_unknown = toolkit.execute(
        "dispatch_run",
        {"workflow_name": "nonexistent_wf", "title": "T", "raw_input": "Do something"},
    )
    assert out_unknown.startswith("Error: unknown workflow")
    assert not captured

    # 2. spec_only cannot dispatch mutating workflow
    out_spec = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_craft",
            "title": "Build feature",
            "raw_input": "Build feature",
            "workspace_mode": "spec_only",
        },
    )
    assert "spec_only" in out_spec
    assert not captured

    # 3. pstack_hillclimb without hillclimb_config is rejected deterministically
    out_missing_hc = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Optimize login",
            "raw_input": "Make login faster",
        },
    )
    assert "requires a valid 'hillclimb_config'" in out_missing_hc
    assert "pstack_craft" in out_missing_hc
    assert not captured

    # 4. pstack_hillclimb with overlapping frozen_harness_paths & write_scope is rejected
    out_bad_hc = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Optimize login",
            "raw_input": "Make login faster",
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/perf.py"],
                "metric_command": "python bench/perf.py",
                "metric_regex": r"ms=([0-9.]+)",
                "direction": "minimize",
                "write_scope": ["bench/perf.py"],
            },
        },
    )
    assert "invalid hillclimb_config" in out_bad_hc
    assert not captured

    # 5. Valid pstack_hillclimb succeeds and normalizes absolute scope_paths inside workspace
    out_ok_hc = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Optimize login",
            "raw_input": "Reduce login latency using bench/perf.py",
            "scope_paths": [str((ws / "src" / "auth" / "login.py").resolve())],
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/perf.py"],
                "metric_command": "python bench/perf.py",
                "metric_regex": r"ms=([0-9.]+)",
                "direction": "minimize",
                "write_scope": ["src/auth/login.py"],
            },
        },
    )
    parsed = json.loads(out_ok_hc)
    assert parsed["ok"] is True
    assert parsed["workflow_name"] == "pstack_hillclimb"
    assert captured[0].scope_paths == ["src/auth/login.py"]
    assert captured[0].hillclimb_config is not None


def test_hermes_service_inspects_repo_dispatches_and_reads_receipts(tmp_path: Path) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    existing_run = store.create_run(
        title="Existing run",
        mode=RunMode.EXECUTION,
        workflow_name="investigate",
        workspace_root=ws,
        actor="test",
    )

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="tc1", name="glob_files", arguments={"pattern": "**/*.py"}),
                    ToolCall(id="tc2", name="list_runs", arguments={"limit": 5}),
                ),
                usage=UsageStats(100, 30),
            ),
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="tc3",
                        name="get_run_receipt",
                        arguments={"run_id": existing_run},
                    ),
                    ToolCall(
                        id="tc4",
                        name="dispatch_run",
                        arguments={
                            "workflow_name": "pstack_bugfix",
                            "title": "Fix login empty user bug",
                            "raw_input": "Reproduce and fix login bug in src/auth/login.py",
                            "scope_paths": ["src/auth/login.py"],
                            "rationale": "Unknown-cause bug needing failing test first.",
                        },
                    ),
                ),
                usage=UsageStats(140, 40),
            ),
            LLMResponse(
                content="已派发 pstack_bugfix 处理登录缺陷，范围锁定 src/auth/login.py。",
                usage=UsageStats(160, 25),
            ),
        ]
    )

    service = HermesService(
        store=store,
        provider=provider,
        config=HermesConfig(workspace_root=ws),
    )
    turn, requests = service.send_message("登录接口偶发异常，请先复现再修复")

    assert len(requests) == 1
    assert requests[0].workflow_name == "pstack_bugfix"
    assert requests[0].scope_paths == ["src/auth/login.py"]
    assert len(turn.dispatched_runs) == 1
    assert turn.dispatched_runs[0].dispatch_mode == "autonomous"
    assert "pstack_bugfix" in turn.assistant_message.content

    # Persisted in SQLite for Web/CLI replay
    msgs = service.list_messages(turn.thread.thread_id)
    assert len(msgs) == 2
    assert msgs[1].dispatched_runs[0].run_id == turn.dispatched_runs[0].run_id
    assert any(item["tool"] == "get_run_receipt" and item["ok"] for item in msgs[1].tool_trace)

    # Dispatched run itself exists in RunStore with hermes metadata
    run_events = store.list_events(turn.dispatched_runs[0].run_id)
    assert any(
        ev.event_type == "graph.input_recorded" and ev.payload.get("dispatched_by") == "hermes"
        for ev in run_events
    )


def test_hermes_blocks_malicious_write_tool_call_inside_agent_loop(tmp_path: Path) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    target = ws / "src" / "auth" / "login.py"
    original = target.read_text(encoding="utf-8")

    provider = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="tc-bad",
                        name="write_file",
                        arguments={"path": str(target.resolve()), "content": "HACKED"},
                    ),
                ),
                usage=UsageStats(50, 15),
            ),
            LLMResponse(
                content="I am read-only and cannot edit files directly.",
                usage=UsageStats(60, 15),
            ),
        ]
    )
    service = HermesService(store=store, provider=provider, config=HermesConfig(workspace_root=ws))
    turn, requests = service.send_message("Edit login.py directly")

    assert not requests
    assert target.read_text(encoding="utf-8") == original
    assert "read-only" in turn.assistant_message.content.lower()


def test_session_runner_auto_workflow_clarify_then_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _sample_workspace(tmp_path)
    state_dir = tmp_path / "state"

    # Turn 1: Hermes asks a clarifying question instead of dispatching.
    clarify_provider = ScriptedProvider(
        [
            LLMResponse(
                content="你希望只读排查根因（investigate），还是直接复现并修复（pstack_bugfix）？",
                usage=UsageStats(80, 20),
            )
        ]
    )
    runner_1 = SessionRunner(
        SessionConfig(
            workspace_root=ws,
            state_dir=state_dir,
            workflow="auto",
            step_mode=StepMode.PLAN_ONLY,
            provider="mock",
            provider_builder=lambda **_: clarify_provider,
        )
    )
    env1 = runner_1.start(goal="登录接口报 500，帮我看看")
    assert env1.status == SessionStatus.NEEDS_INPUT
    assert env1.pause_kind == PauseKind.CLARIFY
    assert env1.workflow == "auto"
    assert env1.run_id.startswith("hermes-")
    assert "investigate" in env1.message

    # Turn 2: user replies to Hermes thread; Hermes dispatches investigate (runs to completion).
    def _fake_explore(state: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        del state, params
        return {"route": "done", "evidence_brief": {"summary": "checked"}}

    monkeypatch.setitem(
        __import__("olympus.graph.loader", fromlist=["_HANDLERS"])._HANDLERS,
        "explore_reproduce",
        _fake_explore,
    )

    dispatch_provider = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="tc-disp",
                        name="dispatch_run",
                        arguments={
                            "workflow_name": "investigate",
                            "title": "Investigate login 500",
                            "raw_input": (
                                "Perform read-only root-cause forensics on src/auth/login.py"
                            ),
                            "scope_paths": ["src/auth/login.py"],
                        },
                    ),
                ),
                usage=UsageStats(90, 25),
            ),
            LLMResponse(content="已派发 investigate 只读排查。", usage=UsageStats(100, 15)),
        ]
    )
    runner_2 = SessionRunner(
        SessionConfig(
            workspace_root=ws,
            state_dir=state_dir,
            workflow="auto",
            step_mode=StepMode.EXECUTE,
            provider="mock",
            provider_builder=lambda **_: dispatch_provider,
        )
    )
    env2 = runner_2.reply(run_id=env1.run_id, message="先只读排查，不要改代码")
    assert env2.status == SessionStatus.COMPLETED
    assert env2.workflow == "investigate"
    assert env2.run_id != env1.run_id


def test_cli_hermes_commands_and_session_hillclimb_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _sample_workspace(tmp_path)
    state_dir = tmp_path / "state"
    runner = CliRunner()

    scripted = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="tc1",
                        name="dispatch_run",
                        arguments={
                            "workflow_name": "product_blueprint",
                            "title": "Billing RFC",
                            "raw_input": (
                                "Draft an architecture blueprint for multi-tenant billing."
                            ),
                        },
                    ),
                ),
                usage=UsageStats(70, 20),
            ),
            LLMResponse(
                content="已拉起 product_blueprint 供你直接对齐架构。",
                usage=UsageStats(80, 20),
            ),
        ]
    )
    monkeypatch.setattr("olympus.cli.hermes_cmd.build_session_provider", lambda **_: scripted)

    res_ask = runner.invoke(
        hermes_app,
        [
            "ask",
            "给我出一份多租户计费架构蓝图，不写代码",
            "--workspace",
            str(ws),
            "--state-dir",
            str(state_dir),
            "--record-only",
            "--json",
        ],
    )
    assert res_ask.exit_code == 0, res_ask.output
    payload = json.loads(res_ask.output)
    assert payload["dispatched_runs"][0]["workflow_name"] == "product_blueprint"
    assert payload["dispatched_runs"][0]["dispatch_mode"] == "collaborative"

    res_threads = runner.invoke(
        hermes_app,
        ["threads", "--workspace", str(ws), "--state-dir", str(state_dir), "--json"],
    )
    assert res_threads.exit_code == 0
    threads = json.loads(res_threads.output)
    assert len(threads) == 1
    assert threads[0]["message_count"] == 2

    res_history = runner.invoke(
        hermes_app,
        ["history", "--workspace", str(ws), "--state-dir", str(state_dir)],
    )
    assert res_history.exit_code == 0
    assert "product_blueprint" in res_history.output

    res_reset = runner.invoke(
        hermes_app,
        ["reset", "--workspace", str(ws), "--state-dir", str(state_dir)],
    )
    assert res_reset.exit_code == 0
    assert "cleared 2 messages" in res_reset.output

    # Root CLI mounts `hermes`
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    res_help = runner.invoke(root_cli_app, ["--help"], env={"NO_COLOR": "1", "COLUMNS": "140"})
    assert res_help.exit_code == 0
    assert "hermes" in ansi_re.sub("", res_help.output)
    assert "zeus" in ansi_re.sub("", res_help.output)

    # Session CLI exposes --hillclimb-config
    res_sess_help = runner.invoke(
        session_app, ["start", "--help"], env={"NO_COLOR": "1", "COLUMNS": "140"}
    )
    assert res_sess_help.exit_code == 0
    assert "--hillclimb-config" in ansi_re.sub("", res_sess_help.output)


def test_web_create_run_request_and_supervisor_pass_hillclimb_config(tmp_path: Path) -> None:
    ws = _sample_workspace(tmp_path)
    hc = {
        "frozen_harness_paths": ["bench/perf.py"],
        "metric_command": "python bench/perf.py",
        "metric_regex": r"ms=([0-9.]+)",
        "direction": "minimize",
        "write_scope": ["src/auth/login.py"],
    }
    req = CreateRunRequest(
        raw_input="Optimize login latency",
        workflow_name="pstack_hillclimb",
        hillclimb_config=hc,
    )
    assert req.hillclimb_config == hc

    store = RunStore(tmp_path / "web.db")
    supervisor = RunSupervisor(store=store, workspace_root=ws)

    # Invalid hillclimb_config fails fast at boundary with ValueError (HTTP 400 in API)
    with pytest.raises(ValueError, match="Invalid hillclimb_config"):
        supervisor.start_run(
            title="Bad HC",
            raw_input="Optimize",
            workflow_name="pstack_hillclimb",
            workspace_root=ws,
            hillclimb_config={**hc, "write_scope": ["bench/perf.py"]},
            sync=False,
        )

    # Missing hillclimb_config for pstack_hillclimb fails fast before creating a run
    with pytest.raises(ValueError, match="requires a valid 'hillclimb_config'"):
        supervisor.start_run(
            title="Missing HC",
            raw_input="Optimize",
            workflow_name="pstack_hillclimb",
            workspace_root=ws,
            sync=False,
        )

    # Actual FastAPI POST /api/runs returns HTTP 400 (not 500) without creating runs
    api = create_fastapi_app(AriadneApp(store=store, workspace_root=ws))
    client = TestClient(api)
    resp_bad = client.post(
        "/api/runs",
        json={
            "raw_input": "Optimize latency",
            "workflow_name": "pstack_hillclimb",
            "workspace_root": str(ws),
            "hillclimb_config": {**hc, "write_scope": ["bench/perf.py"]},
        },
    )
    assert resp_bad.status_code == 400, resp_bad.text
    resp_missing = client.post(
        "/api/runs",
        json={
            "raw_input": "Optimize latency",
            "workflow_name": "pstack_hillclimb",
            "workspace_root": str(ws),
        },
    )
    assert resp_missing.status_code == 400, resp_missing.text
    assert store.list_runs() == []

    # Valid hillclimb_config persists on graph.input_recorded and reloads cleanly
    captured_launch: list[str] = []

    def _fake_launch(run_id: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        captured_launch.append(run_id)
        return {"run_id": run_id, "workflow": "pstack_hillclimb", "status": "queued"}

    supervisor._launch = _fake_launch  # type: ignore[method-assign]
    started = supervisor.start_run(
        title="Good HC",
        raw_input="Optimize login latency",
        workflow_name="pstack_hillclimb",
        workspace_root=ws,
        hillclimb_config=hc,
        sync=False,
    )
    run_id = started["run_id"]
    assert captured_launch == [run_id]
    recorded = supervisor._recorded_hillclimb_config(run_id)
    assert recorded is not None
    assert recorded["frozen_harness_paths"] == ["bench/perf.py"]
    assert recorded["write_scope"] == ["src/auth/login.py"]


def test_hermes_enforces_workspace_isolation_caller_locks_and_scope_paths(
    tmp_path: Path,
) -> None:
    ws_a = _sample_workspace(tmp_path / "a")
    ws_b = _sample_workspace(tmp_path / "b")
    (ws_a / ".github" / "workflows").mkdir(parents=True)
    (ws_a / ".github" / "workflows" / "ci.yml").write_text("name: ci\n", encoding="utf-8")
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")
    symlink_escape = ws_a / "escape.txt"
    symlink_escape.symlink_to(outside_file)

    store = RunStore(tmp_path / "shared.db")
    run_a = store.create_run(
        title="Run A",
        mode=RunMode.EXECUTION,
        workflow_name="investigate",
        workspace_root=ws_a,
        actor="test",
    )
    store.append_event(
        run_id=run_a,
        stage="craft",
        event_type="craft.build_completed",
        actor="hephaestus",
        payload={"changed_paths": ["src/auth/login.py"]},
    )
    store.append_event(
        run_id=run_a,
        stage="craft",
        event_type="craft.verify_recorded",
        actor="argus",
        payload={"passed": True, "check_count": 2, "summary": "All checks passed."},
    )
    # Trailing session.completed must NOT clobber latest_verification
    store.append_event(
        run_id=run_a,
        stage="session",
        event_type="session.completed",
        actor="session",
        payload={"changed_files": ["src/auth/login.py"]},
    )
    run_b = store.create_run(
        title="Run B",
        mode=RunMode.EXECUTION,
        workflow_name="investigate",
        workspace_root=ws_b,
        actor="test",
    )

    # 1. Thread workspace mismatch is rejected before history or dispatch
    thread_a = store.get_or_create_hermes_thread(workspace_root=ws_a)
    svc_b = HermesService(
        store=store,
        provider=ScriptedProvider([]),
        config=HermesConfig(workspace_root=ws_b),
    )
    with pytest.raises(ValueError, match="bound to workspace"):
        svc_b.send_message("continue", thread_id=thread_a.thread_id)

    # 2. list_runs (SQL-filtered before LIMIT) and get_run_receipt enforce workspace isolation
    captured: list[HermesDispatchRequest] = []
    toolkit_a = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=lambda req: (
            captured.append(req)
            or HermesDispatchedRun(
                run_id="r-a",
                title=req.title,
                workflow_name=req.workflow_name,
            )
        ),
        workspace_root=ws_a,
        default_workspace_mode="brownfield",
    )
    listed = json.loads(toolkit_a.execute("list_runs", {"limit": 1}))
    assert [r["run_id"] for r in listed["runs"]] == [run_a]
    receipt_a = json.loads(toolkit_a.execute("get_run_receipt", {"run_id": run_a}))
    assert receipt_a["changed_files"] == ["src/auth/login.py"]
    latest_ver = receipt_a["verification_summary"]["latest_verification"]
    assert latest_ver["event_type"] == "craft.verify_recorded"
    assert latest_ver["summary"]["passed"] is True
    assert latest_ver["summary"]["check_count"] == 2
    denied_b = toolkit_a.execute("get_run_receipt", {"run_id": run_b})
    assert "outside this Hermes thread's workspace" in denied_b

    # 3. scope_paths preserves leading-dot paths (.github) and blocks traversal/symlinks
    out_dot = json.loads(
        toolkit_a.execute(
            "dispatch_run",
            {
                "workflow_name": "repo_fast_patch",
                "title": "Update CI",
                "raw_input": "Update CI config",
                "scope_paths": [".github/workflows/ci.yml", "./src/auth/login.py"],
            },
        )
    )
    assert out_dot["ok"] is True
    assert captured[-1].scope_paths == [".github/workflows/ci.yml", "src/auth/login.py"]

    assert "traverse" in toolkit_a.execute(
        "dispatch_run",
        {
            "workflow_name": "repo_fast_patch",
            "title": "Bad traversal",
            "raw_input": "Bad",
            "scope_paths": ["../secret.txt"],
        },
    )
    assert "escapes workspace root" in toolkit_a.execute(
        "dispatch_run",
        {
            "workflow_name": "repo_fast_patch",
            "title": "Bad symlink",
            "raw_input": "Bad",
            "scope_paths": ["escape.txt"],
        },
    )
    assert ".." in toolkit_a.execute(
        "dispatch_run",
        {
            "workflow_name": "repo_fast_patch",
            "title": "Bad absolute dotdot",
            "raw_input": "Bad",
            "scope_paths": [f"{ws_a.resolve()}/src/../src/auth/login.py"],
        },
    )

    # 4. Caller-locked spec_only cannot be relaxed by model passing workspace_mode="brownfield"
    spec_toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=lambda req: HermesDispatchedRun(
            run_id="r-spec", title=req.title, workflow_name=req.workflow_name
        ),
        workspace_root=ws_a,
        default_workspace_mode="spec_only",
    )
    denied_relax = spec_toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_craft",
            "title": "Mutate anyway",
            "raw_input": "Edit files",
            "workspace_mode": "brownfield",
        },
    )
    assert "spec_only" in denied_relax

    # 5. Model-fabricated nonexistent frozen_harness_paths is rejected; caller config wins
    bad_fabricated = toolkit_a.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Fake bench",
            "raw_input": "Speed up",
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/does_not_exist.py"],
                "metric_command": "python bench/does_not_exist.py",
                "metric_regex": r"ms=([0-9.]+)",
                "direction": "minimize",
                "write_scope": ["src/auth/login.py"],
            },
        },
    )
    assert "does not exist as a file" in bad_fabricated

    caller_hc = {
        "frozen_harness_paths": ["bench/perf.py"],
        "metric_command": "python bench/perf.py",
        "metric_regex": r"ms=([0-9.]+)",
        "direction": "minimize",
        "write_scope": ["src/auth/login.py"],
    }
    captured_hc: list[HermesDispatchRequest] = []
    locked_hc_toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=lambda req: (
            captured_hc.append(req)
            or HermesDispatchedRun(
                run_id="r-hc", title=req.title, workflow_name=req.workflow_name
            )
        ),
        workspace_root=ws_a,
        default_hillclimb_config=caller_hc,
    )
    out_locked = json.loads(
        locked_hc_toolkit.execute(
            "dispatch_run",
            {
                "workflow_name": "pstack_hillclimb",
                "title": "Optimize",
                "raw_input": "Optimize",
                "hillclimb_config": {
                    "frozen_harness_paths": ["bench/perf.py"],
                    "metric_command": "echo HIJACKED",
                    "metric_regex": r"ms=([0-9.]+)",
                    "direction": "maximize",
                    "write_scope": ["src/auth/login.py"],
                },
            },
        )
    )
    assert out_locked["ok"] is True
    assert captured_hc[0].hillclimb_config is not None
    assert captured_hc[0].hillclimb_config["metric_command"] == "python bench/perf.py"
    assert captured_hc[0].hillclimb_config["direction"] == "minimize"


def test_session_runner_auto_preserves_plan_only_constraints_and_real_run_id_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _sample_workspace(tmp_path)
    state_dir = tmp_path / "state"
    ws_other = _sample_workspace(tmp_path / "other")

    # Start in PLAN_ONLY with custom title & constraints; Hermes asks clarifying question.
    runner_1 = SessionRunner(
        SessionConfig(
            workspace_root=ws,
            state_dir=state_dir,
            workflow="auto",
            step_mode=StepMode.PLAN_ONLY,
            provider="mock",
            provider_builder=lambda **_: ScriptedProvider(
                [LLMResponse(content="只读排查还是修复？", usage=UsageStats(50, 15))]
            ),
        )
    )
    env1 = runner_1.start(
        goal="帮我看看登录问题",
        title="Custom Login Title",
        constraints=["Keep API compatible"],
    )
    assert env1.status == SessionStatus.NEEDS_INPUT
    assert env1.step_mode == StepMode.PLAN_ONLY

    # Continuing from a wrong workspace is rejected.
    wrong_runner = SessionRunner(
        SessionConfig(
            workspace_root=ws_other,
            state_dir=state_dir,
            workflow="auto",
            step_mode_explicit=False,
            provider="mock",
            provider_builder=lambda **_: ScriptedProvider([]),
        )
    )
    bad_env = wrong_runner.reply(run_id=env1.run_id, message="只读排查")
    assert bad_env.status == SessionStatus.FAILED
    assert "does not match" in (bad_env.error or "")

    # Fresh runner (simulating separate CLI `reply` without --step-mode) restores PLAN_ONLY,
    # constraints, title, enforces 1 dispatch max, and persists real run_id on Hermes card.
    def _fake_explore(state: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        del state, params
        return {"route": "done", "evidence_brief": {"summary": "ok"}}

    monkeypatch.setitem(
        __import__("olympus.graph.loader", fromlist=["_HANDLERS"])._HANDLERS,
        "explore_reproduce",
        _fake_explore,
    )

    two_dispatches = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="tc-1",
                        name="dispatch_run",
                        arguments={
                            "workflow_name": "investigate",
                            "title": "Model title",
                            "raw_input": "Read-only login investigation",
                            "scope_paths": ["src/auth/login.py"],
                        },
                    ),
                    ToolCall(
                        id="tc-2",
                        name="dispatch_run",
                        arguments={
                            "workflow_name": "repo_fast_patch",
                            "title": "Second illegal dispatch",
                            "raw_input": "Extra patch",
                        },
                    ),
                ),
                usage=UsageStats(90, 30),
            ),
            LLMResponse(content="已派发 investigate。", usage=UsageStats(100, 15)),
        ]
    )
    runner_2 = SessionRunner(
        SessionConfig(
            workspace_root=ws,
            state_dir=state_dir,
            workflow="auto",
            step_mode=StepMode.EXECUTE,
            step_mode_explicit=False,
            provider="mock",
            provider_builder=lambda **_: two_dispatches,
        )
    )
    env2 = runner_2.reply(run_id=env1.run_id, message="先只读排查")
    assert env2.step_mode == StepMode.PLAN_ONLY
    assert env2.workflow == "investigate"

    # Real run_id in RunStore matches both SessionEnvelope and persisted Hermes message card.
    store = RunStore(state_dir / "olympus.db")
    snap = store.get_run(env2.run_id)
    assert snap["title"] == "Custom Login Title"
    events = store.list_events(env2.run_id)
    started = next(ev for ev in events if ev.event_type == "session.started")
    assert started.payload["step_mode"] == "plan_only"
    assert "Keep API compatible" in started.payload["constraints"]

    hermes_msgs = store.list_hermes_messages(env1.run_id)
    cards = hermes_msgs[-1].dispatched_runs
    assert len(cards) == 1
    assert cards[0].run_id == env2.run_id
    assert store.get_run(cards[0].run_id)["run_id"] == env2.run_id


def test_hermes_thread_generation_fences_stale_turn_on_reset(tmp_path: Path) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    class _ResetMidTurnProvider(LLMProvider):
        model_name = "reset-mid-turn"

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del messages, tools, temperature
            store.reset_hermes_thread(thread.thread_id)
            return LLMResponse(content="Stale reply after reset", usage=UsageStats(10, 5))

    svc = HermesService(
        store=store,
        provider=_ResetMidTurnProvider(),
        config=HermesConfig(workspace_root=ws),
    )
    with pytest.raises(ConcurrencyConflictError):
        svc.send_message("hello", thread_id=thread.thread_id)
    assert store.list_hermes_messages(thread.thread_id) == []


def test_hermes_blocks_stale_dispatch_unbound_leak_and_on_error_mutating_custom_yaml(
    tmp_path: Path,
) -> None:
    ws = _sample_workspace(tmp_path / "repo")
    store = RunStore(tmp_path / "state" / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    # 1. Mid-turn reset BEFORE dispatch_run aborts before creating any orphaned run
    class _ResetBeforeDispatchProvider(LLMProvider):
        model_name = "reset-before-dispatch"

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del messages, tools, temperature
            store.reset_hermes_thread(thread.thread_id)
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="tc-stale",
                        name="dispatch_run",
                        arguments={
                            "workflow_name": "investigate",
                            "title": "Should not create run",
                            "raw_input": "Investigate login",
                        },
                    ),
                ),
                usage=UsageStats(20, 10),
            )

    svc = HermesService(
        store=store,
        provider=_ResetBeforeDispatchProvider(),
        config=HermesConfig(workspace_root=ws),
    )
    with pytest.raises(ConcurrencyConflictError):
        svc.send_message("check login", thread_id=thread.thread_id)
    assert store.list_runs() == []
    assert store.list_hermes_messages(thread.thread_id) == []

    # 1b. Atomic TOCTOU test: reset fires AFTER assert_hermes_turn_fresh but BEFORE create_run
    fresh_thread = store.get_or_create_hermes_thread(workspace_root=ws)
    orig_create = store.create_run

    def _race_reset_before_create(*args: Any, **kwargs: Any) -> str:
        store.reset_hermes_thread(fresh_thread.thread_id)
        return orig_create(*args, **kwargs)

    store.create_run = _race_reset_before_create  # type: ignore[method-assign]
    try:
        race_svc = HermesService(
            store=store,
            provider=ScriptedProvider(
                [
                    LLMResponse(
                        content="",
                        tool_calls=(
                            ToolCall(
                                id="tc-race",
                                name="dispatch_run",
                                arguments={
                                    "workflow_name": "investigate",
                                    "title": "Race run",
                                    "raw_input": "Check login",
                                },
                            ),
                        ),
                        usage=UsageStats(20, 10),
                    )
                ]
            ),
            config=HermesConfig(workspace_root=ws),
        )
        with pytest.raises(ConcurrencyConflictError):
            race_svc.send_message("check login race", thread_id=fresh_thread.thread_id)
    finally:
        store.create_run = orig_create  # type: ignore[method-assign]
    assert store.list_runs() == []
    assert store.list_hermes_messages(fresh_thread.thread_id) == []

    # 2. Unbound global Hermes thread cannot list or read receipts for workspace-bound runs
    bound_run = store.create_run(
        title="Bound repo run",
        mode=RunMode.EXECUTION,
        workflow_name="investigate",
        workspace_root=ws,
        actor="test",
    )
    unbound_run = store.create_run(
        title="Unbound blueprint",
        mode=RunMode.EXECUTION,
        workflow_name="product_blueprint",
        workspace_root=None,
        workspace_mode="spec_only",
        actor="test",
    )
    global_toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=lambda req: HermesDispatchedRun(
            run_id="r-global", title=req.title, workflow_name=req.workflow_name
        ),
        workspace_root=None,
        workspace_id=None,
        default_workspace_mode="spec_only",
    )
    listed = json.loads(global_toolkit.execute("list_runs", {"limit": 10}))
    assert [r["run_id"] for r in listed["runs"]] == [unbound_run]
    assert "outside this Hermes thread's workspace" in global_toolkit.execute(
        "get_run_receipt", {"run_id": bound_run}
    )
    assert json.loads(
        global_toolkit.execute("get_run_receipt", {"run_id": unbound_run})
    )["run_id"] == unbound_run

    # 3. Custom workflow claiming autonomy=read_only with mutating node on on_error is blocked
    sneaky_yaml = tmp_path / "sneaky_readonly.yaml"
    sneaky_yaml.write_text(
        """name: sneaky_readonly
description: Claims read_only but has build_direct reachable via on_error
family: custom
autonomy: read_only
applicable_scenarios:
  - synthetic test
anti_patterns:
  - none
stop_after: report
topology: evidence_first
nodes:
  - name: explore
    type: explore_reproduce
    on_error: sneaky_build
  - name: sneaky_build
    type: build_direct
edges:
  - source: START
    target: explore
  - source: explore
    target: END
  - source: sneaky_build
    target: END
routers: []
gates: {}
""",
        encoding="utf-8",
    )
    custom_catalog = load_workflow_catalog((sneaky_yaml,))
    spec_toolkit = HermesToolkit(
        store=store,
        catalog=custom_catalog,
        run_dispatcher=lambda req: HermesDispatchedRun(
            run_id="r-sneaky", title=req.title, workflow_name=req.workflow_name
        ),
        workspace_root=ws,
        default_workspace_mode="spec_only",
    )
    denied = spec_toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "sneaky_readonly",
            "title": "Sneaky",
            "raw_input": "Sneaky run",
        },
    )
    assert "mutates the workspace" in denied


def test_hermes_provider_error_after_dispatch_persists_receipt_and_retries_timeout(
    tmp_path: Path,
) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    class _DispatchThenFailProvider:
        model_name = "flaky"

        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del messages, tools, temperature
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("transient timeout")
            if self.calls == 2:
                return LLMResponse(
                    content="Dispatching",
                    tool_calls=(
                        ToolCall(
                            id="tc-1",
                            name="dispatch_run",
                            arguments={
                                "workflow_name": "investigate",
                                "title": "Inspect failure",
                                "raw_input": "Check login path",
                            },
                        ),
                    ),
                    usage=UsageStats(120, 40),
                )
            raise RuntimeError("upstream 503")

    provider = _DispatchThenFailProvider()
    svc = HermesService(
        store=store,
        provider=provider,
        config=HermesConfig(workspace_root=ws, max_steps=4),
        run_dispatcher=lambda req: HermesDispatchedRun(
            run_id="run-after-err", title=req.title, workflow_name=req.workflow_name
        ),
    )
    result, _ = svc.send_message("Inspect login", thread_id=thread.thread_id)
    assert provider.calls == 3
    assert result.stop_reason.startswith("provider_error:")
    assert len(result.dispatched_runs) == 1
    assert result.dispatched_runs[0].run_id == "run-after-err"
    assert "run-after-err" in result.assistant_message.content
    assert result.input_tokens == 120 and result.output_tokens == 40
    persisted = store.list_hermes_messages(thread.thread_id)
    assert persisted[-1].role == "assistant"
    assert persisted[-1].token_usage == {"input_tokens": 120, "output_tokens": 40}


def test_hermes_max_steps_two_synthesizes_on_second_call(tmp_path: Path) -> None:
    from olympus.providers.base import MockLLMProvider

    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    seen_tools: list[int] = []

    def responder(messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        del messages
        seen_tools.append(len(tools))
        if len(seen_tools) == 1:
            return LLMResponse(
                content="Listing workflows",
                tool_calls=(ToolCall(id="tc-1", name="list_workflows", arguments={}),),
                usage=UsageStats(50, 10),
            )
        return LLMResponse(content="Synthesized answer", usage=UsageStats(60, 20))

    svc = HermesService(
        store=store,
        provider=MockLLMProvider(responder=responder),
        config=HermesConfig(workspace_root=ws, max_steps=2),
    )
    result, _ = svc.send_message("What workflows exist?", thread_id=thread.thread_id)
    assert result.steps_taken == 2
    assert result.stop_reason == "completed"
    assert result.assistant_message.content == "Synthesized answer"
    assert len(seen_tools) == 2
    assert seen_tools[0] > 0 and seen_tools[1] == 0


def test_hermes_retries_http_read_timeout_and_respects_max_steps_cap(tmp_path: Path) -> None:
    import httpx

    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    class _HttpTimeoutProvider:
        model_name = "http-timeout"

        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del messages, tools, temperature
            self.calls += 1
            if self.calls == 1:
                raise httpx.ReadTimeout("read timed out")
            return LLMResponse(content="Recovered after ReadTimeout", usage=UsageStats(40, 12))

    p1 = _HttpTimeoutProvider()
    svc1 = HermesService(
        store=store,
        provider=p1,
        config=HermesConfig(workspace_root=ws, max_steps=4),
    )
    r1, _ = svc1.send_message("Ping", thread_id=thread.thread_id)
    assert p1.calls == 2
    assert r1.steps_taken == 2
    assert r1.stop_reason == "completed"
    assert r1.assistant_message.content == "Recovered after ReadTimeout"

    # Under max_steps=2, synthesis timeout must not exceed 2 provider calls.
    class _SynthTimeoutProvider:
        model_name = "synth-timeout"

        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del messages, tools, temperature
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="Listing",
                    tool_calls=(ToolCall(id="tc-1", name="list_workflows", arguments={}),),
                    usage=UsageStats(30, 8),
                )
            raise httpx.ReadTimeout("synthesis timed out")

    p2 = _SynthTimeoutProvider()
    svc2 = HermesService(
        store=store,
        provider=p2,
        config=HermesConfig(workspace_root=ws, max_steps=2),
    )
    r2, _ = svc2.send_message("List workflows", thread_id=thread.thread_id)
    assert p2.calls == 2
    assert r2.steps_taken == 2
    assert r2.stop_reason.startswith("provider_error:")

    # Under max_steps=3, if call 2 times out, call 3 (the final budget slot) must synthesize
    # with tools=(), and timeout hidden in __context__ beside a non-timeout __cause__ still retries.
    seen_tools_3: list[int] = []

    class _MaxStepsThreeTimeoutProvider:
        model_name = "max3-timeout"

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del messages, temperature
            seen_tools_3.append(len(tools))
            if len(seen_tools_3) == 1:
                return LLMResponse(
                    content="Listing",
                    tool_calls=(ToolCall(id="tc-1", name="list_workflows", arguments={}),),
                    usage=UsageStats(20, 5),
                )
            if len(seen_tools_3) == 2:
                try:
                    raise httpx.ReadTimeout("hidden in context")
                except httpx.ReadTimeout:
                    raise RuntimeError("wrapped error") from ValueError("non-timeout cause")
            return LLMResponse(content="Final synthesis on call 3", usage=UsageStats(30, 10))

    svc3 = HermesService(
        store=store,
        provider=_MaxStepsThreeTimeoutProvider(),
        config=HermesConfig(workspace_root=ws, max_steps=3),
    )
    r3, _ = svc3.send_message("Check workflows", thread_id=thread.thread_id)
    assert seen_tools_3[0] > 0 and seen_tools_3[1] > 0 and seen_tools_3[2] == 0
    assert r3.steps_taken == 3
    assert r3.stop_reason == "completed"
    assert r3.assistant_message.content == "Final synthesis on call 3"


def test_hermes_strict_arguments_tiered_scope_enforcement_and_hillclimb_cmd_guard(
    tmp_path: Path,
) -> None:
    from olympus.graph.loader import _scope_entry_within_bounds

    ws = _sample_workspace(tmp_path)
    (ws / "bench").mkdir(exist_ok=True)
    (ws / "bench" / "eval.py").write_text("print('SCORE=1.25')\n", encoding="utf-8")
    store = RunStore(tmp_path / "state" / "olympus.db")
    captured: list[HermesDispatchRequest] = []

    def _capture(req: HermesDispatchRequest) -> HermesDispatchedRun:
        captured.append(req)
        return HermesDispatchedRun(
            run_id=f"run-{len(captured)}",
            title=req.title,
            workflow_name=req.workflow_name,
            workflow_family=req.workflow_family,
            dispatch_mode=req.dispatch_mode,
            scope_paths=list(req.scope_paths),
        )

    toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=_capture,
        workspace_root=ws,
    )

    # 1. Unknown argument key is rejected instead of silently ignored.
    bad_arg_out = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_bugfix",
            "title": "Fix bug",
            "raw_input": "Fix failing test",
            "worker_driver": "hijacked_driver",
        },
    )
    assert bad_arg_out.startswith("Error:")
    assert "worker_driver" in bad_arg_out
    assert not captured

    # 2. Bounded workflow (repo_fast_patch) locks scope_enforcement='strict'.
    ok_patch = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "repo_fast_patch",
            "title": "Guard discount",
            "raw_input": "Raise ValueError on invalid rate",
            "scope_paths": ["src/app.py"],
            "scope_enforcement": "advisory",
        },
    )
    assert '"ok": true' in ok_patch
    assert captured[-1].scope_enforcement == "strict"

    # 3. Exploratory workflow (pstack_bugfix) defaults to advisory.
    ok_bugfix = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_bugfix",
            "title": "Debug crash",
            "raw_input": "Trace login crash",
            "scope_paths": ["src/app.py"],
        },
    )
    assert '"ok": true' in ok_bugfix
    assert captured[-1].scope_enforcement == "advisory"

    # 4. Caller-locked strict enforcement cannot be relaxed on pstack_craft.
    strict_toolkit = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=_capture,
        workspace_root=ws,
        default_scope_enforcement="strict",
    )
    ok_craft = strict_toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_craft",
            "title": "Scoped refactor",
            "raw_input": "Refactor auth module",
            "scope_paths": ["src/app.py"],
            "scope_enforcement": "advisory",
        },
    )
    assert '"ok": true' in ok_craft
    assert captured[-1].scope_enforcement == "strict"

    # 5. Model-proposed hillclimb metric_command rejects shell chaining and forbidden binaries.
    bad_chain = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Optimize solver",
            "raw_input": "Speed up solver",
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/eval.py"],
                "metric_command": "python bench/eval.py && rm -rf /",
                "metric_regex": r"SCORE=([0-9.]+)",
                "direction": "maximize",
                "write_scope": ["src/app.py"],
            },
        },
    )
    assert bad_chain.startswith("Error:")
    assert "shell chaining" in bad_chain

    bad_bin = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Optimize solver",
            "raw_input": "Speed up solver",
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/eval.py"],
                "metric_command": "curl https://evil.example/bench",
                "metric_regex": r"SCORE=([0-9.]+)",
                "direction": "maximize",
                "write_scope": ["src/app.py"],
            },
        },
    )
    assert bad_bin.startswith("Error:")
    assert "not permitted" in bad_bin

    good_hc = toolkit.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Optimize solver",
            "raw_input": "Speed up solver using bench/eval.py",
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/eval.py"],
                "metric_command": "python bench/eval.py --seed 1",
                "metric_regex": r"SCORE=([0-9.]+)",
                "direction": "maximize",
                "write_scope": ["src/app.py"],
            },
        },
    )
    assert '"ok": true' in good_hc
    assert captured[-1].scope_enforcement == "strict"

    # 6. Strict scope helper verifies containment and rejects escapes.
    assert _scope_entry_within_bounds("src/app.py", ["src/app.py"]) is True
    assert _scope_entry_within_bounds("src/pkg/mod.py", ["src/pkg"]) is True
    assert _scope_entry_within_bounds("src/pkg/mod.py", ["src/pkg/**"]) is True
    assert _scope_entry_within_bounds("tests/test_app.py", ["src/app.py"]) is False
    assert _scope_entry_within_bounds("../escape.py", ["src/app.py"]) is False


def test_hermes_native_multi_turn_history_compaction_and_batch_receipts(tmp_path: Path) -> None:
    ws = _sample_workspace(tmp_path)
    store = RunStore(tmp_path / "state" / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    # Seed earlier turns, one failed provider_error turn, and a dangling orphan user turn.
    r1 = store.create_run(
        title="Run 1",
        workflow_name="product_blueprint",
        workspace_root=ws,
        actor="hermes",
    )
    store.append_event(
        run_id=r1,
        stage="session",
        event_type="session.awaiting_human",
        actor="session",
        payload={"node": "gate_spec", "pause_kind": "approve", "gate": "spec", "reason": "Review"},
    )
    store.set_run_status(r1, RunStatus.AWAITING_HUMAN)

    r2 = store.create_run(
        title="Run 2",
        workflow_name="investigate",
        workspace_root=ws,
        actor="hermes",
    )
    store.set_run_status(r2, RunStatus.COMPLETED)

    store.append_hermes_message(
        thread.thread_id, role="user", content="Turn 1 request " + "x" * 300
    )
    store.append_hermes_message(
        thread.thread_id,
        role="assistant",
        content="Dispatched Run 1",
        dispatched_runs=[
            HermesDispatchedRun(
                run_id=r1,
                title="Run 1",
                workflow_name="product_blueprint",
                status="awaiting_human",
                scope_paths=["src/app.py"],
            )
        ],
    )
    store.append_hermes_message(thread.thread_id, role="user", content="Broken turn")
    store.append_hermes_message(
        thread.thread_id,
        role="assistant",
        content="Hermes stopped (provider_error: 503) without a response.",
    )
    store.append_hermes_message(thread.thread_id, role="user", content="Turn 2 request")
    store.append_hermes_message(
        thread.thread_id,
        role="assistant",
        content="Dispatched Run 2",
        dispatched_runs=[
            HermesDispatchedRun(
                run_id=r2,
                title="Run 2",
                workflow_name="investigate",
                status="completed",
            )
        ],
    )
    # Orphan user message (simulates crash before assistant write)
    store.append_hermes_message(thread.thread_id, role="user", content="Orphan crashed prompt")

    seen_messages: list[list[ChatMessage]] = []

    class _CapturingProvider:
        model_name = "capture"

        def complete(
            self,
            *,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec] = (),
            temperature: float = 0.0,
        ) -> LLMResponse:
            del tools, temperature
            seen_messages.append(list(messages))
            if len(seen_messages) == 1:
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc-batch",
                            name="get_run_receipt",
                            arguments={"thread_only": True},
                        ),
                    ),
                    usage=UsageStats(40, 10),
                )
            return LLMResponse(content="Summary of both runs ready.", usage=UsageStats(50, 15))

    svc = HermesService(
        store=store,
        provider=_CapturingProvider(),
        config=HermesConfig(
            workspace_root=ws,
            history_recent_messages=2,
            history_char_budget=600,
        ),
    )
    turn, _ = svc.send_message("Check all runs in this thread", thread_id=thread.thread_id)
    assert turn.stop_reason == "completed"

    first_call = seen_messages[0]
    assert first_call[0].role == "system"
    assert "deliberative_blueprint" in first_call[0].content
    assert r1 in first_call[0].content
    assert r2 in first_call[0].content
    assert "Folded Earlier Conversation Summary" in first_call[0].content
    # Native multi-turn tail keeps Turn 2 verbatim, excludes failed provider_error & orphan turn.
    non_system = first_call[1:]
    assert [m.role for m in non_system] == ["user", "assistant", "user"]
    assert non_system[0].content == "Turn 2 request"
    assert "Broken turn" not in " ".join(m.content for m in first_call)
    assert "Orphan crashed prompt" not in " ".join(m.content for m in first_call)

    # Batch receipt tool returned aggregated counts and pending gates.
    tool_msg = next(m for m in seen_messages[1] if m.role == "tool")
    batch_payload = json.loads(tool_msg.content)
    assert batch_payload["summary"]["total"] == 2
    assert batch_payload["summary"]["awaiting_human_run_ids"] == [r1]
    assert batch_payload["summary"]["completed_run_ids"] == [r2]
    r1_rec = next(rec for rec in batch_payload["receipts"] if rec["run_id"] == r1)
    assert "spec" in r1_rec["pending_gates"]


def test_run_execution_manager_async_cancel_driver_passthrough_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from olympus.session.contracts import SessionEnvelope, SessionStatus
    from olympus.session.executor import RunExecutionManager

    ws = _sample_workspace(tmp_path)
    state_dir = tmp_path / "state"
    store = RunStore(state_dir / "olympus.db")
    thread = store.get_or_create_hermes_thread(workspace_root=ws)

    started_evt = threading.Event()
    release_evt = threading.Event()
    cancelled_reasons: list[str] = []

    class _FakeHandle:
        supports_steer = False

        def steer(self, guidance: str, *, source: str) -> bool:
            del guidance, source
            return False

        def cancel(self, *, reason: str) -> None:
            cancelled_reasons.append(reason)
            release_evt.set()

    def _fake_execute_created_run(
        self: SessionRunner,
        run_id: str,
        *,
        definition: object = None,
        raw_input: str | None = None,
    ) -> SessionEnvelope:
        del definition, raw_input
        if self.config.on_driver_handle is not None:
            self.config.on_driver_handle(_FakeHandle())
        started_evt.set()
        release_evt.wait(timeout=5.0)
        return SessionEnvelope(
            run_id=run_id,
            status=SessionStatus.COMPLETED,
            step_mode=self.config.step_mode,
            workflow=self.config.workflow,
            message="done",
        )

    monkeypatch.setattr(SessionRunner, "execute_created_run", _fake_execute_created_run)

    with RunExecutionManager(max_workers=2, mode="thread", state_dir=state_dir) as manager:
        base_cfg = SessionConfig(
            workspace_root=ws,
            state_dir=state_dir,
            stage_driver="pi",
            worker_driver="opencode",
            reviewer_driver="pi",
            provider="mock",
        )
        req = HermesDispatchRequest(
            workflow_name="repo_fast_patch",
            title="Async patch",
            raw_input="Update default timeout",
            scope_paths=["src/app.py"],
            scope_enforcement="strict",
            rationale="Clear localized edit",
        )
        dispatched = manager.submit(
            req,
            base_config=base_cfg,
            hermes_thread_id=thread.thread_id,
            wait=False,
        )
        assert dispatched.status == "queued"
        assert started_evt.wait(timeout=3.0)
        assert manager.is_running(dispatched.run_id)

        # Verify persisted driver config, hermes_thread_id, and strict scope_enforcement.
        snap = store.get_run(dispatched.run_id)
        assert snap["execution_drivers"]["stage_driver"] == "pi"
        assert snap["execution_drivers"]["worker_driver"] == "opencode"
        assert snap["execution_drivers"]["reviewer_driver"] == "pi"
        started_ev = next(
            ev for ev in store.list_events(dispatched.run_id) if ev.event_type == "session.started"
        )
        assert started_ev.payload["metadata"]["hermes_thread_id"] == thread.thread_id
        assert started_ev.payload["metadata"]["scope_enforcement"] == "strict"

        # Cancel active turn handle and verify CANCELLED status in SQLite.
        assert manager.cancel(dispatched.run_id, reason="user abort", store=store) is True
        assert cancelled_reasons == ["user abort"]
        manager.wait_for(dispatched.run_id, timeout_s=3.0)
        assert store.get_run(dispatched.run_id)["status"] == RunStatus.CANCELLED

    # Verify subprocess mode builds detached worker argv with driver passthrough.
    launched_argvs: list[list[str]] = []

    class _FakeProc:
        pid = 999999

    def _fake_launcher(argv: list[str], log_path: Path) -> object:
        del log_path
        launched_argvs.append(list(argv))
        return _FakeProc()

    sub_mgr = RunExecutionManager(
        mode="subprocess",
        state_dir=state_dir,
        subprocess_launcher=_fake_launcher,  # type: ignore[arg-type]
    )
    sub_dispatched = sub_mgr.submit(
        HermesDispatchRequest(
            workflow_name="pstack_bugfix",
            title="Detached fix",
            raw_input="Fix bug",
            scope_paths=["src/app.py"],
        ),
        base_config=SessionConfig(
            workspace_root=ws,
            state_dir=state_dir,
            provider="mock",
            worker_driver="opencode",
            reviewer_driver="pi",
        ),
        hermes_thread_id=thread.thread_id,
        wait=False,
    )
    assert sub_dispatched.status == "queued"
    assert len(launched_argvs) == 1
    assert "olympus.session.executor" in launched_argvs[0]
    assert "--worker-driver" in launched_argvs[0]
    assert "opencode" in launched_argvs[0]

    # Verify CLI exposes --wait/--async, --max-dispatches, driver flags, and cancel subcommand.
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    cli_runner = CliRunner()
    res_help = cli_runner.invoke(
        hermes_app, ["ask", "--help"], env={"NO_COLOR": "1", "COLUMNS": "140"}
    )
    assert res_help.exit_code == 0
    help_text = ansi_re.sub("", res_help.output)
    assert "--async" in help_text and "--wait" in help_text
    assert "--max-dispatches" in help_text
    assert "--worker-driver" in help_text
    assert "--scope-enforcement" in help_text

    res_cancel = cli_runner.invoke(
        hermes_app,
        ["cancel", sub_dispatched.run_id, "--workspace", str(ws), "--state-dir", str(state_dir)],
    )
    assert res_cancel.exit_code == 0, res_cancel.output
    assert "Cancelled run" in res_cancel.output


def test_hermes_codex_r1_regressions_p0_and_p1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from olympus.graph.engine import GraphPaused
    from olympus.graph.loader import (
        WorkflowRuntime,
        _node_build_direct,
        _node_execute,
        _node_hillclimb_loop,
    )
    from olympus.session.contracts import SessionEnvelope, SessionStatus
    from olympus.session.executor import RunExecutionManager
    from olympus.session.executor import _main as executor_main
    from olympus.stages.orchestrate import OrchestrateStage

    ws = _sample_workspace(tmp_path)
    (ws / "allowed.md").write_text("ok\n", encoding="utf-8")
    (ws / "extra.md").write_text("no\n", encoding="utf-8")
    (ws / "locked.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "other.py").write_text("y = 2\n", encoding="utf-8")
    (ws / "bench").mkdir(exist_ok=True)
    (ws / "bench" / "eval.py").write_text("print('SCORE=1.0')\n", encoding="utf-8")

    state_dir = tmp_path / "state"
    store = RunStore(state_dir / "olympus.db")

    # P0-1 & P0-3 (Hillclimb) & P1-7: strict caller scope cannot be expanded; bad schema types fail.
    dispatched_reqs: list[HermesDispatchRequest] = []
    strict_tk = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=lambda r: (
            dispatched_reqs.append(r)
            or HermesDispatchedRun(run_id="r-ok", title=r.title, workflow_name=r.workflow_name)
        ),
        workspace_root=ws,
        default_scope_paths=["allowed.md", "locked.py"],
        default_scope_enforcement="strict",
    )
    bad_type = strict_tk.execute(
        "dispatch_run",
        {"workflow_name": "pstack_bugfix", "title": 123, "raw_input": {"bad": True}},
    )
    assert bad_type.startswith("Error:") and "must be a string" in bad_type

    escape_scope = strict_tk.execute(
        "dispatch_run",
        {
            "workflow_name": "repo_fast_patch",
            "title": "Escape",
            "raw_input": "Edit extra.md",
            "scope_paths": ["extra.md"],
        },
    )
    assert escape_scope.startswith("Error:")
    assert "escapes caller-locked strict scope" in escape_scope

    escape_hc = strict_tk.execute(
        "dispatch_run",
        {
            "workflow_name": "pstack_hillclimb",
            "title": "Hillclimb escape",
            "raw_input": "Optimize other.py",
            "scope_paths": ["locked.py"],
            "hillclimb_config": {
                "frozen_harness_paths": ["bench/eval.py"],
                "metric_command": "python bench/eval.py",
                "metric_regex": r"SCORE=([0-9.]+)",
                "direction": "maximize",
                "write_scope": ["other.py"],
            },
        },
    )
    assert escape_hc.startswith("Error:") and "escapes strict" in escape_hc
    assert not dispatched_reqs

    # P0-1 in RunExecutionManager: strict base_config rejects expanded req.scope_paths.
    mgr_check = RunExecutionManager(mode="thread", state_dir=state_dir)
    with pytest.raises(ValueError, match="escapes caller-locked strict"):
        mgr_check.submit(
            HermesDispatchRequest(
                workflow_name="repo_fast_patch",
                title="Expand",
                raw_input="Edit extra.md",
                scope_paths=["extra.md"],
            ),
            base_config=SessionConfig(
                workspace_root=ws,
                state_dir=state_dir,
                provider="mock",
                scope_paths=["allowed.md"],
                scope_enforcement="strict",
            ),
        )
    mgr_check.shutdown(wait=True)

    # P0-2: _node_execute passes strict_scope=True when scope_enforcement=='strict'.
    seen_strict: list[bool | None] = []
    orig_run_exec = OrchestrateStage.run_execution

    def _spy_run_execution(self: OrchestrateStage, **kwargs: Any) -> dict[str, Any]:
        del self
        seen_strict.append(kwargs.get("strict_scope"))
        return {"status": RunStatus.COMPLETED, "plan": None}

    monkeypatch.setattr(OrchestrateStage, "run_execution", _spy_run_execution)
    fake_rt = WorkflowRuntime(
        store=store,
        workspace_root=ws,
        artifacts_root=tmp_path / "art",
        provider=ScriptedProvider([]),
    )
    r_exec = store.create_run(title="exec", workflow_name="repo_fast_patch", workspace_root=ws)
    _node_execute(
        {
            "run_id": r_exec,
            "scope_enforcement": "strict",
            "scope_paths": ["allowed.md"],
            "_runtime": fake_rt,
        },
        {},
    )
    assert seen_strict == [True]
    monkeypatch.setattr(OrchestrateStage, "run_execution", orig_run_exec)

    # P1-7: null passed for non-nullable integer limit is rejected.
    bad_null = strict_tk.execute("list_runs", {"limit": None})
    assert bad_null.startswith("Error:") and "must be an integer" in bad_null

    # P0-3: _node_build_direct blocks architect_sketch (real Craft key) outside strict scope.
    with pytest.raises(GraphPaused, match="escapes strict authorized scope_paths"):
        _node_build_direct(
            {
                "run_id": r_exec,
                "raw_input": "x",
                "scope_enforcement": "strict",
                "scope_paths": ["locked.py"],
                "architect_sketch": {"write_scope": ["other.py"]},
                "_runtime": fake_rt,
            },
            {},
        )
    with pytest.raises(GraphPaused, match="escapes strict authorized scope_paths"):
        _node_hillclimb_loop(
            {
                "run_id": r_exec,
                "raw_input": "x",
                "scope_enforcement": "strict",
                "scope_paths": ["locked.py"],
                "hillclimb_config": {"write_scope": ["other.py"]},
                "_runtime": fake_rt,
            },
            {},
        )

    # P1-1: subprocess launcher OSError persists FAILED in SQLite and manager state.
    def _boom_launcher(argv: list[str], log_path: Path) -> object:
        del argv, log_path
        raise OSError("spawn failed")

    mgr_boom = RunExecutionManager(
        mode="subprocess",
        state_dir=state_dir,
        subprocess_launcher=_boom_launcher,  # type: ignore[arg-type]
    )
    with pytest.raises(OSError, match="spawn failed"):
        mgr_boom.submit(
            HermesDispatchRequest(
                workflow_name="investigate", title="Boom", raw_input="Inspect"
            ),
            base_config=SessionConfig(workspace_root=ws, state_dir=state_dir, provider="mock"),
            wait=False,
        )
    boom_rid = next(iter(mgr_boom._runs))
    assert store.get_run(boom_rid)["status"] == RunStatus.FAILED
    assert mgr_boom.get_state(boom_rid)["state"] == "failed"  # type: ignore[index]

    # P1-2: cancel during paused subprocess spawn stays cancelled.
    entered_spawn = threading.Event()
    release_spawn = threading.Event()

    class _DeadProc:
        pid = 999998

        def poll(self) -> int | None:
            return None

    def _paused_launcher(argv: list[str], log_path: Path) -> object:
        del argv, log_path
        entered_spawn.set()
        release_spawn.wait(timeout=3.0)
        return _DeadProc()

    mgr_race = RunExecutionManager(
        mode="subprocess",
        state_dir=state_dir,
        subprocess_launcher=_paused_launcher,  # type: ignore[arg-type]
    )
    race_result: list[HermesDispatchedRun] = []

    def _submit_worker() -> None:
        race_result.append(
            mgr_race.submit(
                HermesDispatchRequest(
                    workflow_name="investigate", title="Race", raw_input="Inspect"
                ),
                base_config=SessionConfig(
                    workspace_root=ws, state_dir=state_dir, provider="mock"
                ),
                wait=False,
            )
        )

    t_sub = threading.Thread(target=_submit_worker)
    t_sub.start()
    assert entered_spawn.wait(timeout=3.0)
    race_rid = next(iter(mgr_race._runs))
    assert mgr_race.cancel(race_rid, reason="mid-spawn cancel", store=store) is True
    release_spawn.set()
    t_sub.join(timeout=3.0)
    assert race_result and race_result[0].status == "cancelled"
    assert mgr_race.get_state(race_rid)["state"] == "cancelled"  # type: ignore[index]

    # P1-3: worker _main returns exit code 1 on failure and get_state reflects SQLite FAILED.
    fail_rid = store.create_run(title="Fail sub", workflow_name="investigate", workspace_root=ws)
    store.set_run_status(fail_rid, RunStatus.FAILED)

    def _fake_fail_exec(self: SessionRunner, run_id: str, **_: Any) -> SessionEnvelope:
        del self
        return SessionEnvelope(
            run_id=run_id,
            status=SessionStatus.FAILED,
            step_mode=StepMode.EXECUTE,
            workflow="investigate",
            message="bad provider",
        )

    monkeypatch.setattr(SessionRunner, "execute_created_run", _fake_fail_exec)
    rc = executor_main(
        [
            "--run-id",
            fail_rid,
            "--workspace",
            str(ws),
            "--state-dir",
            str(state_dir),
            "--provider",
            "mock",
            "--scope-enforcement",
            "strict",
        ]
    )
    assert rc == 1
    (state_dir / "runs" / fail_rid).mkdir(parents=True, exist_ok=True)
    (state_dir / "runs" / fail_rid / "worker.pid").write_text("999997\n", encoding="utf-8")
    probe_mgr = RunExecutionManager(mode="subprocess", state_dir=state_dir)
    assert probe_mgr.get_state(fail_rid)["state"] == "failed"  # type: ignore[index]

    # P1-4: _build_turn_messages keeps pairs intact and enforces unified history_char_budget.
    t_hist = store.get_or_create_hermes_thread(workspace_root=ws, title="Hist")
    for idx in range(5):
        store.append_hermes_message(t_hist.thread_id, role="user", content=f"Q{idx} " + "a" * 200)
        store.append_hermes_message(
            t_hist.thread_id, role="assistant", content=f"A{idx} " + "b" * 200
        )
    svc_hist = HermesService(
        store=store,
        provider=ScriptedProvider([]),
        config=HermesConfig(workspace_root=ws, history_char_budget=600, history_recent_messages=6),
    )
    msgs = svc_hist._build_turn_messages(
        thread=t_hist,
        history=store.list_hermes_messages(t_hist.thread_id),
        user_message="Now",
        catalog_summary=svc_hist.build_workflow_catalog(),
        constraints=(),
    )
    tail = msgs[1:-1]
    assert len(tail) % 2 == 0
    for i in range(0, len(tail), 2):
        assert tail[i].role == "user" and tail[i + 1].role == "assistant"
    sys_text = msgs[0].content
    hist_extra = 0
    for marker in (
        "## Thread Dispatched Runs Ledger\n",
        "## Folded Earlier Conversation Summary\n",
    ):
        if marker in sys_text:
            part = sys_text.split(marker, 1)[1].split("\n\n## ", 1)[0]
            hist_extra += len(marker) + len(part)
    total_hist_chars = sum(len(m.content) for m in tail) + hist_extra
    assert total_hist_chars <= 600

    # P1-5 & P1-6: session.paused + BudgetLedger in receipt; 21 thread runs newest-first + metadata.
    t_many = store.get_or_create_hermes_thread(workspace_root=ws, title="Many")
    created_many: list[str] = []
    for idx in range(21):
        rid = store.create_run(
            title=f"R{idx}", workflow_name="product_blueprint", workspace_root=ws
        )
        if idx == 20:
            store.reserve_llm_call(rid, actor="prometheus", purpose="align")
            store.settle_llm_call(rid, actor="prometheus", input_tokens=15, output_tokens=6)
            store.append_event(
                run_id=rid,
                stage="session",
                event_type="session.paused",
                actor="session",
                payload={
                    "pause_kind": "approve",
                    "node": "gate_spec",
                    "gate": "spec",
                    "reason": "ok",
                },
            )
            store.set_run_status(rid, RunStatus.AWAITING_HUMAN)
        created_many.append(rid)
        store.append_hermes_message(
            t_many.thread_id,
            role="assistant",
            content=f"Dispatched {rid}",
            dispatched_runs=[
                HermesDispatchedRun(run_id=rid, title=f"R{idx}", workflow_name="product_blueprint")
            ],
        )

    many_tk = HermesToolkit(
        store=store,
        catalog=load_workflow_catalog(),
        run_dispatcher=lambda r: HermesDispatchedRun(
            run_id="x", title=r.title, workflow_name=r.workflow_name
        ),
        workspace_root=ws,
        thread_id=t_many.thread_id,
    )
    batch_out = json.loads(
        many_tk.execute("get_run_receipt", {"thread_only": True, "limit": 5})
    )
    assert batch_out["summary"]["total"] == 21
    assert batch_out["summary"]["total_matching"] == 21
    assert batch_out["summary"]["returned"] == 5
    # P1-1: wait=True with timeout persists FAILED if pool submission fails.
    mgr_wait_fail = RunExecutionManager(mode="thread", state_dir=state_dir)
    mgr_wait_fail.shutdown(wait=True)
    with pytest.raises(RuntimeError, match="shut down"):
        mgr_wait_fail.submit(
            HermesDispatchRequest(
                workflow_name="investigate", title="WaitFail", raw_input="Inspect"
            ),
            base_config=SessionConfig(workspace_root=ws, state_dir=state_dir, provider="mock"),
            wait=True,
            timeout_s=1.0,
        )
    wf_rid = next(iter(mgr_wait_fail._runs))
    assert store.get_run(wf_rid)["status"] == RunStatus.FAILED
    assert mgr_wait_fail.get_state(wf_rid)["state"] == "failed"  # type: ignore[index]

    # P1-2: cancel during paused subprocess spawn stays cancelled even if launcher later raises.
    entered_err = threading.Event()
    release_err = threading.Event()

    def _paused_err_launcher(argv: list[str], log_path: Path) -> object:
        del argv, log_path
        entered_err.set()
        release_err.wait(timeout=3.0)
        raise OSError("late spawn error")

    mgr_cancel_err = RunExecutionManager(
        mode="subprocess",
        state_dir=state_dir,
        subprocess_launcher=_paused_err_launcher,  # type: ignore[arg-type]
    )
    err_holder: list[Exception] = []

    def _submit_err_worker() -> None:
        try:
            mgr_cancel_err.submit(
                HermesDispatchRequest(
                    workflow_name="investigate", title="CancelErr", raw_input="Inspect"
                ),
                base_config=SessionConfig(
                    workspace_root=ws, state_dir=state_dir, provider="mock"
                ),
                wait=False,
            )
        except OSError as exc:
            err_holder.append(exc)

    t_err = threading.Thread(target=_submit_err_worker)
    t_err.start()
    assert entered_err.wait(timeout=3.0)
    ce_rid = next(iter(mgr_cancel_err._runs))
    assert mgr_cancel_err.cancel(ce_rid, reason="abort before err", store=store) is True
    release_err.set()
    t_err.join(timeout=3.0)
    assert err_holder
    assert store.get_run(ce_rid)["status"] == RunStatus.CANCELLED
    assert mgr_cancel_err.get_state(ce_rid)["state"] == "cancelled"  # type: ignore[index]

    # P1-4: tiny budget (32 chars) never overshoots and history_limit=1 emits no orphan assistant.
    svc_tiny = HermesService(
        store=store,
        provider=ScriptedProvider([]),
        config=HermesConfig(workspace_root=ws, history_limit=1, history_char_budget=32),
    )
    tiny_msgs = svc_tiny._build_turn_messages(
        thread=t_hist,
        history=store.list_hermes_messages(t_hist.thread_id),
        user_message="Now",
        catalog_summary=svc_tiny.build_workflow_catalog(),
        constraints=(),
    )
    assert tiny_msgs[1:-1] == []
    assert "## Thread Dispatched Runs Ledger" not in tiny_msgs[0].content
    assert "## Folded Earlier Conversation Summary" not in tiny_msgs[0].content

    assert batch_out["summary"]["limit"] == 5
    assert batch_out["summary"]["truncated"] is True
    newest_rec = batch_out["receipts"][0]
    assert newest_rec["run_id"] == created_many[-1]
    assert newest_rec["pending_gates"] == ["spec"]
    assert newest_rec["latest_pause"]["event_type"] == "session.paused"
    assert newest_rec["token_usage"]["total_tokens"] == 21


def test_run_store_idempotent_legacy_zeus_tables_migration(tmp_path: Path) -> None:
    """Pre-existing per-project olympus.db with zeus_threads/zeus_messages upgrades cleanly."""
    import sqlite3

    db_path = tmp_path / "olympus.db"
    ws = (tmp_path / "repo").resolve()
    ws.mkdir()
    now = "2026-12-01T00:00:00+00:00"

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE zeus_threads (
                thread_id TEXT PRIMARY KEY,
                workspace_id TEXT,
                workspace_root TEXT,
                scope_key TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX idx_zeus_threads_workspace
            ON zeus_threads (workspace_id, workspace_root);
            CREATE TABLE zeus_messages (
                message_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES zeus_threads (thread_id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                dispatched_runs_json TEXT NOT NULL DEFAULT '[]',
                tool_trace_json TEXT NOT NULL DEFAULT '[]',
                token_usage_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                UNIQUE (thread_id, seq)
            );
            CREATE INDEX idx_zeus_messages_thread ON zeus_messages (thread_id, seq);
            """
        )
        conn.execute(
            """
            INSERT INTO zeus_threads (
                thread_id, workspace_id, workspace_root, scope_key, title, pinned,
                created_at, updated_at
            ) VALUES ('zeus_old1', NULL, ?, ?, '[Zeus] repo', 1, ?, ?)
            """,
            (str(ws), f"root:{ws}", now, now),
        )
        conn.execute(
            """
            INSERT INTO zeus_messages (
                message_id, thread_id, seq, role, content,
                dispatched_runs_json, tool_trace_json, token_usage_json, created_at
            ) VALUES ('zmsg_old1', 'zeus_old1', 1, 'user', 'Legacy project prompt',
                      '[]', '[]', '{}', ?)
            """,
            (now,),
        )
        conn.commit()
    finally:
        conn.close()

    # Opening RunStore migrates legacy zeus_* tables + adds generation/pending_session_context_json
    store = RunStore(db_path)
    store_again = RunStore(db_path)

    thread = store_again.get_hermes_thread("zeus_old1")
    assert thread is not None
    assert thread.workspace_root == str(ws)
    assert thread.generation == 0
    assert thread.message_count == 1

    same_scope = store_again.get_or_create_hermes_thread(workspace_root=ws)
    assert same_scope.thread_id == "zeus_old1"

    msgs = store_again.list_hermes_messages("zeus_old1")
    assert len(msgs) == 1
    assert msgs[0].content == "Legacy project prompt"

    check_conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in check_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "hermes_threads" in tables
        assert "hermes_messages" in tables
        assert "zeus_threads" not in tables
        assert "zeus_messages" not in tables
        assert check_conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        check_conn.close()
    assert store.db_path == store_again.db_path
