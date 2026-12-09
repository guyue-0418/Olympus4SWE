"""Offline ClaudeCodeDriver protocol tests and contract verification.

Every test drives a deterministic local fake ``claude`` Python script:
zero network and zero real LLM calls.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest

from olympus.core.contracts import BudgetPolicy, RunMode
from olympus.core.store import RunStore
from olympus.harness.claude_code import (
    ClaudeCodeDriver,
    ClaudeCodeNotAvailableError,
    _build_permission_settings,
    _is_safe_session_id,
    _reset_claude_code_availability_cache,
    _safe_argv,
    claude_code_available,
)
from olympus.harness.driver import (
    ActiveTurnHandle,
    DriverRegistry,
    DriverTurnRequest,
    ExecutionDriversConfig,
    default_driver_factories,
)
from olympus.providers.base import MockLLMProvider

_FAKE_CLAUDE_SOURCE = '''
"""Deterministic fake Claude Code CLI for offline Olympus unit tests."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time


def _emit(record: dict) -> None:
    sys.stdout.write(json.dumps(record, ensure_ascii=False) + "\\n")
    sys.stdout.flush()


def main() -> int:
    argv = sys.argv[1:]
    if "--help" in argv:
        if os.environ.get("FAKE_CC_NO_STREAM_JSON_HELP") == "1":
            sys.stdout.write("Usage: claude [options]\\n  --output-format <format>  text|json\\n")
        else:
            sys.stdout.write(
                "Usage: claude [options]\\n"
                "  --output-format <format>  text|json|stream-json\\n"
                "  --resume <id>             resume session\\n"
            )
        return 0

    capture_path = os.environ.get("FAKE_CC_CAPTURE_PATH")
    if capture_path:
        with open(capture_path, "w", encoding="utf-8") as handle:
            json.dump({"argv": argv, "cwd": os.getcwd(), "env": dict(os.environ)}, handle)

    scenario = os.environ.get("FAKE_CC_SCENARIO", "happy")

    if scenario == "happy":
        _emit({
            "type": "system", "subtype": "init",
            "session_id": "550e8400-e29b-41d4-a716-446655440000",
            "model": "fake-model", "tools": ["Bash", "Read", "Edit"],
        })
        _emit({
            "type": "assistant", "session_id": "550e8400-e29b-41d4-a716-446655440000",
            "message": {"role": "assistant", "content": [
                {"type": "text", "text": "Checking file..."},
                {"type": "tool_use", "id": "tu_1", "name": "Read",
                 "input": {"file_path": "README.md"}},
            ]},
        })
        _emit({
            "type": "user", "session_id": "550e8400-e29b-41d4-a716-446655440000",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1",
                 "content": [{"type": "text", "text": "hello world"}]},
            ]},
        })
        _emit({
            "type": "assistant", "session_id": "550e8400-e29b-41d4-a716-446655440000",
            "message": {"role": "assistant", "content": [
                {"type": "text", "text": "Final answer OK"},
            ]},
        })
        _emit({
            "type": "result", "subtype": "success", "is_error": False,
            "session_id": "550e8400-e29b-41d4-a716-446655440000",
            "num_turns": 2, "result": "Final answer OK",
            "usage": {"input_tokens": 120, "output_tokens": 34,
                      "cache_read_input_tokens": 40,
                      "cache_creation": {"cache_creation_input_tokens": 7}},
        })
        return 0

    if scenario == "out_of_scope_write":
        sid = "550e8400-e29b-41d4-a716-446655440001"
        _emit({"type": "system", "subtype": "init", "session_id": sid})
        _emit({
            "type": "assistant", "session_id": sid,
            "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_bad", "name": "Write",
                 "input": {"file_path": "outside/leak.py", "content": "x = 1"}},
            ]},
        })
        # The fake CLI never lands the write; Olympus must gate it before any result.
        _emit({
            "type": "result", "subtype": "success", "is_error": False, "session_id": sid,
            "num_turns": 1, "result": "done",
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0},
        })
        return 0

    if scenario == "max_turns":
        sid = "550e8400-e29b-41d4-a716-446655440002"
        _emit({"type": "system", "subtype": "init", "session_id": sid})
        _emit({
            "type": "result", "subtype": "error_max_turns", "is_error": False,
            "session_id": sid, "terminal_reason": "max_turn_requests",
            "num_turns": 3, "result": "partial work",
            "usage": {"input_tokens": 500, "output_tokens": 100, "cache_read_input_tokens": 0},
        })
        return 0

    if scenario == "multi_result_loop":
        sid = "550e8400-e29b-41d4-a716-446655440003"
        _emit({"type": "system", "subtype": "init", "session_id": sid})
        for _ in range(5):
            _emit({
                "type": "result", "subtype": "success", "is_error": False, "session_id": sid,
                "num_turns": 1, "result": "looping",
                "usage": {
                    "input_tokens": 500, "output_tokens": 100,
                    "cache_read_input_tokens": 200,
                },
            })
            time.sleep(0.2)
        return 0

    if scenario == "error_result":
        secret = os.environ.get("FAKE_CC_LEAK_SECRET", "")
        _emit({
            "type": "system", "subtype": "init",
            "session_id": "550e8400-e29b-41d4-a716-446655440004",
        })
        _emit({
            "type": "result", "subtype": "error_during_execution", "is_error": True,
            "session_id": "550e8400-e29b-41d4-a716-446655440004",
            "result": f"authentication failed with key {secret}",
            "usage": {"input_tokens": 0, "output_tokens": 0},
        })
        return 1

    if scenario == "stderr_fail":
        secret = os.environ.get("FAKE_CC_LEAK_SECRET", "")
        sys.stderr.write(f"fatal crash leaking {secret}\\n")
        sys.stderr.flush()
        return 2

    if scenario == "hang_with_grandchild":
        grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        pid_file = os.environ.get("FAKE_CC_GRANDCHILD_PID_FILE")
        if pid_file:
            with open(pid_file, "w", encoding="utf-8") as handle:
                handle.write(str(grandchild.pid))
        _emit({
            "type": "system", "subtype": "init",
            "session_id": "550e8400-e29b-41d4-a716-446655440005",
        })
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _install_fake_claude(tmp_path: Path, name: str = "fake-claude") -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{_FAKE_CLAUDE_SOURCE}", encoding="utf-8")
    script.chmod(0o755)
    _reset_claude_code_availability_cache()
    return script


@pytest.fixture(autouse=True)
def _clean_claude_caches() -> Any:
    _reset_claude_code_availability_cache()
    yield
    _reset_claude_code_availability_cache()


class _EligibleProvider:
    """A duck-typed remote-provider double that opts into external-driver eligibility."""

    provider_name = "fake-remote"
    model_name = "fake-model"
    supports_external_driver = True


def _new_store_and_run(
    tmp_path: Path,
    *,
    max_tokens: int | None = None,
    max_llm_calls: int | None = None,
) -> tuple[RunStore, str]:
    store = RunStore(tmp_path / "olympus.db")
    policy_kwargs: dict[str, Any] = {}
    if max_tokens is not None:
        policy_kwargs["max_total_tokens"] = max_tokens
    if max_llm_calls is not None:
        policy_kwargs["max_llm_calls"] = max_llm_calls
    run_id = store.create_run(
        title="test goal",
        mode=RunMode.SIMULATION,
        budget_policy=BudgetPolicy(**policy_kwargs),
    )
    return store, run_id


def _request(workspace: Path, **overrides: Any) -> DriverTurnRequest:
    values: dict[str, Any] = {
        "workspace_path": workspace,
        "env_root": workspace,
        "system_prompt": "",
        "user_prompt": "do the thing",
        "actor": "hephaestus",
    }
    values.update(overrides)
    return DriverTurnRequest(**values)


def test_claude_code_driver_streams_events_usage_receipt_and_cleans_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    capture_path = tmp_path / "capture.json"
    trace_path = tmp_path / "trace.jsonl"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("FAKE_CC_SCENARIO", "happy")
    monkeypatch.setenv("FAKE_CC_CAPTURE_PATH", str(capture_path))
    monkeypatch.delenv("OLYMPUS_CLAUDE_CODE_BIN", raising=False)

    store, run_id = _new_store_and_run(tmp_path)
    events: list[tuple[str, dict[str, Any]]] = []
    handles: list[ActiveTurnHandle] = []

    driver = ClaudeCodeDriver(binary=str(fake_bin), store=store, run_id=run_id)
    outcome = driver.run_turn(
        _request(
            workspace,
            system_prompt="You are Hephaestus.",
            user_prompt="--implement feature safely",
            task_id="T1",
            write_scope=["src/app.py"],
            trace_path=trace_path,
            model="fake-model",
        ),
        on_event=lambda kind, payload: events.append((kind, payload)),
        on_handle=handles.append,
    )

    assert outcome.completed is True
    assert outcome.stop_reason == "final_response"
    assert outcome.final_content == "Final answer OK"
    assert outcome.steps_taken == 1
    assert outcome.total_input_tokens == 120
    assert outcome.total_output_tokens == 34
    assert outcome.total_cache_read_tokens == 40
    assert outcome.total_cache_write_tokens == 7
    assert outcome.driver_name == "claude_code"

    assert len(handles) == 1
    assert handles[0].supports_steer is False
    assert handles[0].steer("try harder", source="user") is False

    kinds = [kind for kind, _ in events]
    assert "agent.tool_started" in kinds
    assert "agent.tool_finished" in kinds
    assert "text_delta" in kinds
    assert kinds.count("llm") == 1
    assert kinds[-1] == "receipt"

    tool_finished = next(payload for kind, payload in events if kind == "agent.tool_finished")
    assert tool_finished["tool"] == "Read"
    assert tool_finished["status"] == "ok"
    assert tool_finished["error_signature"] == ""

    ledger = store.get_run(run_id)["budget_ledger"]
    assert ledger.input_tokens == 120
    assert ledger.output_tokens == 34
    assert ledger.cache_read_tokens == 40
    assert ledger.llm_calls_used == 1

    receipt_events = [e for e in store.list_events(run_id) if e.event_type == "turn.receipt"]
    assert len(receipt_events) == 1
    assert receipt_events[0].payload["llm"]["calls"] == 1

    captured = json.loads(capture_path.read_text(encoding="utf-8"))
    argv = captured["argv"]
    env = captured["env"]
    assert captured["cwd"] == str(workspace.resolve())
    assert argv[:3] == ["-p", "--bare", "--output-format"]
    assert argv[-2:] == ["--", "--implement feature safely"]
    assert "stream-json" in argv
    assert "--model" in argv and "fake-model" in argv
    assert "--append-system-prompt" in argv
    assert "--allowedTools" in argv
    allowed_entry = argv[argv.index("--allowedTools") + 1]
    assert set(allowed_entry.split(",")) == {"Bash", "Edit", "Glob", "Grep", "Read", "Write"}
    assert "--settings" in argv
    settings = json.loads(argv[argv.index("--settings") + 1])
    allow_rules = settings["permissions"]["allow"]
    assert "Edit(//src/app.py/**)" in allow_rules
    assert "Write(//src/app.py/**)" in allow_rules
    config_dir = env.get("CLAUDE_CONFIG_DIR", "")
    assert config_dir and not Path(config_dir).exists()  # ephemeral dir cleaned after turn
    assert env.get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC") == "1"

    trace_records = [
        json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]
    spawn_record = next(r for r in trace_records if r["event"] == "claude_code.spawn")
    prompt_entry = next(a for a in spawn_record["argv"] if a.startswith("<prompt: "))
    assert prompt_entry == "<prompt: 26 chars>"


def test_claude_code_native_gate_blocks_out_of_scope_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    workspace = tmp_path / "ws"
    (workspace / "outside").mkdir(parents=True)
    monkeypatch.setenv("FAKE_CC_SCENARIO", "out_of_scope_write")

    events: list[tuple[str, dict[str, Any]]] = []
    driver = ClaudeCodeDriver(binary=str(fake_bin))
    outcome = driver.run_turn(
        _request(
            workspace,
            write_scope=["src/**"],
            strict_scope=True,
        ),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )

    finished = [payload for kind, payload in events if kind == "agent.tool_finished"]
    assert len(finished) == 1
    assert finished[0]["tool"] == "Write"
    assert finished[0]["is_error"] is True
    assert finished[0]["error_signature"] != ""
    assert outcome.receipt["tools"] == [{"tool": "Write", "status": "denied", "duration_ms": 0}]
    assert not (workspace / "outside" / "leak.py").exists()


def test_claude_code_read_only_and_disable_tools_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    capture_path = tmp_path / "capture.json"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("FAKE_CC_SCENARIO", "happy")
    monkeypatch.setenv("FAKE_CC_CAPTURE_PATH", str(capture_path))

    driver = ClaudeCodeDriver(binary=str(fake_bin))
    driver.run_turn(_request(workspace, read_only=True, actor="argus"))
    argv = json.loads(capture_path.read_text(encoding="utf-8"))["argv"]
    allowed_entry = argv[argv.index("--allowedTools") + 1]
    assert set(allowed_entry.split(",")) == {"Read", "Glob", "Grep"}
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert "Edit" in settings["permissions"]["deny"]

    driver.run_turn(_request(workspace, disable_tools=True, actor="prometheus"))
    argv = json.loads(capture_path.read_text(encoding="utf-8"))["argv"]
    assert "--disallowedTools" in argv
    assert "--allowedTools" not in argv

    ro_perms = _build_permission_settings(_request(workspace, read_only=True))
    assert set(ro_perms["permissions"]["deny"]) >= {"Edit", "Write", "Bash"}


def test_claude_code_forbidden_globs_and_relaxed_scope_settings() -> None:
    workspace = Path(".")
    scoped = _build_permission_settings(
        _request(
            workspace,
            strict_scope=True,
            write_scope=["src/pkg/", "core/*.py"],
            forbidden_globs=["src/pkg/secret.py"],
        )
    )
    assert "Edit(//src/pkg/**)" in scoped["permissions"]["allow"]
    assert "Edit(//core/*.py)" in scoped["permissions"]["allow"]
    assert "Write(//src/pkg/secret.py/**)" in scoped["permissions"]["deny"]

    relaxed = _build_permission_settings(
        _request(workspace, strict_scope=False, write_scope=["ignored/**"])
    )
    assert "allow" not in relaxed.get("permissions", {})


def test_claude_code_budget_exhaustion_and_max_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    store, run_id = _new_store_and_run(tmp_path, max_tokens=500)
    monkeypatch.setenv("FAKE_CC_SCENARIO", "multi_result_loop")
    driver = ClaudeCodeDriver(
        binary=str(fake_bin),
        store=store,
        run_id=run_id,
        term_grace_seconds=0.3,
        cancel_grace_seconds=0.5,
    )
    budget_outcome = driver.run_turn(_request(workspace))
    assert budget_outcome.completed is False
    assert budget_outcome.stop_reason.startswith("budget_exhausted:")
    assert budget_outcome.steps_taken == 1

    monkeypatch.setenv("FAKE_CC_SCENARIO", "max_turns")
    plain_driver = ClaudeCodeDriver(
        binary=str(fake_bin), term_grace_seconds=0.3, cancel_grace_seconds=0.5
    )
    step_outcome = plain_driver.run_turn(_request(workspace, max_steps=3))
    assert step_outcome.completed is False
    assert step_outcome.stop_reason == "max_steps_exceeded"
    assert step_outcome.final_content == "partial work"

    # max_llm_calls=1 caps --max-turns and settles exactly one honest call
    call_cap_store, call_cap_run = _new_store_and_run(tmp_path / "callcap", max_llm_calls=1)
    cap_capture = tmp_path / "call_cap_capture.json"
    monkeypatch.setenv("FAKE_CC_SCENARIO", "multi_result_loop")
    monkeypatch.setenv("FAKE_CC_CAPTURE_PATH", str(cap_capture))
    capped_driver = ClaudeCodeDriver(
        binary=str(fake_bin),
        store=call_cap_store,
        run_id=call_cap_run,
        term_grace_seconds=0.3,
        cancel_grace_seconds=0.5,
    )
    capped_outcome = capped_driver.run_turn(_request(workspace))
    assert capped_outcome.completed is False
    assert capped_outcome.steps_taken == 1
    cap_argv = json.loads(cap_capture.read_text(encoding="utf-8"))["argv"]
    assert cap_argv[cap_argv.index("--max-turns") + 1] == "1"
    assert call_cap_store.get_run(call_cap_run)["budget_ledger"].llm_calls_used == 1
    assert call_cap_store.get_run(call_cap_run)["budget_ledger"].llm_calls_reserved == 0
    monkeypatch.delenv("FAKE_CC_CAPTURE_PATH", raising=False)

    # A follow-up turn when the call budget is already exhausted fails preflight
    preflight_outcome = capped_driver.run_turn(_request(workspace, user_prompt="again"))
    assert preflight_outcome.completed is False
    assert preflight_outcome.stop_reason.startswith("budget_exhausted:")
    assert preflight_outcome.steps_taken == 0


def test_claude_code_session_dir_persists_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    capture_path = tmp_path / "capture.json"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session_dir = tmp_path / "sessions"
    monkeypatch.setenv("FAKE_CC_SCENARIO", "happy")
    monkeypatch.setenv("FAKE_CC_CAPTURE_PATH", str(capture_path))

    driver = ClaudeCodeDriver(binary=str(fake_bin))
    first = driver.run_turn(
        _request(workspace, session_dir=session_dir, user_prompt="start review")
    )
    assert first.native_session_persisted is True
    saved_id = (session_dir / "session_id.txt").read_text(encoding="utf-8").strip()
    assert _is_safe_session_id(saved_id)
    argv_first = json.loads(capture_path.read_text(encoding="utf-8"))["argv"]
    assert "--session-id" in argv_first

    second = driver.run_turn(
        _request(workspace, session_dir=session_dir, user_prompt="continue review")
    )
    assert second.completed is True
    argv_second = json.loads(capture_path.read_text(encoding="utf-8"))["argv"]
    assert "--resume" in argv_second
    assert argv_second[argv_second.index("--resume") + 1] == saved_id
    assert "--session-id" not in argv_second

    # A malformed caller id must fall back to a fresh UUID without poisoning argv.
    third = driver.run_turn(
        _request(
            workspace,
            session_dir=tmp_path / "other",
            session_id="../../etc/passwd",
            user_prompt="malformed",
        )
    )
    assert third.completed is True
    argv_third = json.loads(capture_path.read_text(encoding="utf-8"))["argv"]
    assert "--session-id" in argv_third
    assert "../../etc/passwd" not in argv_third


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group semantics only")
@pytest.mark.parametrize(
    "scenario",
    ["hang_with_grandchild"],
)
def test_claude_code_cancel_reclaims_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    pid_file = tmp_path / "grandchild.pid"
    monkeypatch.setenv("FAKE_CC_SCENARIO", scenario)
    monkeypatch.setenv("FAKE_CC_GRANDCHILD_PID_FILE", str(pid_file))

    driver = ClaudeCodeDriver(
        binary=str(fake_bin), term_grace_seconds=0.2, cancel_grace_seconds=0.5
    )
    handle_ready = Event()
    captured_handle: list[ActiveTurnHandle] = []

    def on_handle(handle: ActiveTurnHandle) -> None:
        captured_handle.append(handle)
        handle_ready.set()

    def cancel_soon() -> None:
        handle_ready.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        captured_handle[0].cancel(reason="user_abort")

    started_at = time.monotonic()
    canceller = Thread(target=cancel_soon, daemon=True)
    canceller.start()
    outcome = driver.run_turn(_request(workspace, user_prompt="hang"), on_handle=on_handle)
    canceller.join(timeout=5.0)
    elapsed = time.monotonic() - started_at

    assert outcome.completed is False
    assert outcome.stop_reason == "cancelled"
    assert elapsed < 3.0
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert not alive


def test_claude_code_errors_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = _install_fake_claude(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = "sk-leak-check-abcdef123456"
    monkeypatch.setenv("FAKE_CC_LEAK_SECRET", secret)
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)

    driver = ClaudeCodeDriver(binary=str(fake_bin))

    monkeypatch.setenv("FAKE_CC_SCENARIO", "error_result")
    err_outcome = driver.run_turn(_request(workspace, user_prompt="fail"))
    assert err_outcome.completed is False
    assert err_outcome.stop_reason.startswith("claude_code_error:")
    assert secret not in err_outcome.stop_reason

    monkeypatch.setenv("FAKE_CC_SCENARIO", "stderr_fail")
    stderr_outcome = driver.run_turn(_request(workspace, user_prompt="crash"))
    assert stderr_outcome.completed is False
    assert stderr_outcome.stop_reason.startswith("claude_code_error:")
    assert secret not in stderr_outcome.stop_reason


def test_claude_code_cancel_terminates_hanging_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-platform cancel path: a SIGTERM-ignoring child is force-killed."""
    fake_bin = _install_fake_claude(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("FAKE_CC_SCENARIO", "hang_with_grandchild")

    driver = ClaudeCodeDriver(
        binary=str(fake_bin), term_grace_seconds=0.2, cancel_grace_seconds=0.5
    )
    handle_ready = Event()
    captured_handle: list[ActiveTurnHandle] = []

    def on_handle(handle: ActiveTurnHandle) -> None:
        captured_handle.append(handle)
        handle_ready.set()

    def cancel_soon() -> None:
        handle_ready.wait(timeout=5.0)
        captured_handle[0].cancel(reason="user_abort")

    started_at = time.monotonic()
    canceller = Thread(target=cancel_soon, daemon=True)
    canceller.start()
    outcome = driver.run_turn(_request(workspace, user_prompt="hang"), on_handle=on_handle)
    canceller.join(timeout=5.0)

    assert outcome.completed is False
    assert outcome.stop_reason == "cancelled"
    assert time.monotonic() - started_at < 6.0


def test_claude_code_availability_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_claude_code_availability_cache()
    assert claude_code_available(binary="/nonexistent/path/to/claude") is False
    with pytest.raises(ClaudeCodeNotAvailableError):
        ClaudeCodeDriver(binary="/nonexistent/path/to/claude")

    fake_bin = _install_fake_claude(tmp_path, name="claude-bad-help")
    monkeypatch.setenv("FAKE_CC_NO_STREAM_JSON_HELP", "1")
    assert claude_code_available(binary=str(fake_bin)) is False

    monkeypatch.delenv("FAKE_CC_NO_STREAM_JSON_HELP", raising=False)
    _reset_claude_code_availability_cache()
    assert claude_code_available(binary=str(fake_bin)) is True

    monkeypatch.setenv("OLYMPUS_CLAUDE_CODE_BIN", str(fake_bin))
    factories = default_driver_factories(
        store=None,
        run_id=None,
        provider=None,
        execution_drivers=ExecutionDriversConfig(),
    )
    assert "claude_code" in factories
    registry = DriverRegistry(factories=factories)
    driver, model = registry.resolve_external("claude_code@claude-sonnet-4-5")
    assert isinstance(driver, ClaudeCodeDriver)
    assert model == "claude-sonnet-4-5"

    # Mock providers never route to external drivers through availability probes here.
    from olympus.harness.driver import resolve_driver_spec

    monkeypatch.setattr("olympus.harness.pi.pi_available", lambda **_: False)
    monkeypatch.setattr("olympus.harness.opencode.opencode_available", lambda **_: False)
    monkeypatch.setattr(
        "olympus.harness.claude_code.claude_code_available",
        lambda **_: True,
    )
    mock_spec = resolve_driver_spec("auto", provider=MockLLMProvider(responses=[]))
    assert mock_spec.startswith("test_mock")


@pytest.mark.real_driver_resolution
def test_claude_code_auto_resolution_without_test_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production ``auto`` resolution falls through pi/opencode to claude_code."""
    from olympus.harness.driver import resolve_driver_spec

    fake_bin = _install_fake_claude(tmp_path, name="fake-claude-auto")
    monkeypatch.setenv("OLYMPUS_CLAUDE_CODE_BIN", str(fake_bin))
    monkeypatch.delenv("FAKE_CC_NO_STREAM_JSON_HELP", raising=False)
    _reset_claude_code_availability_cache()
    monkeypatch.setattr("olympus.harness.pi.pi_available", lambda **_: False)
    monkeypatch.setattr("olympus.harness.opencode.opencode_available", lambda **_: False)
    spec = resolve_driver_spec("auto", provider=_EligibleProvider())
    assert spec == "claude_code@fake-model"

    assert _safe_argv(["claude", "-p", "--bare", "--", "secret prompt text"]) == [
        "-p",
        "--bare",
        "--",
        "<prompt: 18 chars>",
    ]
