"""Offline CodeBuddyDriver protocol tests and contract verification.

Every test drives a deterministic local fake ``codebuddy`` Python script:
zero network and zero real LLM calls.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest

from olympus.core.contracts import BudgetPolicy, RunMode
from olympus.core.store import RunStore
from olympus.harness.codebuddy import (
    CodeBuddyDriver,
    CodeBuddyNotAvailableError,
    _reset_codebuddy_availability_cache,
    _safe_argv,
    codebuddy_available,
)
from olympus.harness.driver import (
    ActiveTurnHandle,
    DriverRegistry,
    DriverTurnRequest,
    ExecutionDriversConfig,
    default_driver_factories,
    resolve_driver_spec,
)

_FAKE_CODEBUDDY_SOURCE = '''
"""Deterministic fake CodeBuddy CLI for offline Olympus unit tests."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time


def _emit(record):
    sys.stdout.write(json.dumps(record, ensure_ascii=False) + "\\n")
    sys.stdout.flush()


def _write_json(name, payload):
    path = os.environ.get(name)
    if path:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)


def _usage(tin, tout, cache_read=0, cache_write=0):
    return {
        "input_tokens": tin,
        "output_tokens": tout,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
    }


def _init(session_id="sess_1"):
    return {
        "type": "system",
        "subtype": "init",
        "session_id": session_id,
        "model": "fake-codebuddy-model",
        "permissionMode": "bypassPermissions",
    }


def _assistant(text, *, tin, tout, cache_read=0, cache_write=0, tool=None, stop=None):
    content = []
    if text:
        content.append({"type": "text", "text": text})
    if tool is not None:
        content.append(
            {
                "type": "tool_use",
                "id": tool["id"],
                "name": tool["name"],
                "input": tool["input"],
            }
        )
    return {
        "type": "assistant",
        "session_id": "sess_1",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "fake-codebuddy-model",
            "content": content,
            "stop_reason": stop,
            "usage": _usage(tin, tout, cache_read, cache_write),
        },
    }


def _tool_result(call_id, content, *, is_error=False):
    return {
        "type": "user",
        "session_id": "sess_1",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content,
                    "is_error": is_error,
                }
            ],
        },
    }


def _result(session_id="sess_1", text="", *, is_error=False, subtype="success"):
    return {
        "type": "result",
        "subtype": subtype,
        "is_error": is_error,
        "result": text,
        "session_id": session_id,
        "num_turns": 1,
        "usage": _usage(0, 0),
    }


def main():
    argv = sys.argv[1:]
    if "--help" in argv:
        if os.environ.get("FAKE_CBC_NO_STREAM_HELP") == "1":
            sys.stdout.write("Usage: codebuddy [options]\\n  --output-format <format>\\n")
        else:
            sys.stdout.write(
                "Usage: codebuddy [options]\\n"
                "  --output-format <format>  text, json or stream-json\\n"
                "  --acp\\n"
            )
        return 0

    _write_json(
        "FAKE_CBC_CAPTURE_PATH",
        {
            "argv": argv,
            "cwd": os.getcwd(),
            "config_dir": os.environ.get("CODEBUDDY_CONFIG_DIR"),
            "api_key_present": bool(os.environ.get("CODEBUDDY_API_KEY")),
            "internet_env": os.environ.get("CODEBUDDY_INTERNET_ENVIRONMENT"),
            "disable_parent_memory": os.environ.get("CODEBUDDY_DISABLE_PARENT_MEMORY"),
            "plugin_dirs": os.environ.get("CODEBUDDY_PLUGIN_DIRS"),
            "disable_background": os.environ.get("CODEBUDDY_DISABLE_BACKGROUND_TASKS"),
        },
    )

    scenario = os.environ.get("FAKE_CBC_SCENARIO", "happy")

    if scenario == "happy":
        _emit(_init())
        _emit(
            _assistant(
                "Checking file...",
                tin=100,
                tout=20,
                cache_read=30,
                cache_write=10,
                tool={
                    "id": "call_1",
                    "name": "Read",
                    "input": {"file_path": "README.md"},
                },
                stop="tool_use",
            )
        )
        _emit(_tool_result("call_1", "hello world"))
        _emit(_assistant("Final answer OK", tin=50, tout=15, cache_read=40, stop="end_turn"))
        _emit(_result(text="Final answer OK"))
        return 0

    if scenario == "permission_denied":
        _emit(_init("sess_deny"))
        _emit(
            _assistant(
                "Editing",
                tin=10,
                tout=5,
                tool={
                    "id": "call_deny",
                    "name": "Edit",
                    "input": {"file_path": "blocked.txt"},
                },
                stop="tool_use",
            )
        )
        _emit(_tool_result("call_deny", "Permission denied: Edit", is_error=True))
        _emit(_assistant("Blocked by policy.", tin=5, tout=2, stop="end_turn"))
        _emit(_result("sess_deny", "Blocked by policy."))
        return 0

    if scenario == "multi_step_loop":
        _emit(_init("sess_loop"))
        for index in range(5):
            _emit(
                _assistant(
                    "step",
                    tin=500,
                    tout=100,
                    cache_read=200,
                    tool={
                        "id": "call_%d" % index,
                        "name": "Read",
                        "input": {"file_path": "README.md"},
                    },
                    stop="tool_use",
                )
            )
            time.sleep(0.2)
        return 0

    if scenario == "single_step_stop":
        _emit(_init("sess_one"))
        _emit(_assistant("Done in one.", tin=20, tout=5, stop="end_turn"))
        _emit(_result("sess_one", "Done in one."))
        return 0

    if scenario == "hang_with_grandchild":
        grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        pid_file = os.environ.get("FAKE_CBC_GRANDCHILD_PID_FILE")
        if pid_file:
            with open(pid_file, "w", encoding="utf-8") as handle:
                handle.write(str(grandchild.pid))
        _emit(_init("sess_hang"))
        if os.name != "nt":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(60)
        return 0

    if scenario == "error_result":
        secret = os.environ.get("FAKE_CBC_LEAK_SECRET", "")
        _emit(_init("sess_err"))
        _emit(_assistant("failed with " + secret, tin=10, tout=5, stop="error"))
        _emit(
            {
                "type": "result",
                "subtype": "error_during_execution",
                "is_error": True,
                "errors": ["Model unavailable with key " + secret],
                "session_id": "sess_err",
                "usage": _usage(0, 0),
            }
        )
        return 1

    if scenario == "stderr_fail":
        secret = os.environ.get("FAKE_CBC_LEAK_SECRET", "")
        sys.stderr.write("fatal crash leaking " + secret + "\\n")
        sys.stderr.flush()
        return 2

    if scenario == "transient_error_then_ok":
        _emit(_init("sess_retry"))
        _emit(
            {
                "type": "system",
                "subtype": "api_error",
                "session_id": "sess_retry",
                "error": "temporary 502",
            }
        )
        _emit(_assistant("Recovered", tin=10, tout=4, stop="end_turn"))
        _emit(_result("sess_retry", "Recovered"))
        return 0

    if scenario == "malformed_then_ok":
        sys.stdout.write("not json\\n")
        sys.stdout.flush()
        _emit(_init("sess_malformed"))
        _emit(_assistant("Recovered from noise", tin=10, tout=4, stop="end_turn"))
        _emit(_result("sess_malformed", "Recovered from noise"))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _install_fake_codebuddy(tmp_path: Path, name: str = "fake-codebuddy") -> Path:
    script = tmp_path / f"{name}.py"
    script.write_text(f"#!{sys.executable}\n{_FAKE_CODEBUDDY_SOURCE}", encoding="utf-8")
    _reset_codebuddy_availability_cache()
    if os.name == "nt":
        wrapper = tmp_path / f"{name}.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        return wrapper
    script.chmod(0o755)
    return script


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
    policy = BudgetPolicy(**policy_kwargs)
    run_id = store.create_run(
        title="test goal",
        mode=RunMode.SIMULATION,
        budget_policy=policy,
    )
    return store, run_id


def _request(workspace: Path, **overrides: Any) -> DriverTurnRequest:
    values: dict[str, Any] = {
        "workspace_path": workspace,
        "env_root": workspace,
        "system_prompt": "",
        "user_prompt": "do work",
        "actor": "hephaestus",
        "task_id": "T1",
    }
    values.update(overrides)
    return DriverTurnRequest(**values)


class _StubExternalProvider:
    model_name = "demo-model"
    provider_name = "demo"
    supports_external_driver = True


def _wait_for(condition: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("condition was not met before the timeout")


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            check=False,
        )
        output = (result.stdout or b"").decode("mbcs", errors="replace")
        return str(pid) in output
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_codebuddy_driver_streams_events_usage_receipt_and_cleans_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_codebuddy(tmp_path)
    capture_path = tmp_path / "capture.json"
    trace_path = tmp_path / "trace.jsonl"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = "sk-codebuddy-secret-abcdef123456"
    monkeypatch.setenv("FAKE_CBC_SCENARIO", "happy")
    monkeypatch.setenv("FAKE_CBC_CAPTURE_PATH", str(capture_path))
    monkeypatch.setenv("CODEBUDDY_API_KEY", secret)
    monkeypatch.setenv("CODEBUDDY_INTERNET_ENVIRONMENT", "internal")
    monkeypatch.setenv("CODEBUDDY_CONFIG_DIR", str(tmp_path / "host-config"))

    store, run_id = _new_store_and_run(tmp_path)
    events: list[tuple[str, dict[str, Any]]] = []
    handles: list[ActiveTurnHandle] = []

    driver = CodeBuddyDriver(binary=str(fake_bin), store=store, run_id=run_id)
    outcome = driver.run_turn(
        _request(
            workspace,
            system_prompt="You are Hephaestus.",
            user_prompt="--implement feature safely",
            model="hy4-preview",
            context_window=64000,
            write_scope=["src/app.py"],
            trace_path=trace_path,
        ),
        on_event=lambda kind, payload: events.append((kind, payload)),
        on_handle=handles.append,
    )

    assert outcome.completed is True
    assert outcome.stop_reason == "final_response"
    assert outcome.final_content == "Final answer OK"
    assert outcome.steps_taken == 2
    assert outcome.total_input_tokens == 150
    assert outcome.total_output_tokens == 35
    assert outcome.total_cache_read_tokens == 70
    assert outcome.total_cache_write_tokens == 10
    assert outcome.total_reasoning_tokens == 0
    assert outcome.driver_name == "codebuddy"

    assert len(handles) == 1
    assert handles[0].supports_steer is False
    assert handles[0].steer("try harder", source="user") is False

    kinds = [kind for kind, _ in events]
    assert "agent.tool_started" in kinds
    assert "agent.tool_finished" in kinds
    assert "text_delta" in kinds
    assert kinds.count("llm") == 2
    assert kinds[-1] == "receipt"

    text_delta = next(payload for kind, payload in events if kind == "text_delta")
    assert text_delta == {"text": "Checking file...", "replace": True}
    tool_finished = next(payload for kind, payload in events if kind == "agent.tool_finished")
    assert tool_finished["tool"] == "Read"
    assert tool_finished["status"] == "ok"
    assert tool_finished["error_signature"] == ""

    ledger = store.get_run(run_id)["budget_ledger"]
    assert ledger.input_tokens == 150
    assert ledger.output_tokens == 35
    assert ledger.cache_read_tokens == 70
    assert ledger.cache_write_tokens == 10
    assert ledger.total_tokens == 265
    assert ledger.llm_calls_used == 2

    receipt_events = [e for e in store.list_events(run_id) if e.event_type == "turn.receipt"]
    assert len(receipt_events) == 1
    assert receipt_events[0].payload["llm"]["calls"] == 2
    assert receipt_events[0].payload["llm"]["total_tokens"] == 265
    receipt_tools = receipt_events[0].payload["tools"]
    assert len(receipt_tools) == 1
    assert receipt_tools[0]["tool"] == "Read"
    assert receipt_tools[0]["status"] == "ok"
    assert receipt_tools[0]["duration_ms"] >= 0

    captured = json.loads(capture_path.read_text(encoding="utf-8"))
    assert captured["cwd"] == str(workspace.resolve())
    assert captured["api_key_present"] is True
    assert captured["internet_env"] == "internal"
    assert captured["disable_parent_memory"] == "1"
    assert captured["plugin_dirs"] == ""
    assert captured["disable_background"] == "1"
    assert captured["config_dir"] != str(tmp_path / "host-config")
    assert not Path(captured["config_dir"]).exists()

    argv = captured["argv"]
    assert argv[:2] == ["-p", "--output-format"]
    assert "stream-json" in argv
    assert "--strict-mcp-config" in argv
    assert "--setting-sources" in argv
    assert argv[argv.index("--setting-sources") + 1] == "user"
    assert "--no-session-persistence" in argv
    assert "--permission-mode" in argv
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert "--model" in argv
    assert argv[argv.index("--model") + 1] == "hy4-preview"
    assert "--context-window" in argv
    assert argv[argv.index("--context-window") + 1] == "64000"
    assert "--append-system-prompt" in argv
    assert argv[argv.index("--append-system-prompt") + 1] == "You are Hephaestus."
    assert argv[-2:] == ["--", "--implement feature safely"]

    trace_text = trace_path.read_text(encoding="utf-8")
    assert secret not in trace_text
    trace_records = [json.loads(line) for line in trace_text.splitlines()]
    spawn_record = next(r for r in trace_records if r["event"] == "codebuddy.spawn")
    assert spawn_record["argv"][-1].startswith("<prompt: ")
    assert _safe_argv(["codebuddy", "--append-system-prompt", "secret", "--", "prompt"]) == [
        "--append-system-prompt",
        "<6 chars>",
        "--",
        "<prompt: 6 chars>",
    ]


def test_codebuddy_driver_permissions_read_only_and_disabled_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_codebuddy(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    events: list[tuple[str, dict[str, Any]]] = []

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "permission_denied")
    outcome = CodeBuddyDriver(binary=str(fake_bin)).run_turn(
        _request(workspace, user_prompt="try edit"),
        on_event=lambda kind, payload: events.append((kind, payload)),
    )
    assert outcome.completed is True
    assert outcome.receipt["tools"] == [{"tool": "Edit", "status": "denied", "duration_ms": 0}]
    finished = next(payload for kind, payload in events if kind == "agent.tool_finished")
    assert finished["status"] == "error"
    assert finished["error_signature"] != ""

    read_capture = tmp_path / "readonly.json"
    monkeypatch.setenv("FAKE_CBC_SCENARIO", "single_step_stop")
    monkeypatch.setenv("FAKE_CBC_CAPTURE_PATH", str(read_capture))
    read_outcome = CodeBuddyDriver(binary=str(fake_bin)).run_turn(
        _request(workspace, read_only=True)
    )
    assert read_outcome.completed is True
    read_argv = json.loads(read_capture.read_text(encoding="utf-8"))["argv"]
    assert read_argv[read_argv.index("--tools") + 1] == "Read,Grep,Glob"

    no_tool_capture = tmp_path / "notools.json"
    monkeypatch.setenv("FAKE_CBC_CAPTURE_PATH", str(no_tool_capture))
    no_tool_outcome = CodeBuddyDriver(binary=str(fake_bin)).run_turn(
        _request(workspace, disable_tools=True)
    )
    assert no_tool_outcome.completed is True
    no_tool_argv = json.loads(no_tool_capture.read_text(encoding="utf-8"))["argv"]
    assert no_tool_argv[no_tool_argv.index("--tools") + 1] == ""


def test_codebuddy_driver_enforces_budget_and_max_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_codebuddy(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    store, run_id = _new_store_and_run(tmp_path, max_tokens=500)
    monkeypatch.setenv("FAKE_CBC_SCENARIO", "multi_step_loop")
    budget_outcome = CodeBuddyDriver(
        binary=str(fake_bin),
        store=store,
        run_id=run_id,
        term_grace_seconds=0.2,
        cancel_grace_seconds=0.5,
    ).run_turn(_request(workspace, user_prompt="loop"))
    assert budget_outcome.completed is False
    assert budget_outcome.stop_reason.startswith("budget_exhausted:")
    assert budget_outcome.steps_taken == 1
    ledger = store.get_run(run_id)["budget_ledger"]
    assert ledger.llm_calls_used == 1
    assert ledger.input_tokens == 500

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "multi_step_loop")
    step_outcome = CodeBuddyDriver(
        binary=str(fake_bin), term_grace_seconds=0.2, cancel_grace_seconds=0.5
    ).run_turn(_request(workspace, user_prompt="loop", max_steps=1))
    assert step_outcome.completed is False
    assert step_outcome.stop_reason == "max_steps_exceeded"
    assert step_outcome.steps_taken == 1

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "single_step_stop")
    ok_outcome = CodeBuddyDriver(binary=str(fake_bin)).run_turn(
        _request(workspace, user_prompt="one shot", max_steps=1)
    )
    assert ok_outcome.completed is True
    assert ok_outcome.stop_reason == "final_response"
    assert ok_outcome.final_content == "Done in one."


def test_codebuddy_driver_cancel_reclaims_process_group_with_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_codebuddy(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    pid_file = tmp_path / "grandchild.pid"
    monkeypatch.setenv("FAKE_CBC_SCENARIO", "hang_with_grandchild")
    monkeypatch.setenv("FAKE_CBC_GRANDCHILD_PID_FILE", str(pid_file))

    driver = CodeBuddyDriver(binary=str(fake_bin), term_grace_seconds=0.2, cancel_grace_seconds=0.5)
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
    outcome = driver.run_turn(
        _request(workspace, user_prompt="hang"),
        on_handle=on_handle,
    )
    canceller.join(timeout=5.0)
    elapsed = time.monotonic() - started_at

    assert outcome.completed is False
    assert outcome.stop_reason == "cancelled"
    assert elapsed < 5.0
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and _pid_alive(grandchild_pid):
        time.sleep(0.05)
    if _pid_alive(grandchild_pid):
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(grandchild_pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        pytest.fail("grandchild process survived cancellation")


def test_codebuddy_driver_errors_redaction_and_transient_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_codebuddy(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = "sk-leak-check-codebuddy-abcdef123456"
    monkeypatch.setenv("FAKE_CBC_LEAK_SECRET", secret)
    monkeypatch.setenv("CODEBUDDY_API_KEY", secret)

    driver = CodeBuddyDriver(binary=str(fake_bin))

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "error_result")
    err_outcome = driver.run_turn(_request(workspace, user_prompt="fail"))
    assert err_outcome.completed is False
    assert err_outcome.stop_reason.startswith("codebuddy_error:")
    assert secret not in err_outcome.stop_reason
    assert "***" in err_outcome.stop_reason

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "stderr_fail")
    stderr_outcome = driver.run_turn(_request(workspace, user_prompt="crash"))
    assert stderr_outcome.completed is False
    assert stderr_outcome.stop_reason.startswith("codebuddy_error:")
    assert secret not in stderr_outcome.stop_reason
    assert "***" in stderr_outcome.stop_reason

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "transient_error_then_ok")
    ok_outcome = driver.run_turn(_request(workspace, user_prompt="recover"))
    assert ok_outcome.completed is True
    assert ok_outcome.final_content == "Recovered"

    monkeypatch.setenv("FAKE_CBC_SCENARIO", "malformed_then_ok")
    noisy_outcome = driver.run_turn(_request(workspace, user_prompt="noise"))
    assert noisy_outcome.completed is True
    assert noisy_outcome.final_content == "Recovered from noise"


def test_codebuddy_driver_persists_and_resumes_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = _install_fake_codebuddy(tmp_path)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    session_dir = tmp_path / "session"
    first_capture = tmp_path / "first.json"
    second_capture = tmp_path / "second.json"
    monkeypatch.setenv("FAKE_CBC_SCENARIO", "happy")
    monkeypatch.setenv("FAKE_CBC_CAPTURE_PATH", str(first_capture))

    driver = CodeBuddyDriver(binary=str(fake_bin))
    first = driver.run_turn(_request(workspace, session_dir=session_dir, user_prompt="first"))
    assert first.completed is True
    assert first.native_session_persisted is True
    assert (session_dir / "session_id.txt").read_text(encoding="utf-8").strip() == "sess_1"
    first_captured = json.loads(first_capture.read_text(encoding="utf-8"))
    assert "--no-session-persistence" not in first_captured["argv"]
    assert "--resume" not in first_captured["argv"]
    config_dir = Path(first_captured["config_dir"])
    assert config_dir == session_dir / "codebuddy_config"
    assert config_dir.is_dir()

    monkeypatch.setenv("FAKE_CBC_CAPTURE_PATH", str(second_capture))
    second = driver.run_turn(_request(workspace, session_dir=session_dir, user_prompt="second"))
    assert second.completed is True
    assert second.native_session_persisted is True
    second_argv = json.loads(second_capture.read_text(encoding="utf-8"))["argv"]
    assert second_argv[second_argv.index("--resume") + 1] == "sess_1"


def test_codebuddy_availability_registry_and_auto_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _reset_codebuddy_availability_cache()
    assert codebuddy_available(binary="/nonexistent/path/to/codebuddy") is False
    with pytest.raises(CodeBuddyNotAvailableError):
        CodeBuddyDriver(binary="/nonexistent/path/to/codebuddy")

    fake_bin = _install_fake_codebuddy(tmp_path, name="codebuddy-bad-help")
    monkeypatch.setenv("FAKE_CBC_NO_STREAM_HELP", "1")
    assert codebuddy_available(binary=str(fake_bin)) is False

    monkeypatch.delenv("FAKE_CBC_NO_STREAM_HELP", raising=False)
    _reset_codebuddy_availability_cache()
    assert codebuddy_available(binary=str(fake_bin)) is True

    monkeypatch.setenv("OLYMPUS_CODEBUDDY_BIN", str(fake_bin))
    factories = default_driver_factories(
        store=None,
        run_id=None,
        provider=None,
        execution_drivers=ExecutionDriversConfig(),
    )
    assert "codebuddy" in factories
    registry = DriverRegistry(factories=factories)
    driver, model = registry.resolve_external("codebuddy@hy4-preview")
    assert isinstance(driver, CodeBuddyDriver)
    assert model == "hy4-preview"

    monkeypatch.setattr("olympus.harness.pi.pi_available", lambda **_: False)
    monkeypatch.setattr("olympus.harness.opencode.opencode_available", lambda **_: False)
    monkeypatch.setattr("olympus.harness.codebuddy.codebuddy_available", lambda **_: True)
    resolved = resolve_driver_spec("auto", provider=_StubExternalProvider())  # type: ignore[arg-type]
    assert resolved == "codebuddy@demo-model"
