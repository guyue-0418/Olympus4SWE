"""Single-turn JSONL adapter for the OpenAI Codex CLI."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from olympus.core.contracts import new_id
from olympus.harness.diff_gate import run_diff_gate
from olympus.harness.driver import ActiveTurnHandle, DriverEvent, DriverTurnRequest, TurnOutcome
from olympus.harness.receipt import build_turn_receipt
from olympus.harness.worktree import SandboxHandle, snapshot_sandbox_state
from olympus.tools.aci import build_sandbox_env

if TYPE_CHECKING:
    from olympus.core.store import RunStore

_INSTALL_HINT = "Install Codex CLI or set OLYMPUS_CODEX_BIN to its executable."
_SECRET_ENV = re.compile(r"api[_-]?key|token|secret|password|passwd|credential|auth", re.I)
_OAUTH_TOKEN_FIELDS = ("access_token", "refresh_token", "id_token")
_TOOL_NAMES = {
    "command_execution": "shell",
    "file_change": "apply_patch",
    "mcp_tool_call": "mcp",
    "web_search": "web_search",
    "collab_tool_call": "collab",
}


class CodexNotAvailableError(RuntimeError):
    """The Codex executable was missing, unusable, or lacked the required flags."""


class _CodexAuthError(RuntimeError):
    """The local file-based login could not be staged or safely updated."""


class _Usage(TypedDict):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    reasoning_tokens: int


def _resolve_binary(binary: str | None) -> Path:
    name = binary or os.getenv("OLYMPUS_CODEX_BIN") or "codex"
    resolved = shutil.which(name)
    if resolved is None:
        raise CodexNotAvailableError(_INSTALL_HINT)
    return Path(resolved).absolute()


def _runtime_env(state: Path, base: Mapping[str, str]) -> dict[str, str]:
    env = {
        name: value
        for name, value in base.items()
        if not name.upper().startswith(("CODEX_", "OPENAI_")) and not _SECRET_ENV.search(name)
    }
    env.update(
        CODEX_HOME=str(state),
        XDG_CONFIG_HOME=str(state / "config"),
        XDG_DATA_HOME=str(state / "data"),
        XDG_STATE_HOME=str(state / "state"),
        XDG_CACHE_HOME=str(state / "cache"),
    )
    return env


@lru_cache(maxsize=32)
def _probe(binary: Path, mtime_ns: int, size: int) -> bool:
    # The mtime and size invalidate cached capabilities when a CLI is replaced in place.
    try:
        with tempfile.TemporaryDirectory(prefix="olympus-codex-probe-") as tmp:
            env = _runtime_env(Path(tmp), os.environ)
            version = subprocess.run(
                [str(binary), "--version"], env=env, capture_output=True, timeout=10, check=False
            )
            help_result = subprocess.run(
                [str(binary), "--ask-for-approval", "never", "exec", "--help"],
                env=env,
                capture_output=True,
                timeout=10,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return (
        version.returncode == help_result.returncode == 0
        and b"codex" in version.stdout.lower()
        and all(flag in help_result.stdout for flag in (b"--json", b"--ephemeral", b"--sandbox"))
    )


def _checked_binary(binary: str | None) -> Path:
    resolved = _resolve_binary(binary)
    try:
        stat = resolved.stat()
    except OSError as exc:
        raise CodexNotAvailableError(_INSTALL_HINT) from exc
    if not _probe(resolved, stat.st_mtime_ns, stat.st_size):
        raise CodexNotAvailableError(
            f"Codex CLI must support JSONL and ephemeral exec. {_INSTALL_HINT}"
        )
    return resolved


def codex_available(*, binary: str | None = None) -> bool:
    """Check executable capabilities without running a model turn."""
    try:
        _checked_binary(binary)
    except CodexNotAvailableError:
        return False
    return True


def _auth_document(contents: bytes) -> dict[str, Any]:
    with suppress(ValueError):
        document = json.loads(contents)
        if isinstance(document, dict):
            return document
    return {}


def _auth_secrets(document: dict[str, Any]) -> set[str]:
    entries = [document.get("OPENAI_API_KEY"), document.get("personal_access_token")]
    tokens = document.get("tokens")
    if isinstance(tokens, dict):
        entries.extend(tokens.get(key) for key in _OAUTH_TOKEN_FIELDS)
    return {value for value in entries if isinstance(value, str) and value}


def _lock_auth(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _save_refreshed_auth(auth: Path, target: Path, original: bytes, refreshed: bytes) -> None:
    if original == refreshed:
        return
    original_tokens = _auth_document(original).get("tokens")
    rotated_tokens = _auth_document(refreshed).get("tokens")
    # Only publish a complete OAuth update for the account we started with.
    if (
        not isinstance(original_tokens, dict)
        or not isinstance(rotated_tokens, dict)
        or not original_tokens.get("refresh_token")
        or original_tokens.get("account_id") != rotated_tokens.get("account_id")
        or not all(
            isinstance(rotated_tokens.get(field), str) and rotated_tokens[field]
            for field in _OAUTH_TOKEN_FIELDS
        )
    ):
        raise _CodexAuthError("Codex produced an invalid update to its OAuth login")
    replacement: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".auth-", delete=False
        ) as output:
            replacement = Path(output.name)
            output.write(refreshed)
            output.flush()
            os.fsync(output.fileno())
        # Older CLI versions and interactive login may update the file without this lock.
        if auth.resolve() != target or not auth.is_file() or auth.read_bytes() != original:
            raise _CodexAuthError("Codex login changed during the turn; retry with current login")
        replacement.replace(target)
    finally:
        if replacement is not None:
            replacement.unlink(missing_ok=True)


@contextmanager
def _isolated_auth(
    state: Path, api_key: str, cancelled: Callable[[], bool]
) -> Iterator[set[str]]:
    if api_key:
        yield {api_key}
        return
    home = Path(os.getenv("CODEX_HOME") or Path.home() / ".codex")
    auth = home / "auth.json"
    if not auth.is_file():
        yield set()
        return

    # A stable sidecar serializes Olympus turns using the same file-based login.
    # Recent Codex CLI versions use this lock for their auth file commits too.
    scratch_auth = state / "auth.json"
    with ExitStack() as stack:
        try:
            fd = os.open(home / "auth.lock", os.O_CREAT | os.O_RDWR, 0o600)
            stack.callback(os.close, fd)
            while True:
                if cancelled():
                    break
                try:
                    _lock_auth(fd)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    time.sleep(0.025)
            target = auth.resolve()
            original = target.read_bytes() if not cancelled() and auth.is_file() else None
            if original is not None:
                scratch_auth.write_bytes(original)
                scratch_auth.chmod(0o600)
        except OSError as exc:
            raise _CodexAuthError("Codex could not stage its file-based login") from exc
        try:
            yield _auth_secrets(_auth_document(original)) if original is not None else set()
        finally:
            if original is not None:
                try:
                    _save_refreshed_auth(auth, target, original, scratch_auth.read_bytes())
                except OSError as exc:
                    raise _CodexAuthError("Codex could not save its refreshed login") from exc


def _prepare_runtime(request: DriverTurnRequest, state: Path, api_key: str) -> dict[str, str]:
    env = _runtime_env(
        state,
        build_sandbox_env(
            request.workspace_path, host_root=request.env_root, tmp_dir=state / "tmp"
        ),
    )
    if api_key:
        env["CODEX_API_KEY"] = api_key

    developer_instructions = request.system_prompt
    if not (request.read_only or request.disable_tools):
        developer_instructions += (
            "\n\nWorkspace policy. Write scope: "
            + json.dumps(request.write_scope)
            + "\nForbidden write paths: "
            + json.dumps(request.forbidden_globs)
            + "\nScope mode: "
            + ("strict" if request.strict_scope else "advisory")
        )
    config = [
        f"developer_instructions = {json.dumps(developer_instructions, ensure_ascii=False)}",
        'cli_auth_credentials_store = "file"',
        'web_search = "disabled"',
    ]
    if request.model:
        config.append(f"model = {json.dumps(request.model, ensure_ascii=False)}")
    config += [
        "[sandbox_workspace_write]",
        "network_access = false",
        "exclude_tmpdir_env_var = true",
        "exclude_slash_tmp = true",
        f'writable_roots = [{json.dumps(env["TMPDIR"], ensure_ascii=False)}]',
        "[shell_environment_policy]",
        'exclude = ["CODEX_*", "OPENAI_*"]',
        "[features]",
        "apps = false",
        "hooks = false",
    ]
    if request.disable_tools:
        # shell_tool gates registration even where Codex forces unified_exec on.
        config += [
            "shell_tool = false",
            "unified_exec = false",
            "multi_agent = false",
            "multi_agent_v2 = false",
            "view_image = false",
            "sleep_tool = false",
            "goals = false",
            "[tools.experimental_request_user_input]",
            "enabled = false",
        ]
    (state / "config.toml").write_text("\n".join(config) + "\n", encoding="utf-8")
    return env


def _parse_usage(value: object) -> _Usage | None:
    if not isinstance(value, dict):
        return None
    total_in = value.get("input_tokens")
    total_out = value.get("output_tokens")
    cached = value.get("cached_input_tokens", 0)
    reasoning = value.get("reasoning_output_tokens", 0)
    if not (
        isinstance(total_in, int)
        and not isinstance(total_in, bool)
        and isinstance(total_out, int)
        and not isinstance(total_out, bool)
        and isinstance(cached, int)
        and not isinstance(cached, bool)
        and isinstance(reasoning, int)
        and not isinstance(reasoning, bool)
        and 0 <= cached <= total_in
        and 0 <= reasoning <= total_out
    ):
        return None
    # Codex includes cache reads in input; Olympus adds them as a separate bucket.
    return {
        "input_tokens": total_in - cached,
        "output_tokens": total_out,
        "cache_read_tokens": cached,
        "reasoning_tokens": reasoning,
    }


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _WindowsJob:
        """Keep descendants addressable even after the CLI leader exits."""

        def __init__(self, process: subprocess.Popen[bytes]) -> None:
            api = ctypes.WinDLL("kernel32", use_last_error=True)
            api.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
            api.CreateJobObjectW.restype = wintypes.HANDLE
            api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            api.OpenProcess.restype = wintypes.HANDLE
            api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
            api.AssignProcessToJobObject.restype = wintypes.BOOL
            api.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
            api.TerminateJobObject.restype = wintypes.BOOL
            api.CloseHandle.argtypes = (wintypes.HANDLE,)
            api.CloseHandle.restype = wintypes.BOOL
            self.api = api
            self.handle = api.CreateJobObjectW(None, None)
            if not self.handle:
                raise ctypes.WinError(ctypes.get_last_error())
            process_handle = api.OpenProcess(0x0100 | 0x0001, False, process.pid)
            try:
                if not process_handle or not api.AssignProcessToJobObject(
                    self.handle, process_handle
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
            except OSError:
                api.CloseHandle(self.handle)
                raise
            finally:
                if process_handle:
                    api.CloseHandle(process_handle)

        def terminate(self) -> bool:
            return bool(self.api.TerminateJobObject(self.handle, 1))

        def close(self) -> None:
            self.api.CloseHandle(self.handle)


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        if process.poll() is None:
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            with suppress(ProcessLookupError):
                process.kill()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


class _CodexTurn:
    def __init__(
        self, request: DriverTurnRequest, binary: Path, on_event: DriverEvent | None
    ) -> None:
        self.request = request
        self.binary = binary
        self.on_event = on_event
        self.lock = threading.Lock()
        self.process: subprocess.Popen[bytes] | None = None
        if sys.platform == "win32":
            self.job: _WindowsJob | None = None
        self.launched = False
        self.cancelled = False
        self.finished = False
        self.started = False
        self.completed = False
        self.failed = False
        self.blocked_tool: str | None = None
        self.error_message = ""
        self.returncode: int | None = None
        self.final_content = ""
        self.usage: _Usage | None = None
        self.events: list[dict[str, Any]] = []
        self.started_tools: dict[str, float] = {}
        self.finished_tools: set[str] = set()
        self.secrets: set[str] = set()
        self.runtime_auth_path: Path | None = None

    def redact(self, text: str) -> str:
        if self.runtime_auth_path is not None:
            with suppress(OSError):
                self.secrets.update(
                    _auth_secrets(_auth_document(self.runtime_auth_path.read_bytes()))
                )
        for secret in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(secret, "[REDACTED]")
        return text

    @property
    def supports_steer(self) -> bool:
        return False

    def steer(self, guidance: str, *, source: str) -> bool:
        return False

    def cancel(self, *, reason: str) -> None:
        with self.lock:
            if self.finished or self.cancelled:
                return
            self.cancelled = True
            self.trace("agent.cancelled")
            self._terminate_process()

    def _terminate_process(self) -> None:
        if sys.platform == "win32":
            if self.job is not None and self.job.terminate():
                return
        if self.process is not None:
            _kill_tree(self.process)

    def trace(self, event: str, **fields: Any) -> None:
        path = self.request.trace_path
        if path is None:
            return
        with suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")

    def emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, payload)
        except Exception as exc:  # noqa: BLE001 - observers are isolated from the turn
            self.trace("observer.error", kind=kind, error=type(exc).__name__)

    def _command(self) -> list[str]:
        request = self.request
        writable = not (request.read_only or request.disable_tools) and (
            not request.strict_scope or bool(request.write_scope)
        )
        return [
            str(self.binary),
            "--ask-for-approval",
            "never",
            "exec",
            "--json",
            "--ephemeral",
            "--sandbox",
            "workspace-write" if writable else "read-only",
            "--skip-git-repo-check",
            "-",
        ]

    def execute(self, on_handle: Callable[[ActiveTurnHandle], None] | None) -> None:
        if on_handle is not None:
            on_handle(self)
        if self.cancelled:
            return
        # File-backed stdio keeps long prompts out of argv and prevents EOF from
        # depending on descendants closing inherited pipe handles.
        with tempfile.TemporaryDirectory(prefix="olympus-codex-") as tmp, ExitStack() as runtime:
            state = Path(tmp)
            api_key = os.getenv("CODEX_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
            env = _prepare_runtime(self.request, state, api_key)
            self.secrets = runtime.enter_context(
                _isolated_auth(state, api_key, lambda: self.cancelled)
            )
            if not api_key:
                self.runtime_auth_path = state / "auth.json"
            output_path = state / "stdout.jsonl"
            with (
                tempfile.TemporaryFile(dir=state) as prompt,
                tempfile.TemporaryFile(dir=state) as errors,
                output_path.open("wb") as output,
                output_path.open("rb") as reader,
            ):
                prompt.write(self.request.user_prompt.encode("utf-8"))
                prompt.seek(0)
                with self.lock:
                    if self.cancelled:
                        return
                    flags = 0
                    if sys.platform == "win32":
                        flags = subprocess.CREATE_NEW_PROCESS_GROUP
                    try:
                        process = subprocess.Popen(
                            self._command(),
                            cwd=self.request.workspace_path,
                            env=env,
                            stdin=prompt,
                            stdout=output,
                            stderr=errors,
                            start_new_session=sys.platform != "win32",
                            creationflags=flags,
                        )
                    except OSError as exc:
                        raise CodexNotAvailableError(
                            f"Codex launch failed. {_INSTALL_HINT}"
                        ) from exc
                    self.process = process
                    self.launched = True
                    if sys.platform == "win32":
                        with suppress(OSError):
                            self.job = _WindowsJob(process)
                try:
                    pending = b""
                    while True:
                        exited = process.poll() is not None
                        data = reader.read(65536)
                        if data:
                            *records, pending = (pending + data).split(b"\n")
                            for line in records:
                                self._handle_line(line)
                        elif exited:
                            if pending:
                                self._handle_line(pending)
                            break
                        else:
                            time.sleep(0.025)
                finally:
                    with self.lock:
                        if process.poll() is None:
                            self._terminate_process()
                        self.returncode = process.wait()
                        if sys.platform == "win32":
                            if self.job is not None:
                                self.job.terminate()
                                self.job.close()
                                self.job = None
                        self.process = None
                        self.finished = True
                if self.returncode and not self.error_message and self.blocked_tool is None:
                    size = errors.seek(0, os.SEEK_END)
                    errors.seek(max(0, size - 4096))
                    lines = errors.read().decode("utf-8", errors="replace").strip().splitlines()
                    if lines:
                        self.error_message = self.redact(lines[-1])[:300]

    def _handle_line(self, line: bytes) -> None:
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "turn.started":
            self.started = True
        elif kind == "turn.completed":
            if not self.completed:
                self.completed = True
                self.usage = _parse_usage(event.get("usage"))
        elif kind in ("turn.failed", "error"):
            if kind == "turn.failed":
                self.failed = True
            error = event.get("error")
            detail = error.get("message") if isinstance(error, dict) else event.get("message")
            if isinstance(detail, str):
                self.error_message = self.redact(detail)[:300]
        elif kind in ("item.started", "item.updated", "item.completed"):
            item = event.get("item")
            if isinstance(item, dict):
                self._handle_item(item, finished=kind == "item.completed")

    def _handle_item(self, item: dict[str, Any], *, finished: bool) -> None:
        item_type = item.get("type")
        if item_type == "agent_message" and finished and isinstance(item.get("text"), str):
            self.final_content = self.redact(item["text"])
            payload = {"text": self.final_content, "replace": True}
            self.trace("text_delta", **payload)
            self.emit("text_delta", payload)
            return
        item_id = item.get("id")
        tool = _TOOL_NAMES.get(item_type) if isinstance(item_type, str) else None
        if tool is None or not isinstance(item_id, str) or item_id in self.finished_tools:
            return
        if self.request.disable_tools:
            self.failed = True
            if self.blocked_tool is None:
                self.blocked_tool = tool
                with self.lock:
                    self._terminate_process()
            return
        payload = {
            "actor": self.request.actor,
            "task_id": self.request.task_id,
            "step": 1,
            "tool": tool,
        }
        if item_id not in self.started_tools:
            self.started_tools[item_id] = time.monotonic()
            self.emit("agent.tool_started", payload.copy())
        if finished:
            self.finished_tools.add(item_id)
            duration_ms = int((time.monotonic() - self.started_tools.pop(item_id)) * 1000)
            is_error = (
                item.get("status") in ("failed", "declined")
                or bool(item.get("error"))
                or item.get("exit_code") not in (None, 0)
            )
            status = "error" if is_error else "ok"
            payload.update(
                status=status, duration_ms=duration_ms, error_signature=status if is_error else ""
            )
            self.emit("agent.tool_finished", payload.copy())
            receipt_event = {**payload, "is_error": is_error}
            self.trace("tool_end", **receipt_event, arguments={}, output="")
            self.events.append({"kind": "tool_end", **receipt_event})


class CodexDriver:
    """Adapt a Codex exec turn without implementing a separate agent loop."""

    name = "codex"
    records_usage_internally = True

    def __init__(
        self, *, binary: str | None = None, store: RunStore | None = None, run_id: str | None = None
    ) -> None:
        self._binary = binary
        self._store = store
        self._run_id = run_id

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome:
        turn = _CodexTurn(request, _checked_binary(self._binary), on_event)
        store, run_id = self._store, self._run_id
        over_budget = False
        reason = ""
        if store is not None and run_id is not None:
            try:
                store.reserve_llm_call(run_id, actor=request.actor, purpose="codex_turn")
            except ValueError as exc:
                if "budget" not in str(exc).lower():
                    raise
                reason = "budget_exhausted: Codex could not reserve a turn"
        if not reason:
            try:
                # Keep the same deterministic matcher as the orchestrator, including for
                # callers that invoke the Driver directly without going through Stage 2.
                sandbox = SandboxHandle(request.env_root, request.workspace_path, None, False)
                baseline = snapshot_sandbox_state(sandbox)
                try:
                    turn.execute(on_handle)
                except _CodexAuthError as exc:
                    reason = f"codex_error: {exc}"
                if turn.launched and not turn.cancelled:
                    read_only = request.read_only or request.disable_tools
                    gate = run_diff_gate(
                        sandbox,
                        baseline,
                        allowed_write_scope=[] if read_only else request.write_scope,
                        forbidden_globs=request.forbidden_globs,
                        strict_scope=read_only or request.strict_scope,
                    )
                    if gate.rejected:
                        reason = turn.redact(gate.rejection_message())
            finally:
                if store is not None and run_id is not None:
                    if turn.usage is None:
                        ledger = store.settle_llm_call(
                            run_id,
                            actor=request.actor,
                            unknown=turn.launched,
                            cancelled=not turn.launched,
                        )
                    else:
                        ledger = store.settle_llm_call(run_id, actor=request.actor, **turn.usage)
                    policy = store.get_run(run_id)["budget_policy"]
                    over_budget = (
                        policy.max_total_tokens is not None
                        and ledger.total_tokens > policy.max_total_tokens
                    )

        if turn.usage is not None:
            usage_event = {
                "actor": request.actor,
                "task_id": request.task_id,
                "step": 1,
                **turn.usage,
            }
            turn.events.append({"kind": "llm", **usage_event})
            turn.trace("llm", **usage_event)
            turn.emit("llm", usage_event)
        if turn.cancelled:
            reason = "cancelled"
        elif not reason and over_budget:
            reason = "budget_exhausted: Codex exceeded configured token budget"
        elif not reason and (turn.failed or turn.returncode != 0 or not turn.completed):
            if turn.blocked_tool is not None:
                detail = f"unexpected {turn.blocked_tool} tool event while tools are disabled"
            else:
                detail = turn.error_message or (
                    f"no successful terminal event (exit {turn.returncode})"
                )
            reason = f"codex_error: {detail}"
        elif not reason and turn.usage is None:
            reason = "codex_error: terminal token usage missing or invalid"

        receipt = build_turn_receipt(
            turn_id=new_id("turn"), actor=request.actor, task_id=request.task_id, events=turn.events
        )
        if store is not None and run_id is not None:
            try:
                store.append_event(
                    run_id=run_id,
                    stage="orchestrate",
                    event_type="turn.receipt",
                    actor=request.actor,
                    payload=receipt,
                )
            except Exception as exc:  # noqa: BLE001 - preserve the turn outcome
                turn.trace("receipt.persist_error", error=type(exc).__name__)
        turn.emit("receipt", receipt)
        usage = turn.usage
        return TurnOutcome(
            completed=not reason,
            stop_reason=reason or "final_response",
            final_content=turn.final_content if not turn.cancelled else "",
            steps_taken=int(turn.started or turn.completed),
            total_input_tokens=usage["input_tokens"] if usage is not None else 0,
            total_output_tokens=usage["output_tokens"] if usage is not None else 0,
            total_cache_read_tokens=usage["cache_read_tokens"] if usage is not None else 0,
            total_reasoning_tokens=usage["reasoning_tokens"] if usage is not None else 0,
            receipt=receipt,
            driver_name=self.name,
        )
