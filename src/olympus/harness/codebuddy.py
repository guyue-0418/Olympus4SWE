"""AgentDriver adapter for Tencent CodeBuddy CLI (``codebuddy -p`` stream-json).

CodeBuddy runs as an isolated subprocess inside the task workspace. Print mode
with ``--output-format stream-json`` gives structured assistant/tool/result
records; those are normalized onto the ``AgentDriver`` observer seam, per-call
token usage is settled into the run ledger, and cancellation terminates the
process group.

Hermetic turns use a private ``CODEBUDDY_CONFIG_DIR``, ``--strict-mcp-config``,
and ``--setting-sources user`` so ambient user/project MCP servers, hooks, and
memory files cannot leak into the sandbox. ``OLYMPUS_CODEBUDDY_BIN`` overrides
PATH discovery; ``CODEBUDDY_API_KEY`` and ``CODEBUDDY_INTERNET_ENVIRONMENT``
pass through without ever being written to traces.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from olympus.core.contracts import new_id, utc_now
from olympus.core.fingerprint import content_hash
from olympus.core.store import RunStore
from olympus.harness.driver import (
    ActiveTurnHandle,
    DriverEvent,
    DriverTurnRequest,
    TurnOutcome,
)
from olympus.harness.receipt import build_turn_receipt
from olympus.tools.aci import build_sandbox_env

_INSTALL_HINT = (
    "Install CodeBuddy CLI (`npm install -g @tencent-ai/codebuddy-code`) or point "
    "OLYMPUS_CODEBUDDY_BIN at the codebuddy executable."
)
_READ_ONLY_TOOLS = "Read,Grep,Glob"
_HELP_PROBE_TIMEOUT_SECONDS = 10.0
_MAX_STDERR_TRACE_LINES = 50
_SECRET_ENV_RE = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|passwd|credential|authorization|auth)"
)
_REDACT_VALUE_FLAGS = frozenset(
    {
        "--append-system-prompt",
        "--system-prompt",
        "--system-prompt-file",
        "--settings",
        "--mcp-config",
    }
)


class CodeBuddyNotAvailableError(RuntimeError):
    """Raised when the configured CodeBuddy CLI is missing or unusable."""


_BinaryCacheKey = tuple[str, int, int]
_help_cache: dict[_BinaryCacheKey, bool] = {}
_help_cache_lock = threading.Lock()
_availability_cache: dict[_BinaryCacheKey, bool] = {}
_availability_cache_lock = threading.Lock()


def _binary_cache_key(resolved: str) -> _BinaryCacheKey:
    """Bind cached binary probes to the concrete file identity on disk."""
    try:
        st = os.stat(resolved)
        return (resolved, st.st_mtime_ns, st.st_size)
    except OSError:
        return (resolved, -1, -1)


def _collect_redaction_secrets(
    env: Mapping[str, str], extra_secrets: tuple[str, ...] = ()
) -> tuple[str, ...]:
    values: set[str] = {s.strip() for s in extra_secrets if s and s.strip()}
    for key, val in env.items():
        if val and len(val) >= 8 and _SECRET_ENV_RE.search(key):
            values.add(val)
    return tuple(sorted(values, key=len, reverse=True))


def _redact_secrets(text: str, secrets: tuple[str, ...]) -> str:
    if not text or not secrets:
        return text
    redacted = text
    for secret in secrets:
        redacted = redacted.replace(secret, "***")
    return redacted


def _redact_value(value: Any, secrets: tuple[str, ...]) -> Any:
    if not secrets:
        return value
    if isinstance(value, str):
        return _redact_secrets(value, secrets)
    if isinstance(value, dict):
        return {k: _redact_value(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item, secrets) for item in value]
    return value


def _non_negative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _short_target(arguments: Mapping[str, Any]) -> str:
    for key in ("path", "file_path", "filePath", "command", "pattern", "query"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:160]
    return ""


def _tool_result_preview(content: Any) -> str:
    if isinstance(content, str):
        return content[:240]
    if isinstance(content, dict):
        for key in ("text", "content", "output"):
            value = content.get(key)
            if isinstance(value, str) and value:
                return value[:240]
        return ""
    if not isinstance(content, list):
        return ""
    texts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        text = block.get("text")
        if isinstance(text, str) and text:
            texts.append(text)
            continue
        nested = block.get("content")
        if isinstance(nested, str) and nested:
            texts.append(nested)
    return "\n".join(texts)[:240]


def _resolve_binary(binary: str | None) -> str:
    requested = (binary or os.getenv("OLYMPUS_CODEBUDDY_BIN", "") or "codebuddy").strip()
    candidate = Path(requested).expanduser()
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which(requested)
    if resolved is None:
        raise CodeBuddyNotAvailableError(
            f"CodeBuddyDriver requires the CodeBuddy CLI but {requested!r} was not found. "
            + _INSTALL_HINT
        )
    return resolved


def _probe_stream_json_support(binary: str, env: Mapping[str, str]) -> None:
    """Verify ``codebuddy --help`` advertises ``--output-format stream-json``."""
    cache_key = _binary_cache_key(binary)
    with _help_cache_lock:
        if _help_cache.get(cache_key) is True:
            return
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [binary, "--help"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(env),
            start_new_session=True,
        )
        stdout, stderr = proc.communicate(timeout=_HELP_PROBE_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CodeBuddyNotAvailableError(
            f"CodeBuddyDriver could not run {binary!r} --help: {exc}. {_INSTALL_HINT}"
        ) from exc
    finally:
        if proc is not None:
            with suppress(OSError):
                proc.kill()
            with suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=2)
    combined = f"{stdout}\n{stderr}"
    if "--output-format" not in combined or "stream-json" not in combined:
        raise CodeBuddyNotAvailableError(
            f"CodeBuddy CLI at {binary!r} does not advertise stream-json output "
            "(`--output-format stream-json`) in --help; upgrade CodeBuddy so Olympus "
            "can stream events and token usage."
        )
    with _help_cache_lock:
        _help_cache[cache_key] = True


def codebuddy_available(*, binary: str | None = None) -> bool:
    """Return True when the CodeBuddy CLI resolves and passes its cached help probe."""
    requested = (binary or os.getenv("OLYMPUS_CODEBUDDY_BIN", "") or "codebuddy").strip()
    try:
        resolved = _resolve_binary(requested)
    except CodeBuddyNotAvailableError:
        return False
    cache_key = _binary_cache_key(resolved)
    with _availability_cache_lock:
        cached = _availability_cache.get(cache_key)
    if cached is not None:
        return cached
    available = False
    try:
        _probe_stream_json_support(resolved, os.environ)
        available = True
    except CodeBuddyNotAvailableError:
        available = False
    with _availability_cache_lock:
        _availability_cache[cache_key] = available
    return available


def _reset_codebuddy_availability_cache() -> None:
    """Drop cached binary probes (used by tests that swap fake binaries per case)."""
    with _availability_cache_lock:
        _availability_cache.clear()
    with _help_cache_lock:
        _help_cache.clear()


def _read_only_tmp_dir(request: DriverTurnRequest) -> Path | None:
    """Keep temp dirs outside the repository for read-only turns on the repo root."""
    if not request.read_only:
        return None
    ws = request.workspace_path.resolve()
    host = request.env_root.resolve()
    if ws != host and not ws.is_relative_to(host):
        return None
    safe_actor = "".join(c if c.isalnum() or c in "-_" else "-" for c in request.actor) or "stage"
    if request.trace_path is not None:
        trace_parent = request.trace_path.resolve().parent
        if not trace_parent.is_relative_to(ws):
            return trace_parent / ".codebuddy_tmp" / safe_actor
    digest = hashlib.sha256(str(ws).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / "olympus-codebuddy-readonly-tmp" / f"{digest}-{safe_actor}"


def _codebuddy_secrets(env: Mapping[str, str]) -> tuple[str, ...]:
    values: list[str] = []
    for key in ("CODEBUDDY_API_KEY", "CODEBUDDY_AUTH_TOKEN"):
        value = (env.get(key) or "").strip()
        if value:
            values.append(value)
    for line in (env.get("CODEBUDDY_CUSTOM_HEADERS") or "").splitlines():
        _, separator, value = line.partition(":")
        if separator and value.strip():
            values.append(value.strip())
    return tuple(values)


def _prepare_codebuddy_runtime(
    request: DriverTurnRequest,
) -> tuple[dict[str, str], Path | None, bool, tuple[str, ...]]:
    """Build isolated env, private config dir, ownership flag, and redaction secrets."""
    env = build_sandbox_env(
        request.workspace_path,
        host_root=request.env_root,
        tmp_dir=_read_only_tmp_dir(request),
    )
    env["PWD"] = str(request.workspace_path.resolve())
    env.pop("OLDPWD", None)
    env["CODEBUDDY_DISABLE_BACKGROUND_TASKS"] = "1"

    is_native = request.isolation_profile == "native"
    config_dir: Path | None = None
    owns_config_dir = False
    if request.session_dir is not None:
        request.session_dir.mkdir(parents=True, exist_ok=True)
        config_dir = request.session_dir / "codebuddy_config"
        config_dir.mkdir(mode=0o700, exist_ok=True)
    elif not is_native:
        config_dir = Path(tempfile.mkdtemp(prefix="olympus-codebuddy-cfg-"))
        os.chmod(config_dir, 0o700)
        owns_config_dir = True
    if config_dir is not None:
        env["CODEBUDDY_CONFIG_DIR"] = str(config_dir)
        env["CODEBUDDY_CODE_DEBUG_LOGS_DIR"] = str(config_dir / "logs")

    if not is_native:
        env["CODEBUDDY_DISABLE_PARENT_MEMORY"] = "1"
        env["CODEBUDDY_DISABLE_AUTO_MEMORY"] = "1"
        env["CODEBUDDY_MEMORY_ENABLED"] = "0"
        env["CODEBUDDY_SKIP_BUILTIN_MARKETPLACE"] = "1"
        env["CODEBUDDY_DISABLE_HOT_RELOAD"] = "1"
        env["CODEBUDDY_PLUGIN_DIRS"] = ""
        env.pop("CODEBUDDY_ENV_FILE", None)
        env.pop("CODEBUDDY_CODE_SHELL_PREFIX", None)

    secrets = _collect_redaction_secrets(env, _codebuddy_secrets(env))
    return env, config_dir, owns_config_dir, secrets


def _safe_argv(command: list[str]) -> list[str]:
    """Redact prompts and settings blobs so on-disk traces stay compact."""
    safe: list[str] = []
    redact_next = False
    after_separator = False
    for index, argument in enumerate(command):
        if index == 0:
            continue
        if after_separator:
            safe.append(f"<prompt: {len(argument)} chars>")
            after_separator = False
        elif redact_next:
            safe.append(f"<{len(argument)} chars>")
            redact_next = False
        elif argument in _REDACT_VALUE_FLAGS:
            safe.append(argument)
            redact_next = True
        elif argument == "--":
            safe.append(argument)
            after_separator = True
        else:
            safe.append(argument)
    return safe


class _TraceWriter:
    """Append-only JSONL trace guarded across stdout/stderr/cancel threads."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._handle: Any = None
        self._secrets: tuple[str, ...] = ()

    def set_secrets(self, secrets: tuple[str, ...]) -> None:
        with self._lock:
            self._secrets = secrets

    def append(self, entry: dict[str, Any]) -> None:
        if self._path is None:
            return
        with self._lock:
            safe_entry = _redact_value(entry, self._secrets)
            record = {"timestamp": utc_now().isoformat(), **safe_entry}
            if self._handle is None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self._path.open("a", encoding="utf-8")
            self._handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            self._handle.flush()

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                with suppress(Exception):
                    self._handle.close()
                self._handle = None


_PendingTool = tuple[int, float, dict[str, Any], str]


class _CodeBuddyTurn:
    """Single-turn lifecycle coordinator implementing ``ActiveTurnHandle``."""

    def __init__(
        self,
        *,
        request: DriverTurnRequest,
        binary: str,
        store: RunStore | None,
        run_id: str | None,
        context_window: int | None,
        cancel_grace_seconds: float,
        term_grace_seconds: float,
        on_event: DriverEvent | None,
    ) -> None:
        self._request = request
        self._binary = binary
        self._store = store
        self._run_id = run_id
        self._context_window = context_window
        self._cancel_grace_seconds = cancel_grace_seconds
        self._term_grace_seconds = term_grace_seconds
        self._emit_callback = on_event

        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._trace = _TraceWriter(request.trace_path)
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._config_dir: Path | None = None
        self._owns_config_dir = False
        self._captured_session_id = False
        self._redaction_secrets: tuple[str, ...] = ()

        self._cancel_requested = False
        self._max_steps_exceeded = False
        self._budget_exhausted_reason = ""
        self._last_error_message = ""
        self._last_stderr_line = ""
        self._returncode: int | None = None
        self._result_seen = False
        self._result_is_error = False
        self._result_subtype = ""

        self._steps = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cache_read_tokens = 0
        self._total_cache_write_tokens = 0
        self._total_reasoning_tokens = 0
        self._final_content = ""
        self._pending_tools: dict[str, _PendingTool] = {}
        self._receipt_events: list[dict[str, Any]] = []

    @property
    def supports_steer(self) -> bool:
        return False

    def steer(self, guidance: str, *, source: str) -> bool:
        return False

    def cancel(self, *, reason: str) -> None:
        with self._lock:
            if self._cancel_requested:
                return
            self._cancel_requested = True
            self._trace.append({"event": "agent.cancelled", "reason": reason})
        if self._closed.is_set():
            return
        self._signal_group(hard=False)
        if threading.current_thread() is self._reader:
            threading.Thread(
                target=self._escalate_cancel,
                name="codebuddy-cancel-escalation",
                daemon=True,
            ).start()
            return
        self._escalate_cancel()

    def execute(self, on_handle: Callable[[ActiveTurnHandle], None] | None = None) -> TurnOutcome:
        try:
            self._spawn()
            reader = threading.Thread(
                target=self._pump_stdout, name="codebuddy-stdout", daemon=True
            )
            stderr_reader = threading.Thread(
                target=self._pump_stderr, name="codebuddy-stderr", daemon=True
            )
            self._reader = reader
            self._stderr_reader = stderr_reader
            reader.start()
            stderr_reader.start()
            if on_handle is not None:
                on_handle(self)
            self._await_stdout_close()
        finally:
            self._reap()
            self._trace.close()

        receipt = build_turn_receipt(
            turn_id=new_id("turn"),
            actor=self._request.actor,
            task_id=self._request.task_id,
            events=self._receipt_events,
        )
        completed, stop_reason, final_content = self._classify_outcome()
        self._persist_receipt(receipt)
        self._emit("receipt", receipt)
        return TurnOutcome(
            completed=completed,
            stop_reason=stop_reason,
            final_content=final_content,
            steps_taken=self._steps,
            total_input_tokens=self._total_input_tokens,
            total_output_tokens=self._total_output_tokens,
            total_cache_read_tokens=self._total_cache_read_tokens,
            total_cache_write_tokens=self._total_cache_write_tokens,
            total_reasoning_tokens=self._total_reasoning_tokens,
            receipt=receipt,
            driver_name="codebuddy",
            native_session_persisted=bool(
                self._request.session_dir is not None and self._captured_session_id
            ),
        )

    def _spawn(self) -> None:
        env, config_dir, owns_config_dir, secrets = _prepare_codebuddy_runtime(self._request)
        self._config_dir = config_dir
        self._owns_config_dir = owns_config_dir
        self._redaction_secrets = secrets
        self._trace.set_secrets(secrets)
        command = self._build_command()
        self._trace.append({"event": "codebuddy.spawn", "argv": _safe_argv(command)})
        try:
            self._process = subprocess.Popen(
                command,
                cwd=self._request.workspace_path,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise CodeBuddyNotAvailableError(
                f"CodeBuddyDriver could not launch {self._binary!r}: {exc}. {_INSTALL_HINT}"
            ) from exc

    def _build_command(self) -> list[str]:
        request = self._request
        command = [
            self._binary,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "bypassPermissions",
        ]
        if request.isolation_profile != "native":
            command += ["--strict-mcp-config", "--setting-sources", "user"]
        if request.session_dir is None:
            command.append("--no-session-persistence")
        else:
            saved_id = self._saved_session_id()
            if saved_id:
                command += ["--resume", saved_id]
            elif request.session_id and request.session_id.strip():
                command += ["--resume", request.session_id.strip()]
        if request.model and request.model.strip():
            command += ["--model", request.model.strip()]
        effective_window = (
            request.context_window if request.context_window is not None else self._context_window
        )
        if effective_window is not None:
            command += ["--context-window", str(effective_window)]
        if request.system_prompt.strip():
            command += ["--append-system-prompt", request.system_prompt]
        if request.disable_tools:
            command += ["--tools", ""]
        elif request.read_only:
            command += ["--tools", _READ_ONLY_TOOLS]
        command += ["--", request.user_prompt]
        return command

    def _saved_session_id(self) -> str:
        if self._request.session_dir is None:
            return ""
        path = self._request.session_dir / "session_id.txt"
        if not path.is_file():
            return ""
        with suppress(OSError):
            return path.read_text(encoding="utf-8").strip()
        return ""

    def _await_stdout_close(self) -> None:
        proc = self._process
        if proc is None:
            return
        while not self._closed.wait(0.05):
            if proc.poll() is not None:
                if self._closed.wait(0.5):
                    break
                self._signal_group(hard=True)
                self._closed.wait(2.0)
                break

    def _escalate_cancel(self) -> None:
        if self._closed.wait(self._term_grace_seconds):
            return
        self._signal_group(hard=True)
        self._closed.wait(self._cancel_grace_seconds)

    def _signal_group(self, *, hard: bool) -> None:
        proc = self._process
        if proc is None:
            return
        if os.name == "nt":
            # Windows has no process-group signal; kill the full tree directly.
            with suppress(OSError):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            return
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if hard else signal.SIGTERM
        killpg = getattr(os, "killpg", None)
        if killpg is not None:
            try:
                killpg(proc.pid, sig)
                return
            except (ProcessLookupError, PermissionError):
                pass
        with suppress(ProcessLookupError, PermissionError):
            proc.send_signal(sig)

    def _reap(self) -> None:
        try:
            proc = self._process
            if proc is not None:
                if proc.poll() is None:
                    self._signal_group(hard=False)
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=self._term_grace_seconds)
                if proc.poll() is None:
                    self._signal_group(hard=True)
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=self._cancel_grace_seconds)
                self._signal_group(hard=True)
                self._returncode = proc.poll()
                if self._reader is not None:
                    self._reader.join(timeout=5.0)
                if self._stderr_reader is not None:
                    self._stderr_reader.join(timeout=2.0)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        with suppress(OSError):
                            stream.close()
        finally:
            if self._config_dir is not None and self._owns_config_dir:
                with suppress(OSError):
                    shutil.rmtree(self._config_dir, ignore_errors=True)
            self._config_dir = None

    def _pump_stderr(self) -> None:
        proc = self._process
        if proc is None or proc.stderr is None:
            return
        traced_lines = 0
        for raw_line in proc.stderr:
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            redacted = _redact_secrets(text, self._redaction_secrets)[:300]
            with self._lock:
                self._last_stderr_line = redacted
            if traced_lines < _MAX_STDERR_TRACE_LINES:
                self._trace.append({"event": "codebuddy.stderr", "line": redacted})
                traced_lines += 1

    def _pump_stdout(self) -> None:
        try:
            proc = self._process
            if proc is None or proc.stdout is None:
                return
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    self._trace.append(
                        {
                            "event": "codebuddy.non_json_stdout",
                            "line": _redact_secrets(line, self._redaction_secrets)[:240],
                        }
                    )
                    continue
                if isinstance(record, dict):
                    self._handle_record(record)
        finally:
            self._closed.set()

    def _handle_record(self, record: dict[str, Any]) -> None:
        with self._lock:
            stopped = (
                self._cancel_requested
                or bool(self._budget_exhausted_reason)
                or self._max_steps_exceeded
            )
        if stopped:
            return
        self._capture_session_id(record)
        record_type = str(record.get("type") or "")
        if record_type == "assistant":
            self._on_assistant(record)
        elif record_type == "user":
            self._on_user(record)
        elif record_type == "result":
            self._on_result(record)
        elif record_type == "system":
            self._on_system(record)
        elif record_type == "error":
            self._on_error_record(record)

    def _capture_session_id(self, record: Mapping[str, Any]) -> None:
        if self._captured_session_id or self._request.session_dir is None:
            return
        raw_sid = record.get("session_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            return
        self._captured_session_id = True
        with suppress(OSError):
            (self._request.session_dir / "session_id.txt").write_text(
                raw_sid.strip() + "\n", encoding="utf-8"
            )

    def _on_system(self, record: dict[str, Any]) -> None:
        subtype = str(record.get("subtype") or "")
        if subtype == "init":
            self._trace.append(
                {
                    "event": "codebuddy.init",
                    "model": str(record.get("model") or ""),
                    "permission_mode": str(record.get("permissionMode") or ""),
                }
            )
            return
        if "error" not in subtype.lower():
            return
        detail = _redact_secrets(
            str(record.get("error") or record.get("message") or ""),
            self._redaction_secrets,
        )[:300]
        if detail:
            with self._lock:
                self._last_error_message = detail
        self._trace.append({"event": "codebuddy.system_error", "subtype": subtype, "error": detail})

    def _on_error_record(self, record: dict[str, Any]) -> None:
        raw_error = record.get("error")
        if isinstance(raw_error, dict):
            detail = str(raw_error.get("message") or raw_error.get("type") or "").strip()
        else:
            detail = str(raw_error or "").strip()
        redacted = _redact_secrets(detail, self._redaction_secrets)[:300]
        with self._lock:
            self._last_error_message = redacted
        self._trace.append({"event": "codebuddy.error", "error": redacted})

    def _on_assistant(self, record: dict[str, Any]) -> None:
        message = record.get("message")
        if not isinstance(message, dict):
            return
        raw_content = message.get("content")
        blocks: list[dict[str, Any]] = []
        text_parts: list[str] = []
        if isinstance(raw_content, str):
            text_parts.append(raw_content)
        elif isinstance(raw_content, list):
            for block in raw_content:
                if not isinstance(block, dict):
                    continue
                blocks.append(block)
                if block.get("type") == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
        text = "\n".join(text_parts)

        usage = message.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        input_tokens = _non_negative_int(usage.get("input_tokens"))
        output_tokens = _non_negative_int(usage.get("output_tokens"))
        cache_read_tokens = _non_negative_int(usage.get("cache_read_input_tokens"))
        cache_write_tokens = _non_negative_int(usage.get("cache_creation_input_tokens"))
        reasoning_tokens = _non_negative_int(usage.get("reasoning_tokens"))

        with self._lock:
            self._steps += 1
            step = self._steps
            self._total_input_tokens += input_tokens
            self._total_output_tokens += output_tokens
            self._total_cache_read_tokens += cache_read_tokens
            self._total_cache_write_tokens += cache_write_tokens
            self._total_reasoning_tokens += reasoning_tokens
            if text:
                self._final_content = text

        if text:
            self._trace.append({"event": "text_delta", "text": text})
            self._emit("text_delta", {"text": text, "replace": True})

        for block in blocks:
            if block.get("type") == "tool_use":
                self._on_tool_start(block, step)

        llm_payload = {
            "actor": self._request.actor,
            "task_id": self._request.task_id,
            "step": step,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
        }
        self._trace.append(
            {
                "event": "llm",
                "step": step,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
                "reasoning_tokens": reasoning_tokens,
            }
        )
        self._receipt_events.append({"kind": "llm", **llm_payload})
        over_budget = self._settle_usage(
            step,
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_write_tokens,
            reasoning_tokens,
        )
        self._emit("llm", llm_payload)

        if over_budget:
            with self._lock:
                self._budget_exhausted_reason = (
                    "budget_exhausted: CodeBuddy exceeded configured budget"
                )
            self.cancel(reason="budget_exhausted")
            return

        has_tool_calls = any(block.get("type") == "tool_use" for block in blocks)
        max_steps = self._request.max_steps
        if max_steps is not None and (
            (step >= max_steps and has_tool_calls)
            or (
                step > max_steps
                and not (step == max_steps + 1 and not has_tool_calls and bool(text.strip()))
            )
        ):
            with self._lock:
                self._max_steps_exceeded = True
            self.cancel(reason="max_steps_exceeded")

    def _on_tool_start(self, block: Mapping[str, Any], step: int) -> None:
        call_id = str(block.get("id") or "")
        tool = str(block.get("name") or "unknown")
        raw_arguments = block.get("input")
        arguments: dict[str, Any] = raw_arguments if isinstance(raw_arguments, dict) else {}
        with self._lock:
            if call_id and call_id in self._pending_tools:
                return
            if call_id:
                self._pending_tools[call_id] = (
                    step,
                    time.monotonic(),
                    arguments,
                    tool,
                )
        self._trace.append(
            {
                "event": "tool_call",
                "step": step,
                "tool": tool,
                "target": _short_target(arguments),
                "status": "ok",
            }
        )
        self._emit(
            "agent.tool_started",
            {
                "actor": self._request.actor,
                "task_id": self._request.task_id,
                "step": step,
                "tool": tool,
            },
        )

    def _on_user(self, record: dict[str, Any]) -> None:
        message = record.get("message")
        if not isinstance(message, dict):
            return
        content = message.get("content")
        if not isinstance(content, list):
            return
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                self._on_tool_result(block)

    def _on_tool_result(self, block: Mapping[str, Any]) -> None:
        call_id = str(block.get("tool_use_id") or block.get("toolUseId") or "")
        with self._lock:
            step, started, arguments, tool = self._pending_tools.pop(
                call_id, (self._steps or 1, time.monotonic(), {}, "unknown")
            )
        duration_ms = max(0, int((time.monotonic() - started) * 1000))
        is_error = bool(block.get("is_error") or block.get("isError"))
        raw_output = _tool_result_preview(block.get("content"))
        if is_error and not raw_output:
            raw_output = str(block.get("error") or "")
        output_preview = _redact_secrets(raw_output, self._redaction_secrets)[:240]
        is_permission_denied = is_error and output_preview.lower().startswith("permission denied")
        error_signature = content_hash({"tool": tool, "output": output_preview}) if is_error else ""
        self._trace.append(
            {
                "event": "tool_end",
                "step": step,
                "tool": tool,
                "target": _short_target(arguments),
                "arguments": arguments,
                "status": "error" if is_error else "ok",
                "is_error": is_error,
                "duration_ms": duration_ms,
                "output": output_preview,
            }
        )
        if is_permission_denied:
            self._receipt_events.append({"kind": "pre_tool_blocked", "tool": tool})
        else:
            self._receipt_events.append(
                {
                    "kind": "tool_end",
                    "tool": tool,
                    "is_error": is_error,
                    "duration_ms": duration_ms,
                }
            )
        self._emit(
            "agent.tool_finished",
            {
                "actor": self._request.actor,
                "task_id": self._request.task_id,
                "step": step,
                "tool": tool,
                "status": "error" if is_error else "ok",
                "is_error": is_error,
                "duration_ms": duration_ms,
                "error_signature": error_signature,
            },
        )

    def _on_result(self, record: dict[str, Any]) -> None:
        subtype = str(record.get("subtype") or "")
        is_error = bool(record.get("is_error")) or subtype.startswith("error")
        with self._lock:
            self._result_seen = True
            self._result_subtype = subtype
            self._result_is_error = is_error
        if is_error:
            detail = ""
            errors = record.get("errors")
            if isinstance(errors, list) and errors:
                detail = str(errors[0])
            elif isinstance(record.get("result"), str):
                detail = str(record["result"])
            elif record.get("error") is not None:
                detail = str(record["error"])
            redacted = _redact_secrets(detail, self._redaction_secrets)[:300]
            with self._lock:
                self._last_error_message = redacted
            self._trace.append(
                {
                    "event": "codebuddy.result_error",
                    "subtype": subtype,
                    "error": redacted,
                }
            )
            return
        result_text = record.get("result")
        if isinstance(result_text, str) and result_text.strip():
            with self._lock:
                self._final_content = result_text

    def _settle_usage(
        self,
        step: int,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int,
        reasoning_tokens: int,
    ) -> bool:
        if self._store is None or self._run_id is None:
            return False
        try:
            return self._store.record_external_llm_usage(
                self._run_id,
                actor=self._request.actor,
                purpose=f"codebuddy_step_{step}",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                reasoning_tokens=reasoning_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - usage accounting must not kill the turn
            self._trace.append(
                {"event": "usage.settle_error", "step": step, "error": str(exc)[:300]}
            )
            return False

    def _codebuddy_error_reason(self, detail: str = "") -> str:
        clean = (detail or self._last_error_message or self._last_stderr_line).strip()
        return f"codebuddy_error: {clean}" if clean else "codebuddy_error"

    def _classify_outcome(self) -> tuple[bool, str, str]:
        if self._budget_exhausted_reason:
            return False, self._budget_exhausted_reason, ""
        if self._max_steps_exceeded:
            return False, "max_steps_exceeded", self._final_content
        if self._cancel_requested:
            return False, "cancelled", ""
        if self._result_subtype == "error_max_turns":
            return False, "max_steps_exceeded", self._final_content
        if self._result_seen and self._result_is_error:
            return False, self._codebuddy_error_reason(), ""
        if self._returncode not in (0, None):
            return False, self._codebuddy_error_reason(), ""
        if not self._result_seen:
            return False, self._codebuddy_error_reason("missing result event"), ""
        if self._steps == 0:
            return False, self._codebuddy_error_reason("no assistant messages"), ""
        return True, "final_response", self._final_content

    def _persist_receipt(self, receipt: dict[str, Any]) -> None:
        if self._store is None or self._run_id is None:
            return
        try:
            self._store.append_event(
                run_id=self._run_id,
                stage="orchestrate",
                event_type="turn.receipt",
                actor=self._request.actor,
                payload=receipt,
            )
        except Exception as exc:  # noqa: BLE001 - receipt persistence must not fail a turn
            self._trace.append({"event": "receipt.persist_error", "error": str(exc)[:300]})

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._emit_callback is None:
            return
        try:
            self._emit_callback(kind, payload)
        except Exception as exc:  # noqa: BLE001 - observers must never abort a harness turn
            self._trace.append({"event": "observer.error", "kind": kind, "error": str(exc)[:300]})


class CodeBuddyDriver:
    """Run one CodeBuddy turn inside the task workspace behind the ``AgentDriver`` seam."""

    name = "codebuddy"
    records_usage_internally = True

    def __init__(
        self,
        *,
        binary: str | None = None,
        store: RunStore | None = None,
        run_id: str | None = None,
        context_window: int | None = None,
        cancel_grace_seconds: float = 3.0,
        term_grace_seconds: float = 2.0,
    ) -> None:
        self._binary = _resolve_binary(binary)
        self._store = store
        self._run_id = run_id
        self._context_window = context_window
        self._cancel_grace_seconds = cancel_grace_seconds
        self._term_grace_seconds = term_grace_seconds

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome:
        probe_env = build_sandbox_env(
            request.workspace_path,
            host_root=request.env_root,
            tmp_dir=_read_only_tmp_dir(request),
        )
        _probe_stream_json_support(self._binary, probe_env)
        turn = _CodeBuddyTurn(
            request=request,
            binary=self._binary,
            store=self._store,
            run_id=self._run_id,
            context_window=self._context_window,
            cancel_grace_seconds=self._cancel_grace_seconds,
            term_grace_seconds=self._term_grace_seconds,
            on_event=on_event,
        )
        return turn.execute(on_handle=on_handle)
