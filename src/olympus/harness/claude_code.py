"""AgentDriver adapter for the Claude Code CLI (``claude -p --output-format stream-json``).

Claude Code runs as an isolated subprocess inside the task workspace in bare,
non-interactive print mode. Stdout NDJSON is pumped on a dedicated reader
thread; ``assistant`` / ``user`` / ``result`` messages are normalized onto the
``AgentDriver`` observer seam, token usage from each ``result`` is settled into
the run ledger, and cancellation terminates the process group.

Scope enforcement follows the repo's two-layer pattern: Claude's native
permission surface (``--allowedTools`` auto-approval plus settings rules)
encourages staying inside ``write_scope``, while Olympus' deterministic
``DiffGate`` remains the authoritative post-turn boundary check. Read-only
turns deny every mutating tool natively; structured planning turns additionally
disable tools via ``--max-turns 1``.

Session continuity maps ``DriverTurnRequest.session_dir/session_id`` onto
``--resume`` with a per-turn session id captured from the stream (or supplied
by the caller), mirroring the OpenCode driver's persistence contract.
"""

from __future__ import annotations

import hashlib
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
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path, PurePosixPath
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
from olympus.providers.base import LLMProvider
from olympus.tools.aci import WorkspacePolicy, build_sandbox_env

_INSTALL_HINT = (
    "Install Claude Code (https://code.claude.com/docs/en/quickstart) or point "
    "OLYMPUS_CLAUDE_CODE_BIN at the claude executable."
)
_HELP_PROBE_TIMEOUT_SECONDS = 10.0
_MAX_STDERR_TRACE_LINES = 50
_SESSION_ID_RE = re.compile(
    r"^[0-9a-fA-F][0-9a-fA-F-]{30,42}$|^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]-){3}[0-9a-fA-F]+$"
)
_SECRET_ENV_RE = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|passwd|credential|authorization|auth)"
)
_MAIN_CHAIN_TOOLS = frozenset({"Bash", "Read", "Edit", "Write", "Glob", "Grep"})
_READ_TOOLS = ("Read", "Glob", "Grep")

CLAUDE_ALLOWED_TOOLS = tuple(sorted(_MAIN_CHAIN_TOOLS))


def _matches_tool_rule(rule: str, tool_name: str, rel_target: str) -> bool:
    """Match a Claude permission rule body (``Edit(src/**)``-style) against a concrete write."""
    if not rule or rule == "*":
        return True
    if any(ch in rule for ch in ("*", "?", "[")):
        import fnmatch

        return fnmatch.fnmatchcase(rel_target, rule)
    normalized = rule.rstrip("/")
    if normalized in ("", "."):
        return True
    return rel_target == normalized or rel_target.startswith(f"{normalized}/")


class ClaudeCodeNotAvailableError(RuntimeError):
    """Raised when the configured Claude Code CLI is missing or unusable."""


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


def _candidate_binaries(binary: str | None) -> list[str]:
    if binary is not None and binary.strip():
        return [binary.strip()]
    override = os.getenv("OLYMPUS_CLAUDE_CODE_BIN", "").strip()
    if override:
        return [override]
    return ["claude", "claude-code"]


def _resolve_binary(binary: str | None) -> str:
    for requested in _candidate_binaries(binary):
        if "/" in requested or os.path.sep in requested:
            candidate = Path(requested.replace("/", os.path.sep)).expanduser()
            if candidate.is_file():
                return str(candidate.resolve())
            continue
        resolved = shutil.which(requested)
        if resolved is not None:
            return resolved
    tried = ", ".join(repr(name) for name in _candidate_binaries(binary))
    raise ClaudeCodeNotAvailableError(
        f"ClaudeCodeDriver requires the Claude Code CLI but none of [{tried}] was found. "
        + _INSTALL_HINT
    )


def _probe_stream_json_support(binary: str, env: Mapping[str, str]) -> None:
    """Verify ``claude --help`` advertises ``stream-json`` output support."""
    cache_key = _binary_cache_key(binary)
    with _help_cache_lock:
        if _help_cache.get(cache_key) is True:
            return
    proc: subprocess.Popen[str] | None = None
    try:
        probe_env = dict(env)
        if _IS_WINDOWS:
            # Windows cannot exec extension-less shebang scripts; route through Python.
            probe_env["PYTHONUTF8"] = "1"
            if not os.path.splitext(binary)[1]:
                command = [sys.executable, binary, "--help"]
            else:
                command = [binary, "--help"]
        else:
            probe_env.setdefault("PYTHONUTF8", "1")
            command = [binary, "--help"]
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=probe_env,
            start_new_session=True,
        )
        stdout, stderr = proc.communicate(timeout=_HELP_PROBE_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ClaudeCodeNotAvailableError(
            f"ClaudeCodeDriver could not run {binary!r} --help: {exc}. {_INSTALL_HINT}"
        ) from exc
    finally:
        if proc is not None:
            with suppress(ProcessLookupError, PermissionError, OSError):
                _signal_group(proc, _FORCE_KILL)
            with suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=2)
    combined = f"{stdout}\n{stderr}".lower()
    if "stream-json" not in combined:
        raise ClaudeCodeNotAvailableError(
            f"Claude Code CLI at {binary!r} does not advertise ``stream-json`` output "
            "in ``claude --help``; upgrade Claude Code so Olympus can stream events "
            "and token usage."
        )
    with _help_cache_lock:
        _help_cache[cache_key] = True


def claude_code_available(*, binary: str | None = None) -> bool:
    """Return True when the Claude Code CLI resolves and passes its cached help probe."""
    try:
        resolved = _resolve_binary(binary)
    except ClaudeCodeNotAvailableError:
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
    except ClaudeCodeNotAvailableError:
        available = False
    with _availability_cache_lock:
        _availability_cache[cache_key] = available
    return available


def _reset_claude_code_availability_cache() -> None:
    """Drop cached binary probes (used by tests that swap fake binaries per case)."""
    with _availability_cache_lock:
        _availability_cache.clear()
    with _help_cache_lock:
        _help_cache.clear()


def _collect_redaction_secrets(env: Mapping[str, str]) -> tuple[str, ...]:
    values: set[str] = set()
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
    for key in ("file_path", "path", "pattern", "command", "query"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:160]
    return ""


def _is_safe_session_id(value: str) -> bool:
    cleaned = value.strip()
    return bool(cleaned) and bool(_SESSION_ID_RE.fullmatch(cleaned)) and len(cleaned) <= 64


def _normalize_scope_pattern(raw: str) -> str:
    pattern = raw.strip().replace("\\", "/")
    while pattern.startswith("./"):
        pattern = pattern[2:]
    return pattern.rstrip("/")


def _matches_scope_entry(path: str, raw_pattern: str) -> bool:
    """Match a concrete workspace-relative path against one Olympus scope entry."""
    pattern = _normalize_scope_pattern(raw_pattern)
    if not pattern or pattern == ".":
        return True
    if any(ch in pattern for ch in ("*", "?", "[")):
        import fnmatch

        if fnmatch.fnmatchcase(path, pattern):
            return True
        if "**/" in pattern:
            return fnmatch.fnmatchcase(path, pattern.replace("**/", ""))
        return False
    return path == pattern or path.startswith(f"{pattern}/")


def _scope_rule(pattern: str, *, root: Path) -> str | None:
    """Translate one Olympus write_scope entry into a Claude permission rule body.

    Claude Code matches rules against absolute paths (``//``-prefixed patterns are
    treated as rooted at the workspace), so emitted bodies keep that form.
    """
    normalized = _normalize_scope_pattern(pattern)
    if not normalized or normalized == ".":
        return "**"
    if ".." in PurePosixPath(normalized).parts:
        return None
    if PurePosixPath(normalized).is_absolute():
        try:
            rel = Path(normalized.replace("/", os.path.sep)).resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            return None
        return f"//{rel}/**"
    if any(ch in normalized for ch in ("*", "?")):
        return f"//{normalized}"
    return f"//{normalized}/**"


def _native_write_rules(request: DriverTurnRequest) -> tuple[list[str], list[str]]:
    """Return ``(allow_rules, deny_rules)`` translated from Olympus scope flags."""
    root = request.workspace_path.resolve()
    allow_rules: list[str] = []
    if request.strict_scope:
        for pattern in request.write_scope:
            rule = _scope_rule(pattern, root=root)
            if rule is not None:
                allow_rules.append(rule)
    deny_rules: list[str] = []
    for pattern in request.forbidden_globs:
        rule = _scope_rule(pattern, root=root)
        if rule is not None:
            deny_rules.append(rule)
    return allow_rules, deny_rules


def _build_permission_settings(request: DriverTurnRequest) -> dict[str, Any]:
    """Translate scope flags into Claude Code native permission rules (best effort)."""
    if request.disable_tools or request.read_only:
        return {"permissions": {"deny": ["Edit", "Write", "NotebookEdit", "Bash"]}}
    allow_rules, deny_rules = _native_write_rules(request)
    permissions: dict[str, Any] = {}
    if request.strict_scope and allow_rules:
        permissions["allow"] = [f"Edit({rule})" for rule in allow_rules] + [
            f"Write({rule})" for rule in allow_rules
        ]
    if deny_rules:
        permissions["deny"] = [f"Edit({rule})" for rule in deny_rules] + [
            f"Write({rule})" for rule in deny_rules
        ]
    return {"permissions": permissions} if permissions else {}


def _allowed_tools_for(request: DriverTurnRequest) -> tuple[str, ...]:
    if request.disable_tools:
        return ()
    if request.read_only:
        return _READ_TOOLS
    return CLAUDE_ALLOWED_TOOLS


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
            return trace_parent / ".claude_code_tmp" / safe_actor
    digest = hashlib.sha256(str(ws).encode("utf-8")).hexdigest()[:12]
    return (
        Path(tempfile.gettempdir())
        / "olympus-claude-code-readonly-tmp"
        / f"{digest}-{safe_actor}"
    )


def _prepare_runtime(
    request: DriverTurnRequest,
) -> tuple[dict[str, str], Path, tuple[str, ...]]:
    """Build the isolated environment, ephemeral config home, and redaction secrets."""
    env = build_sandbox_env(
        request.workspace_path,
        host_root=request.env_root,
        tmp_dir=_read_only_tmp_dir(request),
    )
    resolved_workspace = str(request.workspace_path.resolve())
    env["PWD"] = resolved_workspace
    env.pop("OLDPWD", None)
    if request.session_dir is not None:
        config_home = request.session_dir / "claude-config"
        config_home.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            os.chmod(config_home, 0o700)
    else:
        config_home = Path(tempfile.mkdtemp(prefix="olympus-claude-code-state-"))
        os.chmod(config_home, 0o700)
    env["CLAUDE_CONFIG_DIR"] = str(config_home)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["DISABLE_AUTOUPDATER"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    env.setdefault("IS_SANDBOX", "1")
    redaction_secrets = _collect_redaction_secrets(env)
    return env, config_home, redaction_secrets


def _safe_argv(command: list[str]) -> list[str]:
    """Redact the prompt argument so traces stay introspectable and compact."""
    safe: list[str] = []
    after_print_flag = False
    for index, argument in enumerate(command):
        if index == 0:
            continue
        if after_print_flag:
            safe.append(f"<prompt: {len(argument)} chars>")
            after_print_flag = False
        elif argument == "--":
            safe.append(argument)
            after_print_flag = True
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


_IS_WINDOWS = os.name == "nt"

# Windows has no SIGKILL; the force-kill tier maps onto TerminateProcess (taskkill /T).
if _IS_WINDOWS:
    _FORCE_KILL: signal.Signals = signal.CTRL_BREAK_EVENT  # type: ignore[attr-defined,unused-ignore]
else:
    _FORCE_KILL = signal.SIGKILL  # type: ignore[attr-defined,unused-ignore]


def _terminate_tree(proc: subprocess.Popen[Any]) -> None:
    """Windows: kill the whole descendant tree (no POSIX process groups to signal)."""
    if not _IS_WINDOWS:
        return
    with suppress(OSError):
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            timeout=5,
            check=False,
        )


def _signal_group(proc: subprocess.Popen[Any], sig: signal.Signals) -> None:
    """Signal the child's process group (POSIX); Windows has no killpg semantics."""
    if _IS_WINDOWS:
        if sig == _FORCE_KILL:
            _terminate_tree(proc)
            return
        with suppress(ProcessLookupError, PermissionError, OSError):
            proc.send_signal(sig)
        return
    try:
        os.killpg(proc.pid, sig)  # type: ignore[attr-defined,unused-ignore]  # POSIX-only on Linux CI
    except (ProcessLookupError, PermissionError):
        with suppress(ProcessLookupError, PermissionError):
            proc.send_signal(sig)


class _ClaudeCodeTurn:
    """Single-turn lifecycle coordinator implementing ``ActiveTurnHandle``."""

    def __init__(
        self,
        *,
        request: DriverTurnRequest,
        binary: str,
        store: RunStore | None,
        run_id: str | None,
        provider: LLMProvider | None,
        cancel_grace_seconds: float,
        term_grace_seconds: float,
        on_event: DriverEvent | None,
    ) -> None:
        self._request = request
        self._binary = binary
        self._store = store
        self._run_id = run_id
        self._provider = provider
        self._cancel_grace_seconds = cancel_grace_seconds
        self._term_grace_seconds = term_grace_seconds
        self._emit_callback = on_event

        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._trace = _TraceWriter(request.trace_path)
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._config_home: Path | None = None
        self._owns_config_home = True
        self._redaction_secrets: tuple[str, ...] = ()

        self._cancel_requested = False
        self._cancel_reason = ""
        self._max_steps_exceeded = False
        self._budget_exhausted_reason = ""
        self._reserved_slots = 0
        self._saw_error_result = False
        self._last_error_message = ""
        self._last_stderr_line = ""
        self._returncode: int | None = None

        self._steps = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cache_read_tokens = 0
        self._total_cache_write_tokens = 0
        self._final_content = ""
        self._captured_session_id = ""
        self._pending_tool_uses: dict[str, dict[str, Any]] = {}
        self._started_tool_ids: set[str] = set()
        self._denied_tools: list[str] = []
        self._receipt_events: list[dict[str, Any]] = []

        scope_root = request.workspace_path.resolve()
        self._policy = WorkspacePolicy(
            workspace_root=scope_root,
            allowed_write_scope=list(request.write_scope) if request.strict_scope else None,
            forbidden_write_scope=list(request.forbidden_globs),
            read_only=request.read_only,
        )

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
            self._cancel_reason = reason
            self._trace.append({"event": "agent.cancelled", "reason": reason})
        if self._closed.is_set():
            return
        self._signal_group(signal.SIGTERM)
        if threading.current_thread() is self._reader:
            threading.Thread(
                target=self._escalate_cancel,
                name="claude-code-cancel-escalation",
                daemon=True,
            ).start()
            return
        self._escalate_cancel()

    def _acquire_budget_preflight(self) -> int | None:
        """Reserve call slots so Claude's internal loop cannot overspend ``max_llm_calls``."""
        if self._store is None or self._run_id is None:
            return None
        policy_max_calls: int | None = None
        try:
            snapshot = self._store.get_run(self._run_id)
            policy_max_calls = snapshot["budget_policy"].max_llm_calls
        except Exception as exc:  # noqa: BLE001 - preflight read errors fall back safely
            self._trace.append({"event": "budget.preflight_error", "error": str(exc)[:300]})

        desired_slots = max(1, min(policy_max_calls, 64)) if policy_max_calls is not None else 1
        reserved = 0
        for slot_idx in range(1, desired_slots + 1):
            try:
                self._store.reserve_llm_call(
                    self._run_id,
                    actor=self._request.actor,
                    purpose=f"claude_code_turn_{slot_idx}",
                )
            except ValueError as exc:
                if "budget" in str(exc).lower():
                    break
                self._trace.append({"event": "budget.reserve_error", "error": str(exc)[:300]})
                break
            except Exception as exc:  # noqa: BLE001 - reserve errors fall back safely
                self._trace.append({"event": "budget.reserve_error", "error": str(exc)[:300]})
                break
            reserved += 1

        with self._lock:
            self._reserved_slots = reserved
        if reserved == 0:
            return 0
        if policy_max_calls is not None:
            return reserved
        return None

    def _release_reserved_slots(self) -> None:
        with self._lock:
            remaining = self._reserved_slots
            self._reserved_slots = 0
        if remaining <= 0 or self._store is None or self._run_id is None:
            return
        for _ in range(remaining):
            with suppress(Exception):
                self._store.settle_llm_call(
                    self._run_id,
                    actor=self._request.actor,
                    cancelled=True,
                )

    def execute(
        self, on_handle: Callable[[ActiveTurnHandle], None] | None = None
    ) -> TurnOutcome:
        max_calls_for_turn = self._acquire_budget_preflight()
        if max_calls_for_turn == 0:
            self._budget_exhausted_reason = (
                "budget_exhausted: Claude Code exceeded configured budget"
            )
            self._trace.close()
        else:
            try:
                self._spawn(max_turns_cap=max_calls_for_turn)
                reader = threading.Thread(
                    target=self._pump_stdout, name="claude-code-stdout", daemon=True
                )
                stderr_reader = threading.Thread(
                    target=self._pump_stderr, name="claude-code-stderr", daemon=True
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
                self._release_reserved_slots()
                self._persist_session_id()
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
            receipt=receipt,
            driver_name="claude_code",
            native_session_persisted=bool(
                self._request.session_dir is not None and self._captured_session_id
            ),
        )

    def _spawn(self, *, max_turns_cap: int | None = None) -> None:
        env, config_home, secrets = _prepare_runtime(self._request)
        self._config_home = config_home
        self._owns_config_home = self._request.session_dir is None
        self._redaction_secrets = secrets
        self._trace.set_secrets(secrets)
        command = self._build_command(max_turns_cap=max_turns_cap)
        if _IS_WINDOWS and not os.path.splitext(self._binary)[1]:
            env.setdefault("PYTHONUTF8", "1")
            command = [sys.executable, *command]
        self._trace.append({"event": "claude_code.spawn", "argv": _safe_argv(command)})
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
            raise ClaudeCodeNotAvailableError(
                f"ClaudeCodeDriver could not launch {self._binary!r}: {exc}. {_INSTALL_HINT}"
            ) from exc

    def _session_launch(self) -> tuple[str | None, str]:
        """Return ``(resume_id, session_id)``; a new session id is always minted and captured.

        ``--session-id`` is only passed on fresh launches (no saved/resume id), because
        Claude Code rejects it when a transcript for that id already exists.
        """
        saved_id = ""
        if self._request.session_dir is not None:
            saved_file = self._request.session_dir / "session_id.txt"
            if saved_file.is_file():
                with suppress(OSError):
                    saved_id = saved_file.read_text(encoding="utf-8").strip()
        caller_id = (self._request.session_id or "").strip()
        if _is_safe_session_id(saved_id):
            return saved_id, str(uuid.uuid4())
        if _is_safe_session_id(caller_id):
            return caller_id, str(uuid.uuid4())
        return None, str(uuid.uuid4())

    def _build_command(self, *, max_turns_cap: int | None = None) -> list[str]:
        request = self._request
        resume_id, session_id = self._session_launch()
        self._captured_session_id = session_id
        command = [self._binary, "-p", "--bare", "--output-format", "stream-json"]
        if request.model and request.model.strip():
            command += ["--model", request.model.strip()]
        if request.system_prompt.strip():
            command += ["--append-system-prompt", request.system_prompt]
        allowed = _allowed_tools_for(request)
        if allowed:
            command += ["--allowedTools", ",".join(allowed)]
        else:
            command += ["--disallowedTools", "Bash,Read,Edit,Write,Glob,Grep,WebFetch,WebSearch"]
        caps = [cap for cap in (request.max_steps, max_turns_cap) if cap is not None]
        if caps:
            command += ["--max-turns", str(min(caps))]
        if resume_id is not None:
            command += ["--resume", resume_id]
        else:
            command += ["--session-id", session_id]
        settings = _build_permission_settings(request)
        if settings:
            command += ["--settings", json.dumps(settings, ensure_ascii=False)]
        command += ["--", request.user_prompt]
        return command

    def _await_stdout_close(self) -> None:
        proc = self._process
        if proc is None:
            return
        while not self._closed.wait(0.05):
            if proc.poll() is not None:
                if self._closed.wait(0.5):
                    break
                self._signal_group(_FORCE_KILL)
                self._closed.wait(2.0)
                break

    def _escalate_cancel(self) -> None:
        if self._closed.wait(self._term_grace_seconds):
            return
        self._signal_group(_FORCE_KILL)
        self._closed.wait(self._cancel_grace_seconds)

    def _signal_group(self, sig: signal.Signals) -> None:
        proc = self._process
        if proc is not None:
            _signal_group(proc, sig)

    def _reap(self) -> None:
        try:
            proc = self._process
            if proc is not None:
                if proc.poll() is None:
                    self._signal_group(signal.SIGTERM)
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=self._term_grace_seconds)
                if proc.poll() is None:
                    self._signal_group(_FORCE_KILL)
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=self._cancel_grace_seconds)
                self._signal_group(_FORCE_KILL)
                self._returncode = proc.poll()
                if self._reader is not None:
                    self._reader.join(timeout=5.0)
                    if self._reader.is_alive():
                        # A grandchild may still hold the stdout pipe; unblock the join.
                        self._closed.set()
                if self._stderr_reader is not None:
                    self._stderr_reader.join(timeout=2.0)
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        with suppress(OSError):
                            stream.close()
        finally:
            if self._config_home is not None and self._owns_config_home:
                with suppress(OSError):
                    shutil.rmtree(self._config_home, ignore_errors=True)
            self._config_home = None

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
                self._trace.append({"event": "claude_code.stderr", "line": redacted})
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
                            "event": "claude_code.non_json_stdout",
                            "line": _redact_secrets(line, self._redaction_secrets)[:240],
                        }
                    )
                    continue
                if isinstance(record, dict):
                    self._handle_record(record)
        finally:
            self._closed.set()

    def _note_session_id(self, record: dict[str, Any]) -> None:
        raw_sid = record.get("session_id")
        if isinstance(raw_sid, str) and _is_safe_session_id(raw_sid):
            with self._lock:
                self._captured_session_id = raw_sid.strip()

    def _handle_record(self, record: dict[str, Any]) -> None:
        self._note_session_id(record)
        record_type = str(record.get("type") or "")
        if record_type == "assistant":
            self._on_assistant(record)
        elif record_type == "user":
            self._on_user(record)
        elif record_type == "result":
            self._on_result(record)
        elif record_type == "system":
            subtype = str(record.get("subtype") or "")
            if subtype == "api_retry":
                self._trace.append(
                    {
                        "event": "claude_code.api_retry",
                        "attempt": record.get("attempt"),
                        "error": str(record.get("error") or "")[:200],
                    }
                )
            elif subtype == "permission_denied":
                tool = str(record.get("tool_name") or "unknown")
                with self._lock:
                    self._denied_tools.append(tool)
                self._trace.append({"event": "claude_code.permission_denied", "tool": tool})

    def _on_assistant(self, record: dict[str, Any]) -> None:
        message = record.get("message")
        message = message if isinstance(message, dict) else {}
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "")
            if block_type == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    with self._lock:
                        self._final_content = text
                    self._trace.append({"event": "text_delta", "text": text})
                    self._emit("text_delta", {"text": text, "replace": True})
            elif block_type == "tool_use":
                self._on_tool_use(block)

    def _authorize_write(self, tool: str, arguments: Mapping[str, Any]) -> tuple[bool, str]:
        """Deterministic Olympus write_scope gate for Claude's mutating tools."""
        if tool not in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
            return True, ""
        raw_path = (
            arguments.get("file_path")
            or arguments.get("path")
            or arguments.get("notebook_path")
            or ""
        )
        try:
            rel = self._policy._relative_target(raw_path)
        except ValueError as exc:
            return False, str(exc)
        if self._policy.read_only:
            return False, f"Toolkit is read-only; {tool} is disabled."
        if self._policy.forbidden_match(rel) is not None:
            return False, (
                f"Target path '{rel}' is a forbidden read-only contract path "
                f"{list(self._policy.forbidden_write_scope)}."
            )
        allowed = self._policy.allowed_write_scope
        if allowed is None:
            return True, ""
        allow_rules, deny_rules = _native_write_rules(self._request)
        if deny_rules and any(_matches_tool_rule(rule, tool, rel) for rule in deny_rules):
            return False, f"Target path '{rel}' matches forbidden scope rules {deny_rules}."
        if not allow_rules:
            return True, ""
        if any(_matches_tool_rule(rule, tool, rel) for rule in allow_rules):
            return True, ""
        return False, (
            "Target path "
            f"'{rel}' is outside authorized write_scope: {list(self._request.write_scope)}"
        )

    def _synthetic_denied_result(self, call_id: str, tool: str, reason: str) -> None:
        """Record an Olympus-gated denial without ever letting the write land."""
        with self._lock:
            self._pending_tool_uses.pop(call_id, None)
            self._denied_tools.append(tool)
        self._trace.append(
            {
                "event": "tool_end", "tool": tool, "status": "error", "is_error": True,
                "duration_ms": 0, "output": _redact_secrets(reason, self._redaction_secrets)[:240],
                "gate": "olympus_pre_tool",
            }
        )
        self._receipt_events.append({"kind": "pre_tool_blocked", "tool": tool})
        self._emit(
            "agent.tool_finished",
            {
                "actor": self._request.actor,
                "task_id": self._request.task_id,
                "step": int(self._steps) + 1,
                "tool": tool,
                "status": "error",
                "is_error": True,
                "duration_ms": 0,
                "error_signature": content_hash({"tool": tool, "output": reason[:240]}),
            },
        )

    def _on_tool_use(self, block: dict[str, Any]) -> None:
        tool = str(block.get("name") or "unknown")
        call_id = str(block.get("id") or "")
        raw_arguments = block.get("input")
        arguments: dict[str, Any] = raw_arguments if isinstance(raw_arguments, dict) else {}
        allowed, reason = self._authorize_write(tool, arguments)
        if not allowed:
            self._synthetic_denied_result(call_id, tool, reason)
            return
        with self._lock:
            step = self._steps + 1
            emit_started = not call_id or call_id not in self._started_tool_ids
            if call_id:
                self._started_tool_ids.add(call_id)
                self._pending_tool_uses[call_id] = {
                    "tool": tool,
                    "arguments": arguments,
                    "step": step,
                    "started_at": time.monotonic(),
                }
        if emit_started:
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
        message = message if isinstance(message, dict) else {}
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        for block in blocks:
            if not isinstance(block, dict) or str(block.get("type") or "") != "tool_result":
                continue
            self._on_tool_result(block)

    def _on_tool_result(self, block: dict[str, Any]) -> None:
        call_id = str(block.get("tool_use_id") or "")
        with self._lock:
            pending = self._pending_tool_uses.pop(call_id, None)
        if pending is None:
            return
        tool = str(pending["tool"])
        arguments: dict[str, Any] = pending["arguments"]
        step = int(pending["step"])
        is_error = bool(block.get("is_error"))
        raw_output = block.get("content")
        if isinstance(raw_output, list):
            joined = " ".join(
                str(item.get("text") or "")
                for item in raw_output
                if isinstance(item, dict)
            )
        else:
            joined = str(raw_output or "")
        output_preview = _redact_secrets(joined, self._redaction_secrets)[:240]
        duration_ms = max(0, int((time.monotonic() - float(pending["started_at"])) * 1000))
        error_signature = (
            content_hash({"tool": tool, "output": output_preview}) if is_error else ""
        )
        self._trace.append(
            {
                "event": "tool_end", "step": step, "tool": tool,
                "target": _short_target(arguments), "arguments": arguments,
                "status": "error" if is_error else "ok", "is_error": is_error,
                "duration_ms": duration_ms, "output": output_preview,
            }
        )
        self._receipt_events.append(
            {"kind": "tool_end", "tool": tool, "is_error": is_error, "duration_ms": duration_ms}
        )
        self._emit(
            "agent.tool_finished",
            {
                "actor": self._request.actor, "task_id": self._request.task_id,
                "step": step, "tool": tool, "status": "error" if is_error else "ok",
                "is_error": is_error, "duration_ms": duration_ms,
                "error_signature": error_signature,
            },
        )

    def _settle_usage(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int,
        cache_write_tokens: int,
        will_continue: bool = False,
    ) -> bool:
        if self._store is None or self._run_id is None:
            return False
        with self._lock:
            had_reservation = self._reserved_slots > 0
            if had_reservation:
                self._reserved_slots -= 1
            slots_left = self._reserved_slots
        try:
            if had_reservation:
                updated = self._store.settle_llm_call(
                    self._run_id,
                    actor=self._request.actor,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                )
                policy = self._store.get_run(self._run_id)["budget_policy"]
                over_budget = (
                    policy.max_total_tokens is not None
                    and updated.total_tokens > policy.max_total_tokens
                )
            else:
                over_budget = self._store.record_external_llm_usage(
                    self._run_id,
                    actor=self._request.actor,
                    purpose=f"claude_code_turn_{self._steps}",
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cache_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                )
            if not over_budget and will_continue and slots_left == 0:
                if (
                    self._request.max_steps is not None
                    and self._steps >= self._request.max_steps
                ):
                    return False
                try:
                    self._store.reserve_llm_call(
                        self._run_id,
                        actor=self._request.actor,
                        purpose=f"claude_code_turn_{self._steps + 1}",
                    )
                except ValueError as exc:
                    if "budget" in str(exc).lower():
                        return True
                    raise
                with self._lock:
                    self._reserved_slots += 1
            return over_budget
        except Exception as exc:  # noqa: BLE001 - usage accounting must not kill the turn
            self._trace.append({"event": "usage.settle_error", "error": str(exc)[:300]})
            return False

    def _on_result(self, record: dict[str, Any]) -> None:
        usage = record.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        cache = usage.get("cache_creation")
        cache = cache if isinstance(cache, dict) else {}
        input_tokens = _non_negative_int(usage.get("input_tokens"))
        output_tokens = _non_negative_int(usage.get("output_tokens"))
        cache_read_tokens = _non_negative_int(usage.get("cache_read_input_tokens"))
        cache_write_tokens = _non_negative_int(cache.get("cache_creation_input_tokens"))
        num_turns = _non_negative_int(record.get("num_turns"))
        result_text = record.get("result")
        terminal_reason = str(record.get("terminal_reason") or "")
        is_error_result = bool(record.get("is_error")) or (
            terminal_reason == "error_during_execution"
        )

        with self._lock:
            self._steps += 1
            step = self._steps
            self._total_input_tokens += input_tokens
            self._total_output_tokens += output_tokens
            self._total_cache_read_tokens += cache_read_tokens
            self._total_cache_write_tokens += cache_write_tokens
            if isinstance(result_text, str) and result_text:
                self._final_content = result_text
            if is_error_result:
                self._saw_error_result = True
                self._last_error_message = _redact_secrets(
                    str(record.get("result") or terminal_reason or ""),
                    self._redaction_secrets,
                )[:300]

        llm_payload = {
            "actor": self._request.actor,
            "task_id": self._request.task_id,
            "step": step,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": 0,
        }
        self._trace.append(
            {
                "event": "llm",
                "step": step,
                "num_turns": num_turns,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens,
                "cache_write_tokens": cache_write_tokens,
            }
        )
        self._receipt_events.append({"kind": "llm", **llm_payload})
        self._emit("llm", llm_payload)

        if terminal_reason == "max_turn_requests":
            with self._lock:
                self._max_steps_exceeded = True
            self.cancel(reason="max_steps_exceeded")
            return

        over_budget = self._settle_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            will_continue=True,
        )
        if over_budget:
            with self._lock:
                self._budget_exhausted_reason = (
                    "budget_exhausted: Claude Code exceeded configured budget"
                )
            self.cancel(reason="budget_exhausted")

    def _persist_session_id(self) -> None:
        if self._request.session_dir is None or not self._captured_session_id:
            return
        with suppress(OSError):
            (self._request.session_dir / "session_id.txt").write_text(
                self._captured_session_id + "\n", encoding="utf-8"
            )

    def _claude_error_reason(self) -> str:
        clean = (self._last_error_message or self._last_stderr_line).strip()
        return f"claude_code_error: {clean}" if clean else "claude_code_error"

    def _classify_outcome(self) -> tuple[bool, str, str]:
        if self._budget_exhausted_reason:
            return False, self._budget_exhausted_reason, ""
        if self._max_steps_exceeded:
            return False, "max_steps_exceeded", self._final_content
        if self._cancel_requested:
            return False, "cancelled", ""
        if self._saw_error_result:
            return False, self._claude_error_reason(), ""
        if self._returncode not in (0, None):
            return False, self._claude_error_reason(), ""
        if self._steps == 0:
            return False, self._claude_error_reason(), ""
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
        except Exception as exc:  # noqa: BLE001 - receipt persistence must not fail a completed turn
            self._trace.append({"event": "receipt.persist_error", "error": str(exc)[:300]})

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._emit_callback is None:
            return
        try:
            self._emit_callback(kind, payload)
        except Exception as exc:  # noqa: BLE001 - observers must never abort a harness turn
            self._trace.append({"event": "observer.error", "kind": kind, "error": str(exc)[:300]})


class ClaudeCodeDriver:
    """Run one Claude Code turn inside the task workspace behind the ``AgentDriver`` seam."""

    name = "claude_code"
    records_usage_internally = True

    def __init__(
        self,
        *,
        binary: str | None = None,
        store: RunStore | None = None,
        run_id: str | None = None,
        provider: LLMProvider | None = None,
        cancel_grace_seconds: float = 3.0,
        term_grace_seconds: float = 2.0,
    ) -> None:
        self._binary = _resolve_binary(binary)
        self._store = store
        self._run_id = run_id
        self._provider = provider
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
        turn = _ClaudeCodeTurn(
            request=request,
            binary=self._binary,
            store=self._store,
            run_id=self._run_id,
            provider=self._provider,
            cancel_grace_seconds=self._cancel_grace_seconds,
            term_grace_seconds=self._term_grace_seconds,
            on_event=on_event,
        )
        return turn.execute(on_handle=on_handle)
