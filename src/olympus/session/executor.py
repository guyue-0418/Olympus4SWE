"""Headless asynchronous run execution manager shared by Hermes, CLI, and future supervisors.

Strictly lives under ``olympus.session`` with zero ``olympus.web`` or ``olympus.cli`` imports
(Architecture Invariant #4). Supports both in-process worker-thread execution (for long-lived
hosts, SDK callers, and tests) and detached subprocess execution (for short-lived CLI commands
so background runs outlive the invoking CLI process).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from olympus.core.contracts import HermesDispatchedRun, RunStatus
from olympus.core.store import NotFoundError, RunStore
from olympus.graph.loader import WorkflowDefinition, scope_entry_within_bounds
from olympus.harness.driver import ActiveTurnHandle
from olympus.session.contracts import GatePolicyName, SessionEnvelope, SessionStatus, StepMode
from olympus.session.hermes import HermesDispatchRequest, HermesRunDispatcher
from olympus.session.runner import SessionConfig, SessionRunner, resolve_state_dir

ExecutionMode = Literal["thread", "subprocess"]
ExecutionStateName = Literal[
    "queued", "running", "completed", "awaiting_human", "failed", "cancelled"
]

_TERMINAL_RUN_STATUSES: frozenset[RunStatus] = frozenset(
    {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}
)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # On Linux, an exited un-reaped zombie still responds to kill(pid, 0); treat 'Z' as exited.
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        with suppress(OSError):
            stat_text = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                fields = stat_text[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
    return True


def _pid_file(state_dir: Path, run_id: str) -> Path:
    return state_dir / "runs" / run_id / "worker.pid"


def _log_file(state_dir: Path, run_id: str) -> Path:
    return state_dir / "runs" / run_id / "background.log"


def _read_pid_file(state_dir: Path, run_id: str) -> int | None:
    path = _pid_file(state_dir, run_id)
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        pid = int(raw)
        return pid if pid > 0 else None
    except (OSError, ValueError):
        return None


def _terminal_or_paused_store_state(
    state_dir: Path | None, run_id: str
) -> ExecutionStateName | None:
    if state_dir is None:
        return None
    db_path = state_dir / "olympus.db"
    if not db_path.is_file():
        return None
    try:
        status = RunStore(db_path).get_run(run_id)["status"]
    except (NotFoundError, OSError):
        return None
    if status == RunStatus.COMPLETED:
        return "completed"
    if status == RunStatus.AWAITING_HUMAN:
        return "awaiting_human"
    if status == RunStatus.CANCELLED:
        return "cancelled"
    if status == RunStatus.FAILED:
        return "failed"
    return None


def _status_from_store(state_dir: Path | None, run_id: str) -> ExecutionStateName:
    return _terminal_or_paused_store_state(state_dir, run_id) or "failed"


@dataclass
class _ManagedRun:
    run_id: str
    workflow_name: str
    title: str
    mode: ExecutionMode
    state: ExecutionStateName = "queued"
    hermes_thread_id: str | None = None
    state_dir: Path | None = None
    pid: int | None = None
    proc: subprocess.Popen[Any] | None = None
    log_path: str | None = None
    error: str | None = None
    envelope: SessionEnvelope | None = None
    future: Future[SessionEnvelope] | None = None
    cancel_requested: bool = False
    cancel_reason: str | None = None


class RunExecutionManager:
    """Thread-safe headless execution manager for background workflow runs."""

    def __init__(
        self,
        *,
        max_workers: int = 4,
        mode: ExecutionMode = "thread",
        state_dir: Path | None = None,
        subprocess_launcher: Callable[[list[str], Path], subprocess.Popen[Any]] | None = None,
    ) -> None:
        self._max_workers = max(1, int(max_workers))
        self._mode: ExecutionMode = mode
        self._state_dir = state_dir.expanduser().resolve() if state_dir is not None else None
        self._subprocess_launcher = subprocess_launcher
        self._lock = threading.RLock()
        self._run_locks: dict[str, threading.Lock] = {}
        self._runs: dict[str, _ManagedRun] = {}
        self._active_handles: dict[str, list[ActiveTurnHandle]] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False

    def _ensure_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._closed:
                raise RuntimeError("RunExecutionManager has been shut down")
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="olympus-hermes-run",
                )
            return self._pool

    def _lock_for(self, run_id: str) -> threading.Lock:
        with self._lock:
            lock = self._run_locks.get(run_id)
            if lock is None:
                lock = threading.Lock()
                self._run_locks[run_id] = lock
            return lock

    def _make_handle_registrar(self, run_id: str) -> Callable[[ActiveTurnHandle], None]:
        def _register(handle: ActiveTurnHandle) -> None:
            with self._lock:
                entry = self._runs.get(run_id)
                if entry is not None and entry.cancel_requested:
                    with suppress(Exception):
                        handle.cancel(reason=entry.cancel_reason or "cancelled by caller")
                    return
                self._active_handles.setdefault(run_id, []).append(handle)

        return _register

    def _clear_handles(self, run_id: str) -> None:
        with self._lock:
            self._active_handles.pop(run_id, None)

    def _build_run_config(
        self,
        req: HermesDispatchRequest,
        *,
        base_config: SessionConfig,
        hermes_thread_id: str | None,
        run_id_slot: list[str],
    ) -> SessionConfig:
        merged_meta: dict[str, Any] = {
            **dict(base_config.metadata),
            "dispatched_by": "hermes",
            "hermes_rationale": req.rationale,
            "scope_enforcement": req.scope_enforcement,
        }
        if hermes_thread_id:
            merged_meta["hermes_thread_id"] = hermes_thread_id

        def _late_handle_registrar(handle: ActiveTurnHandle) -> None:
            if run_id_slot:
                self._make_handle_registrar(run_id_slot[0])(handle)

        effective_enforcement: Literal["advisory", "strict"] = (
            "strict"
            if base_config.scope_enforcement == "strict" or req.scope_enforcement == "strict"
            else "advisory"
        )
        caller_strict_scope = (
            list(base_config.scope_paths)
            if base_config.scope_enforcement == "strict" and base_config.scope_paths
            else []
        )
        if caller_strict_scope:
            if req.scope_paths:
                escaped = [
                    p
                    for p in req.scope_paths
                    if not scope_entry_within_bounds(p, caller_strict_scope)
                ]
                if escaped:
                    raise ValueError(
                        f"Dispatched scope_paths {escaped} escapes caller-locked strict "
                        f"scope_paths {caller_strict_scope}"
                    )
                merged_scope = list(dict.fromkeys(req.scope_paths))
            else:
                merged_scope = list(caller_strict_scope)
        else:
            merged_scope = list(dict.fromkeys([*base_config.scope_paths, *req.scope_paths]))

        effective_hc = (
            req.hillclimb_config
            if req.hillclimb_config is not None
            else base_config.hillclimb_config
        )
        if (
            caller_strict_scope
            and isinstance(effective_hc, dict)
            and isinstance(effective_hc.get("write_scope"), list)
        ):
            escaped_hc = [
                str(p)
                for p in effective_hc["write_scope"]
                if not scope_entry_within_bounds(str(p), caller_strict_scope)
            ]
            if escaped_hc:
                raise ValueError(
                    f"Hillclimb write_scope {escaped_hc} escapes caller-locked strict "
                    f"scope_paths {caller_strict_scope}"
                )

        merged_meta["scope_enforcement"] = effective_enforcement
        return replace(
            base_config,
            workflow=req.workflow_name,
            workspace_mode=req.workspace_mode,
            task_type=req.task_type,
            base_ref=req.base_ref if req.base_ref is not None else base_config.base_ref,
            scope_paths=merged_scope,
            scope_enforcement=effective_enforcement,
            hillclimb_config=effective_hc,
            metadata=merged_meta,
            on_driver_handle=_late_handle_registrar,
        )

    def _execute_in_thread(
        self,
        *,
        run_id: str,
        runner: SessionRunner,
        definition: WorkflowDefinition,
        raw_input: str,
    ) -> SessionEnvelope:
        run_lock = self._lock_for(run_id)
        with run_lock:
            with self._lock:
                entry = self._runs.get(run_id)
                if entry is not None and entry.cancel_requested:
                    entry.state = "cancelled"
                    return SessionEnvelope(
                        run_id=run_id,
                        status=SessionStatus.FAILED,
                        step_mode=runner.config.step_mode,
                        workflow=definition.name,
                        message=entry.cancel_reason or "Cancelled before execution.",
                    )
                if entry is not None:
                    entry.state = "running"
            try:
                env = runner.execute_created_run(
                    run_id,
                    definition=definition,
                    raw_input=raw_input,
                )
            except Exception as exc:  # noqa: BLE001 - capture worker crash cleanly
                with self._lock:
                    entry = self._runs.get(run_id)
                    if entry is not None:
                        entry.state = "cancelled" if entry.cancel_requested else "failed"
                        entry.error = str(exc)
                raise
            finally:
                self._clear_handles(run_id)

            with self._lock:
                entry = self._runs.get(run_id)
                cancelled = bool(entry is not None and entry.cancel_requested)
                if entry is not None:
                    entry.envelope = env
                    if cancelled:
                        entry.state = "cancelled"
                    elif env.status.value == "completed":
                        entry.state = "completed"
                    elif env.status.value == "needs_input":
                        entry.state = "awaiting_human"
                    else:
                        entry.state = "failed"
            if cancelled:
                with suppress(NotFoundError):
                    if runner.store.get_run(run_id)["status"] != RunStatus.CANCELLED:
                        runner.store.set_run_status(run_id, RunStatus.CANCELLED)
            return env

    def _spawn_subprocess(
        self,
        *,
        run_id: str,
        config: SessionConfig,
        resolved_state: Path,
    ) -> tuple[int, Path, subprocess.Popen[Any]]:
        log_path = _log_file(resolved_state, run_id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        argv: list[str] = [
            sys.executable,
            "-m",
            "olympus.session.executor",
            "--run-id",
            run_id,
            "--workspace",
            str(config.workspace_root),
            "--state-dir",
            str(resolved_state),
            "--step-mode",
            config.step_mode.value,
            "--provider",
            config.provider,
        ]
        if config.model:
            argv.extend(["--model", config.model])
        if config.base_url:
            argv.extend(["--base-url", config.base_url])
        if config.gate_policy is not None:
            argv.extend(["--gate-policy", config.gate_policy.value])
        if config.stage_driver:
            argv.extend(["--stage-driver", config.stage_driver])
        if config.worker_driver:
            argv.extend(["--worker-driver", config.worker_driver])
        if config.reviewer_driver:
            argv.extend(["--reviewer-driver", config.reviewer_driver])
        argv.extend(["--scope-enforcement", config.scope_enforcement])

        if self._subprocess_launcher is not None:
            proc = self._subprocess_launcher(argv, log_path)
        else:
            with log_path.open("ab") as log_fh:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        pid_path = _pid_file(resolved_state, run_id)
        poll_fn = getattr(proc, "poll", None)
        if not callable(poll_fn) or poll_fn() is None:
            pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
        return proc.pid, log_path, proc

    def _record_launch_failure(
        self,
        *,
        entry: _ManagedRun,
        runner: SessionRunner,
        run_id: str,
        message: str,
    ) -> None:
        cancelled = False
        with self._lock:
            cancelled = entry.cancel_requested
            if cancelled:
                entry.state = "cancelled"
            else:
                entry.state = "failed"
                entry.error = message
        if cancelled:
            return
        with suppress(NotFoundError, OSError):
            if runner.store.get_run(run_id)["status"] == RunStatus.CANCELLED:
                with self._lock:
                    entry.state = "cancelled"
                return
            runner.store.append_event(
                run_id=run_id,
                stage="session",
                event_type="session.failed",
                actor="hermes",
                payload={"error": message},
            )
            runner.store.set_run_status(run_id, RunStatus.FAILED)

    def submit(
        self,
        req: HermesDispatchRequest,
        *,
        base_config: SessionConfig,
        hermes_thread_id: str | None = None,
        wait: bool = False,
        timeout_s: float | None = None,
    ) -> HermesDispatchedRun:
        """Persist a run record synchronously, then run inline or in a background worker."""
        run_id_slot: list[str] = []
        run_cfg = self._build_run_config(
            req,
            base_config=base_config,
            hermes_thread_id=hermes_thread_id,
            run_id_slot=run_id_slot,
        )
        runner = SessionRunner(run_cfg)
        resolved_state = resolve_state_dir(run_cfg.workspace_root, run_cfg.state_dir)
        run_id, definition, clean_goal = runner.create_run(
            workflow=req.workflow_name,
            goal=req.raw_input,
            title=req.title,
            constraints=list(req.constraints),
            hillclimb_config=run_cfg.hillclimb_config,
            metadata=run_cfg.metadata,
            workspace_mode_override=req.workspace_mode,
            task_type_override=req.task_type,
            base_ref_override=req.base_ref,
            scope_paths_override=list(run_cfg.scope_paths),
            hermes_turn_fence=req.turn_fence,
        )
        run_id_slot.append(run_id)

        entry = _ManagedRun(
            run_id=run_id,
            workflow_name=definition.name,
            title=req.title,
            mode="thread" if wait else self._mode,
            state="queued",
            hermes_thread_id=hermes_thread_id,
            state_dir=resolved_state,
        )
        with self._lock:
            self._runs[run_id] = entry

        if wait:
            if timeout_s is not None:
                try:
                    pool = self._ensure_pool()
                    fut = pool.submit(
                        self._execute_in_thread,
                        run_id=run_id,
                        runner=runner,
                        definition=definition,
                        raw_input=clean_goal,
                    )
                except Exception as exc:
                    self._record_launch_failure(
                        entry=entry,
                        runner=runner,
                        run_id=run_id,
                        message=f"Failed to submit waited worker: {exc}",
                    )
                    raise
                with self._lock:
                    entry.future = fut
                env = fut.result(timeout=timeout_s)
            else:
                env = self._execute_in_thread(
                    run_id=run_id,
                    runner=runner,
                    definition=definition,
                    raw_input=clean_goal,
                )
            return HermesDispatchedRun(
                run_id=run_id,
                title=req.title,
                workflow_name=env.workflow or definition.name,
                workflow_family=req.workflow_family,
                dispatch_mode=req.dispatch_mode,
                status=env.status.value,
                scope_paths=list(run_cfg.scope_paths),
                rationale=req.rationale,
            )

        if self._mode == "subprocess":
            with self._lock:
                if entry.cancel_requested:
                    entry.state = "cancelled"
                    return HermesDispatchedRun(
                        run_id=run_id,
                        title=req.title,
                        workflow_name=definition.name,
                        workflow_family=req.workflow_family,
                        dispatch_mode=req.dispatch_mode,
                        status="cancelled",
                        scope_paths=list(run_cfg.scope_paths),
                        rationale=req.rationale,
                    )
            try:
                pid, log_path, proc = self._spawn_subprocess(
                    run_id=run_id,
                    config=run_cfg,
                    resolved_state=resolved_state,
                )
            except Exception as exc:
                self._record_launch_failure(
                    entry=entry,
                    runner=runner,
                    run_id=run_id,
                    message=f"Failed to launch background worker: {exc}",
                )
                raise
            cancelled_during_spawn = False
            with self._lock:
                entry.pid = pid
                entry.proc = proc
                entry.log_path = str(log_path)
                if entry.cancel_requested:
                    entry.state = "cancelled"
                    cancelled_during_spawn = True
                else:
                    entry.state = "running"
            if cancelled_during_spawn:
                if _pid_alive(pid):
                    with suppress(OSError):
                        os.kill(pid, signal.SIGTERM)
                with suppress(OSError):
                    _pid_file(resolved_state, run_id).unlink(missing_ok=True)
                return HermesDispatchedRun(
                    run_id=run_id,
                    title=req.title,
                    workflow_name=definition.name,
                    workflow_family=req.workflow_family,
                    dispatch_mode=req.dispatch_mode,
                    status="cancelled",
                    scope_paths=list(run_cfg.scope_paths),
                    rationale=req.rationale,
                )
        else:
            try:
                pool = self._ensure_pool()
                fut = pool.submit(
                    self._execute_in_thread,
                    run_id=run_id,
                    runner=runner,
                    definition=definition,
                    raw_input=clean_goal,
                )
            except Exception as exc:
                self._record_launch_failure(
                    entry=entry,
                    runner=runner,
                    run_id=run_id,
                    message=f"Failed to enqueue background worker: {exc}",
                )
                raise
            with self._lock:
                entry.future = fut

        return HermesDispatchedRun(
            run_id=run_id,
            title=req.title,
            workflow_name=definition.name,
            workflow_family=req.workflow_family,
            dispatch_mode=req.dispatch_mode,
            status="queued",
            scope_paths=list(run_cfg.scope_paths),
            rationale=req.rationale,
        )

    def as_dispatcher(
        self,
        *,
        base_config: SessionConfig,
        hermes_thread_id: str | None = None,
        wait: bool = False,
        timeout_s: float | None = None,
    ) -> HermesRunDispatcher:
        """Bind this execution manager as a ``HermesRunDispatcher`` callback."""

        def _dispatch(req: HermesDispatchRequest) -> HermesDispatchedRun:
            return self.submit(
                req,
                base_config=base_config,
                hermes_thread_id=hermes_thread_id,
                wait=wait,
                timeout_s=timeout_s,
            )

        return _dispatch

    def is_running(self, run_id: str) -> bool:
        state = self.get_state(run_id)
        if state is None:
            return False
        return state.get("state") in ("queued", "running")

    def active_run_ids(self) -> list[str]:
        with self._lock:
            candidates = list(self._runs.keys())
        return [rid for rid in candidates if self.is_running(rid)]

    def get_state(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is not None:
                state = entry.state
                pid = entry.pid
                if entry.mode == "subprocess" and state == "running":
                    poll_fn = getattr(entry.proc, "poll", None) if entry.proc is not None else None
                    reaped_exit = callable(poll_fn) and poll_fn() is not None
                    store_state = _terminal_or_paused_store_state(
                        entry.state_dir or self._state_dir, run_id
                    )
                    if store_state is not None:
                        state = store_state
                        entry.state = state
                    elif reaped_exit or (pid is not None and not _pid_alive(pid)):
                        state = _status_from_store(entry.state_dir or self._state_dir, run_id)
                        entry.state = state
                return {
                    "run_id": entry.run_id,
                    "workflow_name": entry.workflow_name,
                    "title": entry.title,
                    "mode": entry.mode,
                    "state": state,
                    "pid": pid,
                    "log_path": entry.log_path,
                    "hermes_thread_id": entry.hermes_thread_id,
                    "cancel_requested": entry.cancel_requested,
                    "error": entry.error,
                }
        if self._state_dir is not None:
            pid = _read_pid_file(self._state_dir, run_id)
            if pid is not None:
                store_state = _terminal_or_paused_store_state(self._state_dir, run_id)
                alive = _pid_alive(pid)
                return {
                    "run_id": run_id,
                    "mode": "subprocess",
                    "state": (
                        store_state
                        if store_state is not None
                        else ("running" if alive else _status_from_store(self._state_dir, run_id))
                    ),
                    "pid": pid,
                    "log_path": str(_log_file(self._state_dir, run_id)),
                }
        return None

    def wait_for(self, run_id: str, *, timeout_s: float | None = None) -> SessionEnvelope | None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return None
            fut = entry.future
            env = entry.envelope
        if fut is not None:
            return fut.result(timeout=timeout_s)
        return env

    def wait_all(self, *, timeout_s: float | None = None) -> None:
        with self._lock:
            futures = [entry.future for entry in self._runs.values() if entry.future is not None]
        for fut in futures:
            fut.result(timeout=timeout_s)

    def cancel(
        self,
        run_id: str,
        *,
        reason: str = "cancelled by caller",
        store: RunStore | None = None,
    ) -> bool:
        """Request cancellation for an in-flight thread or detached subprocess run."""
        cancelled_any = False
        pid_to_signal: int | None = None
        state_dir: Path | None = self._state_dir
        handles: list[ActiveTurnHandle] = []

        with self._lock:
            entry = self._runs.get(run_id)
            if entry is not None:
                entry.cancel_requested = True
                entry.cancel_reason = reason
                state_dir = entry.state_dir or state_dir
                if entry.future is not None and entry.future.cancel():
                    entry.state = "cancelled"
                    cancelled_any = True
                if entry.state in ("queued", "running"):
                    entry.state = "cancelled"
                    cancelled_any = True
                if entry.pid is not None:
                    pid_to_signal = entry.pid
            handles = list(self._active_handles.get(run_id, ()))

        for handle in handles:
            with suppress(Exception):
                handle.cancel(reason=reason)
                cancelled_any = True

        if pid_to_signal is None and state_dir is not None:
            pid_to_signal = _read_pid_file(state_dir, run_id)
        if pid_to_signal is not None and _pid_alive(pid_to_signal):
            with suppress(OSError):
                os.kill(pid_to_signal, signal.SIGTERM)
                cancelled_any = True

        target_store = store
        if target_store is None and state_dir is not None:
            db_path = state_dir / "olympus.db"
            if db_path.is_file():
                target_store = RunStore(db_path)

        if target_store is not None:
            with suppress(NotFoundError):
                snap = target_store.get_run(run_id)
                if snap["status"] not in _TERMINAL_RUN_STATUSES:
                    target_store.append_event(
                        run_id=run_id,
                        stage="session",
                        event_type="session.cancelled",
                        actor="hermes",
                        payload={"reason": reason},
                    )
                    target_store.set_run_status(run_id, RunStatus.CANCELLED)
                    cancelled_any = True

        return cancelled_any

    def shutdown(self, *, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=wait)

    def __enter__(self) -> RunExecutionManager:
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown(wait=True)


def _main(argv: list[str] | None = None) -> int:
    """Detached background worker entrypoint for ``python -m olympus.session.executor``."""
    parser = argparse.ArgumentParser(description="Olympus4SWE headless background run worker.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--step-mode", default=StepMode.EXECUTE.value)
    parser.add_argument("--gate-policy", default=None)
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--stage-driver", default=None)
    parser.add_argument("--worker-driver", default=None)
    parser.add_argument("--reviewer-driver", default=None)
    parser.add_argument(
        "--scope-enforcement",
        choices=("advisory", "strict"),
        default="advisory",
    )
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).expanduser().resolve()
    state_dir = Path(args.state_dir).expanduser().resolve()
    pid_path = _pid_file(state_dir, args.run_id)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")

    active_handles: list[ActiveTurnHandle] = []
    handle_lock = threading.Lock()

    def _on_handle(handle: ActiveTurnHandle) -> None:
        with handle_lock:
            active_handles.append(handle)

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        with handle_lock:
            for handle in list(active_handles):
                with suppress(Exception):
                    handle.cancel(reason="background worker received SIGTERM")
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_sigterm)

    gate_policy = GatePolicyName(args.gate_policy) if args.gate_policy else None
    scope_enforcement: Literal["advisory", "strict"] = (
        "strict" if args.scope_enforcement == "strict" else "advisory"
    )
    config = SessionConfig(
        workspace_root=workspace,
        state_dir=state_dir,
        step_mode=StepMode(args.step_mode),
        gate_policy=gate_policy,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        stage_driver=args.stage_driver,
        worker_driver=args.worker_driver,
        reviewer_driver=args.reviewer_driver,
        scope_enforcement=scope_enforcement,
        on_driver_handle=_on_handle,
    )
    runner = SessionRunner(config)
    try:
        snap = runner.store.get_run(args.run_id)
        if snap["status"] == RunStatus.CANCELLED:
            return 0
        env = runner.execute_created_run(args.run_id)
        return 0 if env.status in (SessionStatus.COMPLETED, SessionStatus.NEEDS_INPUT) else 1
    finally:
        with suppress(OSError):
            pid_path.unlink()


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "ExecutionMode",
    "ExecutionStateName",
    "RunExecutionManager",
]
