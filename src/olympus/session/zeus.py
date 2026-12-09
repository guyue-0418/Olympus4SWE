"""Global Zeus (Chief-of-Staff) service: cross-project router, memory, and scratch lane.

Zeus sits strictly above project-scoped Hermes instances:
- Zero repo-inspection tools (no ``read_file``, ``glob_files``, ``grep_files``)
- Zero direct workflow-dispatch tools (no ``dispatch_run`` or ``list_workflows``)
- Exactly 8 deterministic control-plane tools bridging GlobalStore, GlobalContextStore,
  ProjectProvisioner, Project Hermes instances, and an isolated scratch ``direct_agent`` lane
- Generation-scoped conversation history with atomic ``handoff.md`` hot-reset
"""

from __future__ import annotations

import json
import re
import shlex
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import Field

from olympus.core.contracts import (
    DelegationRecord,
    DelegationStatus,
    ProjectRecord,
    RunMode,
    StrictModel,
    ZeusMessage,
    ZeusThread,
    ZeusTurnResult,
    new_id,
)
from olympus.core.global_context import (
    DEFAULT_HANDOFF_MAX_CHARS,
    DEFAULT_PROFILE_MAX_CHARS,
    ContextWriteMode,
    GlobalContextError,
    GlobalContextStore,
)
from olympus.core.global_store import (
    GlobalStore,
    GlobalStoreError,
    open_sqlite_readonly,
    resolve_olympus_home,
)
from olympus.core.provisioning_rules import ProvisioningValidationError
from olympus.core.store import RunStore
from olympus.providers.base import LLMProvider, ToolSpec, canonical_tool_specs
from olympus.providers.types import ChatMessage
from olympus.session.executor import RunExecutionManager
from olympus.session.hermes import (
    HermesConfig,
    HermesDispatchRequest,
    HermesService,
    resolve_hermes_context_snippets,
)
from olympus.session.provisioning import (
    ProjectProvisioner,
    ProjectProvisionError,
    ScaffoldKind,
)
from olympus.session.runner import SessionConfig

ZEUS_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "list_projects",
        "get_project_status",
        "create_project",
        "manage_project",
        "delegate_to_project",
        "get_delegation_receipt",
        "update_global_context",
        "run_general_task",
    }
)

_DELEGATION_STATUS_PRECEDENCE: tuple[DelegationStatus, ...] = (
    "awaiting_human",
    "failed",
    "paused",
    "running",
    "completed",
    "cancelled",
    "dispatched",
)

_ACTIVE_RAW_RUN_STATUSES: frozenset[str] = frozenset(
    {"queued", "aligning", "designing", "planning", "running"}
)

_ZEUS_SYSTEM_PROMPT = (
    "You are Olympus Zeus (Global Chief of Staff), the user's fast, direct second self "
    "across all registered projects.\n\n"
    "Hard rules:\n"
    "1. Never inspect single-project source code and never directly run the 9 engineering "
    "workflows (you have no file-reading or workflow-dispatch tools).\n"
    "2. For any task targeting a registered project, call "
    "`delegate_to_project(project_ref, objective, constraints, depends_on, mode)` so that "
    "project's own Hermes inspects the repo and routes the right engineering workflow.\n"
    "3. For tasks spanning multiple registered projects, call `delegate_to_project` once per "
    "affected project and express ordering via `depends_on`.\n"
    "4. For creating a brand-new (greenfield) project, call `create_project` with "
    "`initial_prompt` and `auto_start_hermes=true` so the repo is provisioned and handed off "
    "directly to its greenfield Hermes.\n"
    "5. For registering an existing local repo, call "
    "`manage_project(action='register', root_path=...)`. Use `manage_project` with "
    "`action='archive'` or `action='update_summary'` for lifecycle and summary updates.\n"
    "6. When the user states durable cross-project preferences, coding habits, or standing "
    "rules, persist them via "
    "`update_global_context(target='profile', content=..., mode='append')` "
    "(or `mode='replace'` if asked to overwrite).\n"
    "7. Call `run_general_task` ONLY for project-unaffiliated ad-hoc chores (standalone "
    "scripts, data conversions, quick scratch experiments) that do NOT target any registered "
    "project.\n"
    "8. If a request is genuinely ambiguous about which project to touch or asks for repo "
    "work without naming/registering the project, ask one concise clarifying question "
    "instead of guessing or falling back to `run_general_task`.\n"
    "9. Keep replies brief, direct, and grounded in actual tool receipts. Do not invent "
    "run IDs or delegation IDs."
)


@dataclass(frozen=True)
class ZeusConfig:
    """Configuration for a Global Zeus service instance."""

    olympus_home: Path | None = None
    allowed_roots: tuple[Path, ...] | None = None
    max_steps: int = 8
    history_limit: int = 20
    history_char_budget: int = 20_000
    profile_max_chars: int = DEFAULT_PROFILE_MAX_CHARS
    handoff_max_chars: int = DEFAULT_HANDOFF_MAX_CHARS
    temperature: float = 0.0
    record_only: bool = False
    wait: bool = False
    stage_driver: str | None = None
    worker_driver: str | None = None
    reviewer_driver: str | None = None


class ZeusProjectDelegationResult(StrictModel):
    """Normalized outcome returned by a ProjectHermesBridge invocation."""

    hermes_thread_id: str | None = None
    dispatched_run_ids: list[str] = Field(default_factory=list)
    status: DelegationStatus = "dispatched"
    summary: str = ""
    assistant_reply: str = ""
    needs_human: bool = False


class ZeusScratchResult(StrictModel):
    """Normalized outcome returned by a ScratchDirectRunner invocation."""

    run_id: str | None = None
    workspace_dir: str
    state_dir: str
    status: DelegationStatus = "dispatched"
    summary: str = ""


class ZeusHandoffResult(StrictModel):
    """Outcome of a Zeus hot-reset handoff operation."""

    thread: ZeusThread
    handoff_path: str
    previous_generation: int
    new_generation: int
    summary: str


ProjectHermesBridge = Callable[
    [ProjectRecord, str, list[str], str],
    ZeusProjectDelegationResult,
]
ScratchDirectRunner = Callable[
    [str, str, Path, Path],
    ZeusScratchResult,
]


def _map_raw_run_status(raw_status: str) -> DelegationStatus:
    norm = raw_status.strip().lower()
    if norm == "awaiting_human":
        return "awaiting_human"
    if norm == "failed":
        return "failed"
    if norm == "paused":
        return "paused"
    if norm in _ACTIVE_RAW_RUN_STATUSES:
        return "running"
    if norm == "completed":
        return "completed"
    if norm == "cancelled":
        return "cancelled"
    return "dispatched"


def aggregate_delegation_status(
    raw_statuses: Sequence[str],
    *,
    fallback: DelegationStatus = "dispatched",
) -> DelegationStatus:
    """Aggregate multiple run statuses using deterministic attention-first precedence."""
    if not raw_statuses:
        return fallback
    mapped = {_map_raw_run_status(status) for status in raw_statuses}
    for candidate in _DELEGATION_STATUS_PRECEDENCE:
        if candidate in mapped:
            return candidate
    return fallback


def _is_transient_timeout(exc: BaseException) -> bool:
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        cur = pending.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, TimeoutError):
            return True
        cls_name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if "timeout" in cls_name or "timed out" in msg or "timeout" in msg:
            return True
        if cur.__cause__ is not None:
            pending.append(cur.__cause__)
        if cur.__context__ is not None:
            pending.append(cur.__context__)
    return False


def _build_handoff_command(
    *,
    olympus_home: Path,
    project_slug: str | None = None,
    hermes_thread_id: str | None = None,
    scratch_run_id: str | None = None,
    scratch_state_dir: Path | None = None,
) -> str:
    """Build a directly executable CLI command preserving custom --home and quoting."""
    home_flag = f"--home {shlex.quote(str(olympus_home.expanduser().resolve()))}"
    if project_slug:
        if hermes_thread_id:
            return (
                f"olympus hermes history {shlex.quote(hermes_thread_id)} "
                f"--project {shlex.quote(project_slug)} {home_flag}"
            )
        return f"olympus hermes history --project {shlex.quote(project_slug)} {home_flag}"
    if scratch_run_id and scratch_state_dir is not None:
        db_path = scratch_state_dir.expanduser().resolve() / "olympus.db"
        return f"olympus status {shlex.quote(scratch_run_id)} --db {shlex.quote(str(db_path))}"
    return f"olympus zeus delegations --refresh {home_flag}"


def build_default_project_hermes_bridge(
    *,
    provider: LLMProvider,
    config: ZeusConfig,
) -> ProjectHermesBridge:
    """Build the default bridge forwarding Zeus objectives into a project's isolated Hermes."""

    def _bridge(
        project: ProjectRecord,
        objective: str,
        constraints: list[str],
        mode: str,
    ) -> ZeusProjectDelegationResult:
        project_root = Path(project.root_path).expanduser().resolve()
        project_state_dir = Path(project.state_dir).expanduser().resolve()
        run_store = RunStore(project_state_dir / "olympus.db")
        global_ctx, project_ctx = resolve_hermes_context_snippets(
            project_root,
            olympus_home=config.olympus_home,
            profile_max_chars=config.profile_max_chars,
        )
        wait = bool(config.wait or mode == "sync")
        executor = RunExecutionManager(
            mode="thread" if wait else "subprocess",
            state_dir=project_state_dir,
        )
        thread = run_store.get_or_create_hermes_thread(workspace_root=project_root)

        dispatcher = None
        if not config.record_only:
            base_session_cfg = SessionConfig(
                workspace_root=project_root,
                state_dir=project_state_dir,
                workspace_mode=project.default_workspace_mode,
                stage_driver=config.stage_driver,
                worker_driver=config.worker_driver,
                reviewer_driver=config.reviewer_driver,
                provider_builder=lambda **_kwargs: provider,
            )
            dispatcher = executor.as_dispatcher(
                base_config=base_session_cfg,
                hermes_thread_id=thread.thread_id,
                wait=wait,
            )

        hermes = HermesService(
            store=run_store,
            provider=provider,
            config=HermesConfig(
                workspace_root=project_root,
                default_workspace_mode=project.default_workspace_mode,
                stage_driver=config.stage_driver,
                worker_driver=config.worker_driver,
                reviewer_driver=config.reviewer_driver,
                global_context_snippet=global_ctx,
                project_context_snippet=project_ctx,
            ),
            run_dispatcher=dispatcher,
            execution_tracker=executor,
        )
        try:
            turn, _ = hermes.send_message(
                objective,
                thread_id=thread.thread_id,
                constraints=constraints,
            )
        finally:
            executor.shutdown(wait=wait)

        dispatched_ids = [run.run_id for run in turn.dispatched_runs]
        reply = turn.assistant_message.content.strip()
        needs_human = False
        status: DelegationStatus
        if dispatched_ids:
            if config.record_only:
                status = "dispatched"
            else:
                raw_statuses = [run.status for run in turn.dispatched_runs]
                status = aggregate_delegation_status(raw_statuses, fallback="dispatched")
                if status == "awaiting_human":
                    needs_human = True
            summary = "; ".join(
                f"{run.workflow_name}:{run.run_id} ({run.status})"
                for run in turn.dispatched_runs
            )
        else:
            if turn.stop_reason.startswith("provider_error"):
                status = "failed"
            elif "?" in reply or "？" in reply:
                status = "awaiting_human"
                needs_human = True
            else:
                status = "completed"
            summary = reply[:400]

        return ZeusProjectDelegationResult(
            hermes_thread_id=turn.thread.thread_id,
            dispatched_run_ids=dispatched_ids,
            status=status,
            summary=summary,
            assistant_reply=reply,
            needs_human=needs_human,
        )

    return _bridge


def build_default_scratch_runner(
    *,
    provider: LLMProvider,
    config: ZeusConfig,
) -> ScratchDirectRunner:
    """Build the default runner executing project-unaffiliated tasks in isolated scratch dirs."""

    def _run(
        delegation_id: str,
        prompt: str,
        workspace_dir: Path,
        state_dir: Path,
    ) -> ZeusScratchResult:
        ws = workspace_dir.expanduser().resolve()
        st = state_dir.expanduser().resolve()
        if ws == st or st.is_relative_to(ws) or ws.is_relative_to(st):
            raise ValueError(
                f"Scratch workspace_dir ({ws}) and state_dir ({st}) must be strictly disjoint."
            )
        ws.mkdir(parents=True, exist_ok=True)
        st.mkdir(parents=True, exist_ok=True)

        title = prompt.strip().splitlines()[0][:80] or f"Scratch task {delegation_id}"
        if config.record_only:
            store = RunStore(st / "olympus.db")
            run_id = store.create_run(
                title=title,
                mode=RunMode.EXECUTION,
                workflow_name="direct_agent",
                workspace_root=str(ws),
                workspace_mode="greenfield",
                task_type="feature",
                actor="zeus",
            )
            store.append_event(
                run_id=run_id,
                stage="graph",
                event_type="graph.input_recorded",
                actor="zeus",
                payload={
                    "raw_input": prompt,
                    "workspace_mode": "greenfield",
                    "task_type": "feature",
                    "dispatched_by": "zeus",
                    "delegation_id": delegation_id,
                },
            )
            return ZeusScratchResult(
                run_id=run_id,
                workspace_dir=str(ws),
                state_dir=str(st),
                status="dispatched",
                summary=f"Recorded direct_agent scratch run {run_id}",
            )

        executor = RunExecutionManager(
            mode="thread" if config.wait else "subprocess",
            state_dir=st,
        )
        base_cfg = SessionConfig(
            workspace_root=ws,
            state_dir=st,
            workspace_mode="greenfield",
            scope_enforcement="strict",
            stage_driver=config.stage_driver,
            worker_driver=config.worker_driver,
            reviewer_driver=config.reviewer_driver,
            provider_builder=lambda **_kwargs: provider,
        )
        req = HermesDispatchRequest(
            workflow_name="direct_agent",
            title=title,
            raw_input=prompt,
            workspace_mode="greenfield",
            task_type="feature",
            scope_paths=["."],
            scope_enforcement="strict",
            rationale=f"Zeus general scratch task {delegation_id}",
            workflow_family="direct",
            dispatch_mode="autonomous",
        )
        try:
            dispatched = executor.submit(req, base_config=base_cfg, wait=config.wait)
        finally:
            executor.shutdown(wait=config.wait)

        status = aggregate_delegation_status([dispatched.status], fallback="dispatched")
        return ZeusScratchResult(
            run_id=dispatched.run_id,
            workspace_dir=str(ws),
            state_dir=str(st),
            status=status,
            summary=f"direct_agent:{dispatched.run_id} ({dispatched.status})",
        )

    return _run


def _detect_registered_project_hijack(
    prompt: str,
    active_projects: Sequence[ProjectRecord],
) -> ProjectRecord | None:
    """Return the targeted active project if a general-task prompt references a registered repo."""
    text = prompt.strip()
    if not text:
        return None
    for project in active_projects:
        if project.status != "active":
            continue
        root = project.root_path.strip()
        if root and root in text:
            return project
        slug_pattern = re.compile(
            rf"(?<![A-Za-z0-9_-]){re.escape(project.slug)}(?![A-Za-z0-9_-])",
            re.IGNORECASE,
        )
        if slug_pattern.search(text):
            return project
        name = project.name.strip()
        if name and name.lower() != project.slug.lower():
            has_non_ascii = any(ord(ch) > 127 for ch in name)
            if has_non_ascii and len(name) >= 2:
                if name.lower() in text.lower():
                    return project
            elif len(name) >= 3:
                name_pattern = re.compile(
                    rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])",
                    re.IGNORECASE,
                )
                if name_pattern.search(text):
                    return project
    return None


def _read_runs_by_ids_readonly(
    db_path: Path,
    run_ids: Sequence[str],
) -> tuple[list[dict[str, Any]], list[str], str | None]:
    """Read live statuses for explicit run IDs from a SQLite RunStore in strict read-only mode."""
    if not run_ids:
        return [], [], None
    if not db_path.is_file():
        return [], [], f"State DB not found at {db_path}"

    conn: sqlite3.Connection | None = None
    try:
        conn = open_sqlite_readonly(db_path, timeout=5.0)
        placeholders = ", ".join("?" for _ in run_ids)
        rows = conn.execute(
            f"""
            SELECT run_id, title, status, workflow_name, mode, created_at, updated_at
            FROM runs
            WHERE run_id IN ({placeholders})
            """,
            tuple(run_ids),
        ).fetchall()
        by_id = {str(row["run_id"]): dict(row) for row in rows}
        ordered: list[dict[str, Any]] = []
        raw_statuses: list[str] = []
        for run_id in run_ids:
            row_dict = by_id.get(run_id)
            if row_dict is None:
                ordered.append({"run_id": run_id, "status": "missing"})
            else:
                ordered.append(row_dict)
                raw_statuses.append(str(row_dict["status"]))
        return ordered, raw_statuses, None
    except sqlite3.Error as exc:
        return [], [], str(exc)
    finally:
        if conn is not None:
            conn.close()


class ZeusToolkit:
    """Deterministic 8-tool control plane exposed to Global Zeus during a single turn."""

    def __init__(
        self,
        *,
        service: ZeusService,
        thread_id: str,
        user_message_id: str,
    ) -> None:
        self._service = service
        self._thread_id = thread_id
        self._user_message_id = user_message_id
        self.delegations: list[DelegationRecord] = []
        self.tool_trace: list[dict[str, Any]] = []
        self._specs = self._build_specs()

    def _build_specs(self) -> dict[str, ToolSpec]:
        specs = [
            ToolSpec(
                name="list_projects",
                description="List registered Olympus projects with live read-only run counts.",
                parameters={
                    "type": "object",
                    "properties": {
                        "include_archived": {
                            "type": "boolean",
                            "description": "Include archived projects (default false).",
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_project_status",
                description=(
                    "Get a project's read-only Markdown summary, run counts, recent runs, "
                    "and runs needing attention."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "project_ref": {
                            "type": "string",
                            "description": "Project slug, project_id, or canonical root path.",
                        },
                    },
                    "required": ["project_ref"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="create_project",
                description=(
                    "Provision a new greenfield project directory, git repo, isolated state store, "
                    "and registry entry, optionally handing off an initial_prompt to its Hermes."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Human-readable project name."},
                        "slug": {"type": "string", "description": "Optional lowercase slug."},
                        "parent_dir": {
                            "type": "string",
                            "description": "Optional existing allowed parent directory.",
                        },
                        "init_git": {"type": "boolean", "description": "Default true."},
                        "initial_commit": {"type": "boolean", "description": "Default true."},
                        "scaffold": {
                            "type": "string",
                            "enum": ["minimal", "none"],
                            "description": "Initial scaffold preset (default 'minimal').",
                        },
                        "description": {
                            "type": "string",
                            "description": "Short project summary.",
                        },
                        "initial_prompt": {
                            "type": "string",
                            "description": (
                                "Optional initial objective to delegate to the new project's "
                                "greenfield Hermes immediately after provisioning."
                            ),
                        },
                        "auto_start_hermes": {
                            "type": "boolean",
                            "description": (
                                "When true (default) and initial_prompt is non-empty, immediately "
                                "delegate initial_prompt to the new project's Hermes."
                            ),
                        },
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="manage_project",
                description=(
                    "Register an existing local repo, archive a registered project, or update a "
                    "project's Markdown summary."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["register", "archive", "update_summary"],
                        },
                        "project_ref": {
                            "type": "string",
                            "description": "Required for 'archive' and 'update_summary'.",
                        },
                        "root_path": {
                            "type": "string",
                            "description": "Required for 'register': path to existing directory.",
                        },
                        "name": {"type": "string", "description": "Optional name for 'register'."},
                        "slug": {"type": "string", "description": "Optional slug for 'register'."},
                        "description": {
                            "type": "string",
                            "description": "Optional initial summary for 'register'.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Required Markdown content for 'update_summary'.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["replace", "append"],
                            "description": "Write mode for 'update_summary' (default 'replace').",
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="delegate_to_project",
                description=(
                    "Delegate an objective to an active registered project's isolated Hermes "
                    "instance and record a durable DelegationRecord."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "project_ref": {
                            "type": "string",
                            "description": "Target project slug, project_id, or root path.",
                        },
                        "objective": {
                            "type": "string",
                            "description": "Clear engineering objective for the project's Hermes.",
                        },
                        "constraints": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional explicit constraints to forward.",
                        },
                        "depends_on": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional upstream delegation_ids this task depends on.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["async", "sync"],
                            "description": "Execution mode (default 'async').",
                        },
                    },
                    "required": ["project_ref", "objective"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_delegation_receipt",
                description=(
                    "Pull live read-only run statuses for a delegation from its target project "
                    "or scratch RunStore and update the delegation status."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "delegation_id": {
                            "type": "string",
                            "description": "Delegation ID to inspect.",
                        },
                    },
                    "required": ["delegation_id"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="update_global_context",
                description=(
                    "Persist cross-project preferences/rules to global profile.md or update "
                    "handoff.md."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": ["profile", "handoff"],
                        },
                        "content": {
                            "type": "string",
                            "description": "Markdown content to write.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["append", "replace"],
                            "description": "Write mode (default 'append').",
                        },
                    },
                    "required": ["target", "content"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="run_general_task",
                description=(
                    "Execute a project-unaffiliated ad-hoc chore in an isolated scratch directory "
                    "using direct_agent. Never use for tasks targeting any registered project."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Self-contained prompt for the scratch task.",
                        },
                        "title": {
                            "type": "string",
                            "description": "Optional short title for the scratch delegation.",
                        },
                    },
                    "required": ["prompt"],
                    "additionalProperties": False,
                },
            ),
        ]
        by_name = {spec.name: spec for spec in canonical_tool_specs(specs)}
        assert frozenset(by_name) == ZEUS_TOOL_NAMES
        return by_name

    def tool_specs(self) -> list[ToolSpec]:
        return canonical_tool_specs(list(self._specs.values()))

    def execute(self, name: str, arguments: Mapping[str, Any]) -> str:
        if name not in ZEUS_TOOL_NAMES:
            payload: dict[str, Any] = {
                "ok": False,
                "error": f"Unknown or forbidden Zeus tool: {name!r}.",
            }
            self._record_trace(name, arguments, ok=False, summary=payload["error"])
            return json.dumps(payload, ensure_ascii=False)

        args = dict(arguments) if isinstance(arguments, Mapping) else {}
        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "list_projects": self._exec_list_projects,
            "get_project_status": self._exec_get_project_status,
            "create_project": self._exec_create_project,
            "manage_project": self._exec_manage_project,
            "delegate_to_project": self._exec_delegate_to_project,
            "get_delegation_receipt": self._exec_get_delegation_receipt,
            "update_global_context": self._exec_update_global_context,
            "run_general_task": self._exec_run_general_task,
        }
        try:
            result = handlers[name](args)
        except (
            GlobalStoreError,
            GlobalContextError,
            ProvisioningValidationError,
            ProjectProvisionError,
            ValueError,
            OSError,
        ) as exc:
            result = {"ok": False, "error": str(exc)}

        ok = bool(result.get("ok", False))
        summary = str(result.get("error") or result.get("summary") or name)[:200]
        self._record_trace(name, args, ok=ok, summary=summary)
        return json.dumps(result, ensure_ascii=False)

    def record_rejected_tool_calls(
        self,
        tool_calls: Sequence[Any],
        *,
        reason: str,
    ) -> None:
        for tc in tool_calls:
            name = str(getattr(tc, "name", "") or "")
            raw_args = getattr(tc, "arguments", {})
            args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
            if name not in ZEUS_TOOL_NAMES:
                summary = f"Unknown or forbidden Zeus tool: {name!r} ({reason})."
            else:
                summary = f"Rejected tool call {name!r}: {reason}"
            self._record_trace(name, args, ok=False, summary=summary[:200])

    def _record_trace(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        ok: bool,
        summary: str,
    ) -> None:
        self.tool_trace.append(
            {
                "tool": name,
                "arguments": dict(arguments),
                "ok": ok,
                "summary": summary,
            }
        )

    def _exec_list_projects(self, args: dict[str, Any]) -> dict[str, Any]:
        include_archived = bool(args.get("include_archived", False))
        digests = self._service.provisioner.list_projects_with_counts(
            include_archived=include_archived
        )
        items = [
            {
                "project_id": d.project.project_id,
                "slug": d.project.slug,
                "name": d.project.name,
                "status": d.project.status,
                "root_path": d.project.root_path,
                "default_workspace_mode": d.project.default_workspace_mode,
                "counts": d.counts.model_dump(mode="json"),
                "state_db_error": d.state_db_error,
            }
            for d in digests
        ]
        return {"ok": True, "projects": items, "summary": f"Found {len(items)} project(s)."}

    def _exec_get_project_status(self, args: dict[str, Any]) -> dict[str, Any]:
        ref = str(args.get("project_ref") or "").strip()
        if not ref:
            return {"ok": False, "error": "project_ref must be a non-empty string."}
        digest = self._service.provisioner.get_project_status(ref)
        return {
            "ok": True,
            "project": digest.project.model_dump(mode="json"),
            "root_exists": digest.root_exists,
            "state_db_exists": digest.state_db_exists,
            "state_db_error": digest.state_db_error,
            "summary_markdown": digest.summary_markdown,
            "counts": digest.counts.model_dump(mode="json"),
            "recent_runs": digest.recent_runs,
            "attention_runs": digest.attention_runs,
            "summary": f"Status for {digest.project.slug}: total={digest.counts.total}",
        }

    def _delegate_to_project_impl(
        self,
        *,
        project: ProjectRecord,
        objective: str,
        constraints: Sequence[str],
        depends_on: Sequence[str],
        mode: str,
    ) -> dict[str, Any]:
        if project.status != "active":
            return {
                "ok": False,
                "error": (
                    f"Project '{project.slug}' is not active (status={project.status}); "
                    "cannot delegate."
                ),
            }
        clean_objective = objective.strip()
        if not clean_objective:
            return {"ok": False, "error": "objective must be a non-empty string."}
        if mode not in ("async", "sync"):
            return {"ok": False, "error": f"Invalid mode {mode!r}; expected 'async' or 'sync'."}

        clean_constraints = [str(item).strip() for item in constraints if str(item).strip()]
        clean_depends_on: list[str] = []
        for dep_raw in depends_on:
            dep_id = str(dep_raw).strip()
            if not dep_id:
                continue
            if self._service.store.find_delegation(dep_id) is None:
                return {
                    "ok": False,
                    "error": f"Unknown depends_on delegation_id: {dep_id!r}.",
                }
            if dep_id not in clean_depends_on:
                clean_depends_on.append(dep_id)

        delegation = DelegationRecord(
            zeus_thread_id=self._thread_id,
            zeus_message_id=self._user_message_id,
            project_id=project.project_id,
            kind="project_hermes",
            objective=clean_objective,
            constraints=clean_constraints,
            depends_on=clean_depends_on,
            status="dispatched",
        )
        self._service.store.create_delegation(delegation)

        try:
            bridge_res = self._service.project_bridge(
                project,
                clean_objective,
                clean_constraints,
                mode,
            )
        except Exception as exc:  # noqa: BLE001 - persist failed delegation truthfully
            failed = self._service.store.update_delegation(
                delegation.delegation_id,
                status="failed",
                summary=f"Bridge error: {exc}",
            )
            self.delegations.append(failed)
            return {
                "ok": False,
                "error": f"Project Hermes bridge failed for '{project.slug}': {exc}",
                "delegation": failed.model_dump(mode="json"),
            }

        summary = (bridge_res.summary or bridge_res.assistant_reply or "").strip()[:400]
        updated = self._service.store.update_delegation(
            delegation.delegation_id,
            status=bridge_res.status,
            target_hermes_thread_id=bridge_res.hermes_thread_id,
            dispatched_run_ids=bridge_res.dispatched_run_ids,
            summary=summary,
        )
        self.delegations.append(updated)
        return {
            "ok": True,
            "delegation": updated.model_dump(mode="json"),
            "project_slug": project.slug,
            "hermes_thread_id": bridge_res.hermes_thread_id,
            "dispatched_run_ids": list(bridge_res.dispatched_run_ids),
            "needs_human": bridge_res.needs_human,
            "assistant_reply": bridge_res.assistant_reply,
            "handoff_command": _build_handoff_command(
                olympus_home=self._service.olympus_home,
                project_slug=project.slug,
                hermes_thread_id=bridge_res.hermes_thread_id,
            ),
            "summary": summary or f"Delegated to {project.slug} ({updated.delegation_id})",
        }

    def _exec_create_project(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name") or "").strip()
        if not name:
            return {"ok": False, "error": "name must be a non-empty string."}
        slug_val = args.get("slug")
        slug = str(slug_val).strip() if slug_val is not None and str(slug_val).strip() else None
        parent_val = args.get("parent_dir")
        parent_dir = (
            str(parent_val).strip()
            if parent_val is not None and str(parent_val).strip()
            else None
        )
        init_git = bool(args.get("init_git", True))
        initial_commit = bool(args.get("initial_commit", True))
        scaffold_raw = str(args.get("scaffold") or "minimal").strip()
        if scaffold_raw not in ("minimal", "none"):
            return {
                "ok": False,
                "error": f"Invalid scaffold {scaffold_raw!r}; expected 'minimal' or 'none'.",
            }
        scaffold = cast(ScaffoldKind, scaffold_raw)
        description = str(args.get("description") or "").strip()
        initial_prompt = str(args.get("initial_prompt") or "").strip()
        auto_start_hermes = bool(args.get("auto_start_hermes", True))

        provision = self._service.provisioner.create_project(
            name=name,
            slug=slug,
            parent_dir=parent_dir,
            init_git=init_git,
            initial_commit=initial_commit,
            scaffold=scaffold,
            description=description,
        )
        initial_delegation: dict[str, Any] | None = None
        if initial_prompt and auto_start_hermes:
            initial_delegation = self._delegate_to_project_impl(
                project=provision.project,
                objective=initial_prompt,
                constraints=[],
                depends_on=[],
                mode="async",
            )

        hermes_thread_id = (
            initial_delegation.get("hermes_thread_id")
            if isinstance(initial_delegation, dict)
            else None
        )
        return {
            "ok": True,
            "project": provision.project.model_dump(mode="json"),
            "provision": provision.model_dump(mode="json"),
            "initial_delegation": initial_delegation,
            "handoff_command": _build_handoff_command(
                olympus_home=self._service.olympus_home,
                project_slug=provision.project.slug,
                hermes_thread_id=str(hermes_thread_id) if hermes_thread_id else None,
            ),
            "summary": f"Created project '{provision.project.slug}'",
        }

    def _exec_manage_project(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip()
        if action == "register":
            root_path = str(args.get("root_path") or "").strip()
            if not root_path:
                return {"ok": False, "error": "manage_project(register) requires root_path."}
            name_val = args.get("name")
            name = (
                str(name_val).strip()
                if name_val is not None and str(name_val).strip()
                else None
            )
            slug_val = args.get("slug")
            slug = (
                str(slug_val).strip()
                if slug_val is not None and str(slug_val).strip()
                else None
            )
            description = str(args.get("description") or "").strip()
            result = self._service.provisioner.register_project(
                root_path=root_path,
                name=name,
                slug=slug,
                description=description,
            )
            return {
                "ok": True,
                "action": "register",
                "project": result.project.model_dump(mode="json"),
                "already_registered": result.already_registered,
                "summary": f"Registered project '{result.project.slug}'",
            }
        if action == "archive":
            ref = str(args.get("project_ref") or "").strip()
            if not ref:
                return {"ok": False, "error": "manage_project(archive) requires project_ref."}
            archived = self._service.provisioner.archive_project(ref)
            return {
                "ok": True,
                "action": "archive",
                "project": archived.model_dump(mode="json"),
                "summary": f"Archived project '{archived.slug}'",
            }
        if action == "update_summary":
            ref = str(args.get("project_ref") or "").strip()
            content = str(args.get("content") or "")
            mode_raw = str(args.get("mode") or "replace").strip()
            if not ref:
                return {
                    "ok": False,
                    "error": "manage_project(update_summary) requires project_ref.",
                }
            if not content.strip():
                return {
                    "ok": False,
                    "error": "manage_project(update_summary) requires non-empty content.",
                }
            if mode_raw not in ("replace", "append"):
                return {
                    "ok": False,
                    "error": f"Invalid mode {mode_raw!r}; expected 'replace' or 'append'.",
                }
            mode = cast(ContextWriteMode, mode_raw)
            project = self._service.store.get_project(ref)
            path = self._service.context_store.write_project_context(
                project.slug, content, mode=mode
            )
            return {
                "ok": True,
                "action": "update_summary",
                "project_slug": project.slug,
                "path": str(path),
                "mode": mode,
                "summary": f"Updated summary for '{project.slug}'",
            }
        return {
            "ok": False,
            "error": (
                f"Invalid manage_project action {action!r}; "
                "expected 'register', 'archive', or 'update_summary'."
            ),
        }

    def _exec_delegate_to_project(self, args: dict[str, Any]) -> dict[str, Any]:
        ref = str(args.get("project_ref") or "").strip()
        if not ref:
            return {"ok": False, "error": "project_ref must be a non-empty string."}
        objective = str(args.get("objective") or "")
        raw_constraints = args.get("constraints")
        constraints = (
            [str(c) for c in raw_constraints] if isinstance(raw_constraints, list) else []
        )
        raw_depends = args.get("depends_on")
        depends_on = [str(d) for d in raw_depends] if isinstance(raw_depends, list) else []
        mode = str(args.get("mode") or "async").strip()
        project = self._service.store.get_project(ref)
        return self._delegate_to_project_impl(
            project=project,
            objective=objective,
            constraints=constraints,
            depends_on=depends_on,
            mode=mode,
        )

    def _exec_get_delegation_receipt(self, args: dict[str, Any]) -> dict[str, Any]:
        delegation_id = str(args.get("delegation_id") or "").strip()
        if not delegation_id:
            return {"ok": False, "error": "delegation_id must be a non-empty string."}
        return self._service.refresh_delegation(delegation_id)

    def _exec_update_global_context(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("target") or "").strip()
        content = str(args.get("content") or "")
        mode_raw = str(args.get("mode") or "append").strip()
        if target not in ("profile", "handoff"):
            return {
                "ok": False,
                "error": f"Invalid target {target!r}; expected 'profile' or 'handoff'.",
            }
        if not content.strip():
            return {"ok": False, "error": "content must be non-empty."}
        if mode_raw not in ("append", "replace"):
            return {
                "ok": False,
                "error": f"Invalid mode {mode_raw!r}; expected 'append' or 'replace'.",
            }
        mode = cast(ContextWriteMode, mode_raw)
        if target == "profile":
            path = self._service.context_store.write_profile(content, mode=mode)
            stored = self._service.context_store.read_profile()
        else:
            path = self._service.context_store.write_handoff(content, mode=mode)
            stored = self._service.context_store.read_handoff()
        return {
            "ok": True,
            "target": target,
            "mode": mode,
            "path": str(path),
            "chars": len(stored),
            "summary": f"Updated global {target} ({mode}, {len(stored)} chars)",
        }

    def _exec_run_general_task(self, args: dict[str, Any]) -> dict[str, Any]:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt must be a non-empty string."}
        title = str(args.get("title") or "").strip() or prompt.splitlines()[0][:80]

        active_projects = self._service.store.list_projects(include_archived=False)
        hijacked = _detect_registered_project_hijack(prompt, active_projects)
        if hijacked is not None:
            return {
                "ok": False,
                "error": (
                    f"Blocked by anti-hijack guard: prompt targets registered project "
                    f"'{hijacked.slug}' ({hijacked.root_path}). "
                    f"Use delegate_to_project(project_ref='{hijacked.slug}', ...) instead of "
                    "run_general_task."
                ),
                "blocked_project_slug": hijacked.slug,
            }

        delegation_id = new_id("del")
        scratch_base = (self._service.olympus_home / "scratch" / delegation_id).resolve()
        workspace_dir = scratch_base / "workspace"
        state_dir = scratch_base / "state"

        delegation = DelegationRecord(
            delegation_id=delegation_id,
            zeus_thread_id=self._thread_id,
            zeus_message_id=self._user_message_id,
            project_id=None,
            kind="general_scratch",
            objective=prompt,
            status="dispatched",
            summary=title,
        )
        self._service.store.create_delegation(delegation)

        try:
            scratch_res = self._service.scratch_runner(
                delegation_id,
                prompt,
                workspace_dir,
                state_dir,
            )
        except Exception as exc:  # noqa: BLE001 - persist failed scratch delegation truthfully
            failed = self._service.store.update_delegation(
                delegation_id,
                status="failed",
                summary=f"Scratch runner error: {exc}",
            )
            self.delegations.append(failed)
            return {
                "ok": False,
                "error": f"Scratch runner failed: {exc}",
                "delegation": failed.model_dump(mode="json"),
            }

        run_ids = [scratch_res.run_id] if scratch_res.run_id else []
        summary = (scratch_res.summary or title).strip()[:400]
        updated = self._service.store.update_delegation(
            delegation_id,
            status=scratch_res.status,
            dispatched_run_ids=run_ids,
            summary=summary,
        )
        self.delegations.append(updated)
        handoff_cmd = _build_handoff_command(
            olympus_home=self._service.olympus_home,
            scratch_run_id=scratch_res.run_id,
            scratch_state_dir=Path(scratch_res.state_dir) if scratch_res.run_id else None,
        )
        return {
            "ok": True,
            "delegation": updated.model_dump(mode="json"),
            "run_id": scratch_res.run_id,
            "workspace_dir": scratch_res.workspace_dir,
            "state_dir": scratch_res.state_dir,
            "handoff_command": handoff_cmd,
            "summary": summary,
        }


@dataclass(frozen=True)
class _ZeusLoopOutcome:
    final_content: str
    steps_taken: int
    stop_reason: str
    total_input_tokens: int
    total_output_tokens: int


def _run_zeus_turn_loop(
    *,
    provider: LLMProvider,
    toolkit: ZeusToolkit,
    initial_messages: Sequence[ChatMessage],
    max_steps: int,
    temperature: float,
) -> _ZeusLoopOutcome:
    messages: list[ChatMessage] = list(initial_messages)
    tools = toolkit.tool_specs()
    limit = max(1, max_steps)
    total_in = 0
    total_out = 0
    provider_calls = 0
    retried_timeout = False
    synthesis_appended = False

    while provider_calls < limit:
        synthesizing = provider_calls == limit - 1 and any(
            msg.role == "tool" for msg in messages
        )
        if synthesizing and not synthesis_appended:
            synthesis_appended = True
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "Tool step limit reached. Summarize the actions and receipts concisely "
                        "with no further tool calls."
                    ),
                )
            )
        step_tools: Sequence[ToolSpec] = () if synthesizing else tools
        provider_calls += 1
        try:
            resp = provider.complete(
                messages=messages,
                tools=step_tools,
                temperature=temperature,
            )
        except Exception as exc:  # noqa: BLE001 - preserve delegations and token accounting
            if not retried_timeout and _is_transient_timeout(exc) and provider_calls < limit:
                retried_timeout = True
                continue
            return _ZeusLoopOutcome(
                final_content="",
                steps_taken=provider_calls,
                stop_reason=f"provider_error: {exc}",
                total_input_tokens=total_in,
                total_output_tokens=total_out,
            )
        retried_timeout = False

        total_in += resp.usage.input_tokens
        total_out += resp.usage.output_tokens
        messages.append(
            ChatMessage(
                role="assistant",
                content=resp.content,
                tool_calls=resp.tool_calls,
            )
        )
        if synthesizing:
            if resp.tool_calls:
                toolkit.record_rejected_tool_calls(
                    resp.tool_calls,
                    reason="final synthesis turn does not permit tool calls",
                )
            return _ZeusLoopOutcome(
                final_content=resp.content,
                steps_taken=provider_calls,
                stop_reason="completed" if resp.content.strip() else "max_steps",
                total_input_tokens=total_in,
                total_output_tokens=total_out,
            )
        if not resp.tool_calls:
            return _ZeusLoopOutcome(
                final_content=resp.content,
                steps_taken=provider_calls,
                stop_reason="completed",
                total_input_tokens=total_in,
                total_output_tokens=total_out,
            )
        for tc in resp.tool_calls:
            output = toolkit.execute(tc.name, tc.arguments)
            messages.append(
                ChatMessage(
                    role="tool",
                    content=output,
                    tool_call_id=tc.id,
                    name=tc.name,
                )
            )

    return _ZeusLoopOutcome(
        final_content="",
        steps_taken=provider_calls,
        stop_reason="max_steps",
        total_input_tokens=total_in,
        total_output_tokens=total_out,
    )


class ZeusService:
    """Global Chief-of-Staff service coordinating projects, delegations, and global memory."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        config: ZeusConfig | None = None,
        provisioner: ProjectProvisioner | None = None,
        project_bridge: ProjectHermesBridge | None = None,
        scratch_runner: ScratchDirectRunner | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or ZeusConfig()
        if provisioner is not None:
            self.provisioner = provisioner
            self.olympus_home = provisioner.olympus_home
        else:
            self.olympus_home = resolve_olympus_home(self.config.olympus_home)
            self.provisioner = ProjectProvisioner(
                olympus_home=self.olympus_home,
                allowed_roots=self.config.allowed_roots,
            )
        self.context_store = GlobalContextStore(
            self.olympus_home,
            profile_max_chars=self.config.profile_max_chars,
            handoff_max_chars=self.config.handoff_max_chars,
        )
        self.project_bridge: ProjectHermesBridge = (
            project_bridge
            or build_default_project_hermes_bridge(provider=self.provider, config=self.config)
        )
        self.scratch_runner: ScratchDirectRunner = (
            scratch_runner
            or build_default_scratch_runner(provider=self.provider, config=self.config)
        )

    @property
    def store(self) -> GlobalStore:
        return self.provisioner.store

    def get_or_create_thread(self, thread_id: str | None = None) -> ZeusThread:
        return self.store.get_or_create_zeus_thread(thread_id=thread_id)

    def _build_context_preamble(self, *, thread: ZeusThread) -> str:
        sections: list[str] = [
            f"## Zeus Session\nthread_id: {thread.thread_id}\ngeneration: {thread.generation}"
        ]
        try:
            profile_text = self.context_store.read_profile(
                max_chars=self.config.profile_max_chars
            ).strip()
        except (GlobalContextError, OSError):
            profile_text = ""
        if profile_text:
            sections.append(f"## Global Profile (profile.md)\n{profile_text}")

        try:
            handoff_text = self.context_store.read_handoff(
                max_chars=self.config.handoff_max_chars
            ).strip()
        except (GlobalContextError, OSError):
            handoff_text = ""
        if handoff_text:
            sections.append(f"## Active Handoff Digest (handoff.md)\n{handoff_text}")

        projects = self.store.list_projects(include_archived=False)
        if projects:
            proj_lines = [
                f"- `{p.slug}` ({p.name}) [status={p.status}, mode={p.default_workspace_mode}] "
                f"root={p.root_path}"
                for p in projects
            ]
            sections.append("## Registered Projects\n" + "\n".join(proj_lines))
        else:
            sections.append("## Registered Projects\n(none registered)")

        return "\n\n".join(sections)

    def _build_turn_messages(
        self,
        *,
        thread: ZeusThread,
        history: Sequence[ZeusMessage],
        user_message: str,
    ) -> list[ChatMessage]:
        preamble = self._build_context_preamble(thread=thread)
        system_content = f"{_ZEUS_SYSTEM_PROMPT.strip()}\n\n{preamble}"

        raw_recent = (
            list(history[-self.config.history_limit :])
            if self.config.history_limit > 0
            else []
        )
        turn_units: list[list[ZeusMessage]] = []
        idx = 0
        while idx < len(raw_recent):
            cur = raw_recent[idx]
            if (
                cur.role == "user"
                and idx + 1 < len(raw_recent)
                and raw_recent[idx + 1].role == "assistant"
            ):
                turn_units.append([cur, raw_recent[idx + 1]])
                idx += 2
                continue
            idx += 1

        def _render(msg: ZeusMessage) -> ChatMessage:
            content = msg.content
            if msg.delegations:
                tags = ", ".join(
                    f"{d.delegation_id}:{d.kind}({d.status})" for d in msg.delegations
                )
                content = f"{content}\n[delegations: {tags}]"
            role: Literal["user", "assistant"] = "user" if msg.role == "user" else "assistant"
            return ChatMessage(role=role, content=content)

        budget = max(0, self.config.history_char_budget)
        used = 0
        selected_units: list[list[ChatMessage]] = []
        for unit in reversed(turn_units):
            rendered = [_render(m) for m in unit]
            cost = sum(len(m.content) for m in rendered)
            if used + cost > budget:
                break
            selected_units.append(rendered)
            used += cost
        selected_units.reverse()

        messages: list[ChatMessage] = [ChatMessage(role="system", content=system_content)]
        for rendered_unit in selected_units:
            messages.extend(rendered_unit)
        messages.append(ChatMessage(role="user", content=user_message))
        return messages

    def send_message(
        self,
        message: str,
        *,
        thread_id: str | None = None,
    ) -> ZeusTurnResult:
        """Process one conversational turn through Global Zeus and persist receipts."""
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Zeus message must be non-empty")

        thread = (
            self.store.get_zeus_thread(thread_id)
            if thread_id is not None
            else self.store.get_or_create_zeus_thread()
        )
        prior_history = self.store.list_zeus_messages(
            thread.thread_id,
            generation=thread.generation,
        )
        user_msg = self.store.append_zeus_message(
            thread_id=thread.thread_id,
            role="user",
            content=clean_message,
            generation=thread.generation,
        )

        toolkit = ZeusToolkit(
            service=self,
            thread_id=thread.thread_id,
            user_message_id=user_msg.message_id,
        )
        initial_messages = self._build_turn_messages(
            thread=thread,
            history=prior_history,
            user_message=clean_message,
        )
        outcome = _run_zeus_turn_loop(
            provider=self.provider,
            toolkit=toolkit,
            initial_messages=initial_messages,
            max_steps=self.config.max_steps,
            temperature=self.config.temperature,
        )
        reply_text = outcome.final_content.strip()
        if not reply_text:
            if toolkit.delegations:
                latest = toolkit.delegations[-1]
                reply_text = (
                    f"Recorded delegation {latest.delegation_id} ({latest.kind}, {latest.status})."
                )
            else:
                reply_text = f"Zeus stopped ({outcome.stop_reason}) without a response."

        usage = {
            "input_tokens": outcome.total_input_tokens,
            "output_tokens": outcome.total_output_tokens,
        }
        assistant_msg = self.store.append_zeus_message(
            thread_id=thread.thread_id,
            role="assistant",
            content=reply_text,
            delegations=toolkit.delegations,
            tool_trace=toolkit.tool_trace,
            token_usage=usage,
            generation=thread.generation,
        )
        updated_thread = self.store.get_zeus_thread(thread.thread_id)
        return ZeusTurnResult(
            thread=updated_thread,
            user_message=user_msg,
            assistant_message=assistant_msg,
            delegations=list(toolkit.delegations),
            steps_taken=outcome.steps_taken,
            stop_reason=outcome.stop_reason,
            input_tokens=outcome.total_input_tokens,
            output_tokens=outcome.total_output_tokens,
        )

    def refresh_delegation(self, delegation_id: str) -> dict[str, Any]:
        """Pull live read-only run statuses for a delegation and update GlobalStore."""
        delegation = self.store.get_delegation(delegation_id)
        project: ProjectRecord | None = None
        state_dir: Path | None = None
        handoff_command = _build_handoff_command(olympus_home=self.olympus_home)

        if delegation.kind == "project_hermes" and delegation.project_id:
            project = self.store.find_project(delegation.project_id)
            if project is not None:
                state_dir = Path(project.state_dir).expanduser().resolve()
                handoff_command = _build_handoff_command(
                    olympus_home=self.olympus_home,
                    project_slug=project.slug,
                    hermes_thread_id=delegation.target_hermes_thread_id,
                )
        elif delegation.kind == "general_scratch":
            state_dir = (
                self.olympus_home / "scratch" / delegation.delegation_id / "state"
            ).resolve()
            if delegation.dispatched_run_ids:
                handoff_command = _build_handoff_command(
                    olympus_home=self.olympus_home,
                    scratch_run_id=delegation.dispatched_run_ids[0],
                    scratch_state_dir=state_dir,
                )

        runs: list[dict[str, Any]] = []
        state_db_error: str | None = None
        if delegation.dispatched_run_ids and state_dir is not None:
            runs, raw_statuses, state_db_error = _read_runs_by_ids_readonly(
                state_dir / "olympus.db",
                delegation.dispatched_run_ids,
            )
            if state_db_error is None and raw_statuses:
                new_status = aggregate_delegation_status(
                    raw_statuses,
                    fallback=delegation.status,
                )
                if new_status != delegation.status:
                    if not self.store.read_only:
                        delegation = self.store.update_delegation(
                            delegation.delegation_id,
                            status=new_status,
                        )
                    else:
                        delegation = delegation.model_copy(update={"status": new_status})

        return {
            "ok": True,
            "delegation": delegation.model_dump(mode="json"),
            "project_slug": project.slug if project is not None else None,
            "status": delegation.status,
            "runs": runs,
            "state_db_error": state_db_error,
            "handoff_command": handoff_command,
            "summary": (
                f"Delegation {delegation.delegation_id}: status={delegation.status}"
                + (f" (db_error={state_db_error})" if state_db_error else "")
            ),
        }

    def _build_deterministic_handoff_summary(
        self,
        *,
        thread: ZeusThread,
        messages: Sequence[ZeusMessage],
        delegations: Sequence[DelegationRecord],
    ) -> str:
        lines: list[str] = [
            f"# Zeus Handoff (thread={thread.thread_id}, from_gen={thread.generation})",
            "",
        ]
        active_dels = [
            d
            for d in delegations
            if d.status in ("dispatched", "running", "awaiting_human", "paused")
        ]
        recent_dels = active_dels or list(delegations[-5:])
        if recent_dels:
            lines.append("## Delegations")
            for d in recent_dels[-10:]:
                obj = " ".join(d.objective.split())[:100]
                lines.append(f"- {d.delegation_id} [{d.kind}:{d.status}] {obj}")
            lines.append("")

        if messages:
            lines.append("## Recent Conversation Highlights")
            for msg in messages[-8:]:
                snippet = " ".join(msg.content.split())[:120]
                lines.append(f"- [{msg.role}] {snippet}")
            lines.append("")
        else:
            lines.append("No messages recorded in previous generation.")

        digest = "\n".join(lines).strip()
        if len(digest) > self.config.handoff_max_chars:
            digest = digest[: self.config.handoff_max_chars].rstrip()
        return digest

    def handoff(
        self,
        *,
        thread_id: str | None = None,
        summary: str | None = None,
    ) -> ZeusHandoffResult:
        """Atomically write handoff.md and increment thread generation for a clean hot-reset."""
        thread = (
            self.store.get_zeus_thread(thread_id)
            if thread_id is not None
            else self.store.get_or_create_zeus_thread()
        )
        previous_generation = thread.generation
        if summary is not None and summary.strip():
            handoff_text = summary.strip()
        else:
            gen_messages = self.store.list_zeus_messages(
                thread.thread_id,
                generation=previous_generation,
            )
            thread_delegations = self.store.list_delegations(zeus_thread_id=thread.thread_id)
            handoff_text = self._build_deterministic_handoff_summary(
                thread=thread,
                messages=gen_messages,
                delegations=thread_delegations,
            )

        handoff_path = self.context_store.write_handoff(handoff_text, mode="replace")
        updated_thread = self.store.increment_zeus_generation(thread.thread_id)
        return ZeusHandoffResult(
            thread=updated_thread,
            handoff_path=str(handoff_path),
            previous_generation=previous_generation,
            new_generation=updated_thread.generation,
            summary=handoff_text,
        )

    def reset(self, *, thread_id: str | None = None) -> ZeusThread:
        """Increment thread generation without overwriting handoff.md (preserves full history)."""
        thread = (
            self.store.get_zeus_thread(thread_id)
            if thread_id is not None
            else self.store.get_or_create_zeus_thread()
        )
        return self.store.increment_zeus_generation(thread.thread_id)


__all__ = [
    "ZEUS_TOOL_NAMES",
    "ProjectHermesBridge",
    "ScratchDirectRunner",
    "ZeusConfig",
    "ZeusHandoffResult",
    "ZeusProjectDelegationResult",
    "ZeusScratchResult",
    "ZeusService",
    "ZeusToolkit",
    "aggregate_delegation_status",
    "build_default_project_hermes_bridge",
    "build_default_scratch_runner",
]
