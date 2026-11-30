"""Zeus: workspace-scoped, read-only Chief-of-Staff master intake agent and router.

Zeus mirrors the T3 Chief-of-Staff workflow natively inside Olympus4SWE:
- Strictly read-only workspace inspection (``write_scope=[]``, zero write/bash tools)
- Dynamic manifest discovery over builtin and custom YAML workflows
- Deterministic control-plane boundary on ``dispatch_run`` (workflow registry,
  reachable-node capability checks, caller-locked ``spec_only`` & ``HillclimbConfig``
  authority, and symlink-safe ``scope_paths`` validation)
- Workspace-scoped persistent threads and messages stored in ``RunStore`` with
  generation-fenced turn commits for CLI, headless sessions, evals, and Phase 2 Web UI
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import Field, ValidationError

from olympus.core.contracts import (
    HillclimbConfig,
    RunMode,
    StrictModel,
    TaskStatus,
    ZeusDispatchedRun,
    ZeusDispatchMode,
    ZeusMessage,
    ZeusThread,
    ZeusTurnResult,
)
from olympus.core.store import ConcurrencyConflictError, NotFoundError, RunStore
from olympus.graph.loader import (
    WorkflowDefinition,
    list_builtin_workflows,
    load_workflow,
)
from olympus.providers.base import LLMProvider, ToolSpec
from olympus.providers.types import ChatMessage
from olympus.tools.aci import WorkspaceToolkit

WorkspaceModeName = Literal["brownfield", "greenfield", "spec_only"]
TaskTypeName = Literal["feature", "fix", "refactor", "blueprint"]

_READ_ONLY_WORKSPACE_TOOLS: frozenset[str] = frozenset(
    {"read_file", "glob_files", "grep_files"}
)
_ZEUS_CONTROL_TOOLS: frozenset[str] = frozenset(
    {"list_workflows", "dispatch_run", "list_runs", "get_run_receipt"}
)
_ALLOWED_ZEUS_TOOLS: frozenset[str] = _READ_ONLY_WORKSPACE_TOOLS | _ZEUS_CONTROL_TOOLS
_MUTATING_STOP_AFTERS: frozenset[str] = frozenset({"execute", "verify"})
_MUTATING_NODE_TYPES: frozenset[str] = frozenset(
    {
        "execute_task_dag",
        "build_direct",
        "hygiene_pass",
        "arena_race",
        "hillclimb_loop",
    }
)
_WORKSPACE_NODE_TYPES: frozenset[str] = _MUTATING_NODE_TYPES | frozenset(
    {
        "explore_reproduce",
        "architect_sketch",
        "interrogate_review",
        "verify_surface",
    }
)

_ZEUS_SYSTEM_PROMPT = """You are Zeus, the Chief of Staff (master intake and routing agent) for
Olympus4SWE.

## Hard Rules
1. You are STRICTLY READ-ONLY. Never attempt to edit files or run shell commands. Your job is to
   inspect context quickly, scope the task clearly, choose the right workflow, and dispatch or
   clarify.
2. When a workspace is bound and the user asks about existing code, bugs, refactors, or
   performance, do 1-3 targeted read-only lookups (`glob_files` / `grep_files` / `read_file`) first
   so your `dispatch_run` brief names real `scope_paths`, root-cause clues, and concrete acceptance
   criteria.
3. Never guess or fabricate workflow names or required configs. Always follow the workflow manifest
   catalog.
4. Distinguish route/prerequisite ambiguity from product/domain ambiguity:
   - If the user's product vision is vague or 0-to-1 greenfield (e.g., "build a multi-tenant
     billing platform" or "build a perfect SWE system"), the route IS clear: dispatch
     `full_sdlc_tdd` (or `product_blueprint` if they only want a spec/plan without code writes) so
     downstream Stage 1 Align handles domain clarification. Do NOT stall asking product questions.
   - If the user's intent crosses the read-only vs. code-mutation boundary ambiguously (e.g.,
     "login returns 500, take a look" without saying whether to only diagnose or also fix), ask ONE
     concise clarifying question instead of mutating code prematurely.
   - If `pstack_hillclimb` fits (measurable scalar performance optimization) but the user has not
     provided a frozen benchmark script / metric command / regex (`hillclimb_config`), do NOT
     invent them. Ask the user for the benchmark details or offer to dispatch `pstack_craft`.
   - Only dispatch `pstack_arena` (multi-worktree competitive race, high token cost) when the user
     asks for competing approaches, architectural bake-offs, or grafting the best ideas across
     implementations; otherwise prefer `pstack_craft` or ask first.
5. Two dispatch modes:
   - Autonomous delivery (`investigate`, `repo_fast_patch`, `pstack_bugfix`, `pstack_craft`,
     `pstack_hillclimb`, `pstack_arena`): pack exact `scope_paths`, root-cause clues, and
     verification criteria into `raw_input`, call `dispatch_run`, and summarize the dispatched run.
   - Collaborative handoff (`full_sdlc_tdd`, `product_blueprint`): pack your read-only findings
     into `raw_input`, call `dispatch_run`, and hand the run card back to the user to align
     directly with the gated workflow.
6. Reply concisely in the user's language (Chinese if the user writes Chinese, English if the user
   writes English). When you dispatch a run, clearly state the chosen workflow, scoped files,
   acceptance expectations, and returned run ID.
"""


class ZeusDispatchRequest(StrictModel):
    """Validated dispatch payload produced by Zeus's ``dispatch_run`` tool."""

    workflow_name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    raw_input: str = Field(min_length=1)
    scope_paths: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    workspace_mode: WorkspaceModeName = "brownfield"
    task_type: TaskTypeName = "feature"
    base_ref: str | None = None
    hillclimb_config: dict[str, Any] | None = None
    rationale: str = ""
    workflow_family: str = "sdlc"
    dispatch_mode: ZeusDispatchMode = "autonomous"
    turn_fence: tuple[str, int, int] | None = None


ZeusRunDispatcher = Callable[[ZeusDispatchRequest], ZeusDispatchedRun]


@dataclass(frozen=True)
class ZeusConfig:
    """Configuration for a workspace-scoped Zeus service instance."""

    workspace_root: Path | None = None
    workspace_id: str | None = None
    max_steps: int = 8
    history_limit: int = 20
    history_char_budget: int = 24_000
    custom_workflows: tuple[Path, ...] = ()
    default_workspace_mode: WorkspaceModeName = "brownfield"
    default_base_ref: str | None = None
    temperature: float = 0.0
    max_dispatches_per_turn: int | None = None
    require_explicit_hillclimb_config: bool = False


def _reachable_nodes(definition: WorkflowDefinition) -> list[Any]:
    by_name = {node.name: node for node in definition.nodes}
    outgoing: dict[str, list[str]] = {}
    for edge in definition.edges:
        outgoing.setdefault(edge.source, []).append(edge.target)
    for router in definition.routers:
        targets = [*router.rules.values(), router.default]
        outgoing.setdefault(router.at, []).extend(targets)
    for node in definition.nodes:
        if node.on_error:
            outgoing.setdefault(node.name, []).append(node.on_error)

    seeds = outgoing.get("START") or ([definition.nodes[0].name] if definition.nodes else [])
    visited: set[str] = set()
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in by_name:
            continue
        visited.add(cur)
        stack.extend(outgoing.get(cur, ()))
    return [node for node in definition.nodes if node.name in visited]


def _workflow_requires_hillclimb_config(definition: WorkflowDefinition) -> bool:
    return any(node.type == "hillclimb_loop" for node in _reachable_nodes(definition))


def _workflow_mutates_workspace(definition: WorkflowDefinition) -> bool:
    # Reachable mutating nodes always win over a misleading descriptive autonomy label.
    if any(node.type in _MUTATING_NODE_TYPES for node in _reachable_nodes(definition)):
        return True
    if definition.autonomy == "read_only":
        return False
    return definition.stop_after in _MUTATING_STOP_AFTERS


def _workflow_requires_workspace(definition: WorkflowDefinition) -> bool:
    if _workflow_mutates_workspace(definition):
        return True
    return any(node.type in _WORKSPACE_NODE_TYPES for node in _reachable_nodes(definition))


def _workflow_dispatch_mode(definition: WorkflowDefinition) -> ZeusDispatchMode:
    return "collaborative" if definition.autonomy == "gated" else "autonomous"


def load_workflow_catalog(
    custom_workflows: Sequence[Path] = (),
) -> dict[str, WorkflowDefinition]:
    """Load all builtin YAML workflows plus any registered custom YAML templates."""
    catalog: dict[str, WorkflowDefinition] = {}
    for name in list_builtin_workflows():
        definition = load_workflow(name)
        catalog[definition.name] = definition
    for path in custom_workflows:
        definition = load_workflow(path)
        catalog[definition.name] = definition
    return catalog


def summarize_workflow_catalog(
    catalog: Mapping[str, WorkflowDefinition],
) -> list[dict[str, Any]]:
    """Render deterministic manifest metadata exposed to Zeus and Web/CLI callers."""
    entries: list[dict[str, Any]] = []
    for name in sorted(catalog):
        definition = catalog[name]
        entries.append(
            {
                "name": definition.name,
                "family": definition.family,
                "autonomy": definition.autonomy,
                "stop_after": definition.stop_after,
                "topology": definition.topology,
                "dispatch_mode": _workflow_dispatch_mode(definition),
                "mutates_workspace": _workflow_mutates_workspace(definition),
                "requires_workspace": _workflow_requires_workspace(definition),
                "requires_hillclimb_config": _workflow_requires_hillclimb_config(definition),
                "applicable_scenarios": list(definition.applicable_scenarios),
                "anti_patterns": list(definition.anti_patterns),
                "description": definition.description,
            }
        )
    return entries


def _normalize_single_repo_path(
    raw_text: str,
    *,
    field_name: str,
    workspace_root: Path | None,
) -> tuple[str | None, str | None]:
    text = raw_text.strip()
    if not text:
        return None, None
    candidate = Path(text)
    root_resolved = workspace_root.resolve() if workspace_root is not None else None
    if candidate.is_absolute():
        if ".." in candidate.parts:
            return None, f"{field_name} entry '{text}' must not contain '..' segments."
        if root_resolved is None:
            return (
                None,
                f"{field_name} entry '{text}' must be relative when no workspace is bound.",
            )
        try:
            rel = candidate.resolve().relative_to(root_resolved).as_posix()
        except ValueError:
            return None, f"{field_name} entry '{text}' escapes workspace root '{root_resolved}'."
        return (None if rel == "." else rel), None

    posix = text.replace("\\", "/")
    while posix.startswith("./"):
        posix = posix[2:]
    posix = posix.rstrip("/")
    if not posix or posix == ".":
        return None, None
    parts = PurePosixPath(posix).parts
    if ".." in parts or (parts and parts[0] == "/"):
        return None, f"{field_name} entry '{text}' must not traverse outside workspace root."

    if root_resolved is not None:
        resolved = (root_resolved / posix).resolve()
        try:
            rel = resolved.relative_to(root_resolved).as_posix()
        except ValueError:
            return None, f"{field_name} entry '{text}' escapes workspace root '{root_resolved}'."
        return (None if rel == "." else rel), None

    return posix, None


def _normalize_scope_paths(
    raw_paths: Any,
    *,
    workspace_root: Path | None,
) -> tuple[list[str], str | None]:
    if raw_paths is None:
        return [], None
    if not isinstance(raw_paths, list):
        return [], "scope_paths must be a list of repo-relative file or directory paths."
    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_paths:
        clean, err = _normalize_single_repo_path(
            str(item),
            field_name="scope_paths",
            workspace_root=workspace_root,
        )
        if err is not None:
            return [], err
        if clean and clean not in seen:
            seen.add(clean)
            normalized.append(clean)
    return normalized, None


def _validate_hillclimb_workspace_paths(
    config: HillclimbConfig,
    *,
    workspace_root: Path | None,
) -> str | None:
    if workspace_root is None:
        return "pstack_hillclimb requires a bound workspace."
    root_resolved = workspace_root.resolve()
    for path_str in config.frozen_harness_paths:
        clean, err = _normalize_single_repo_path(
            path_str,
            field_name="frozen_harness_paths",
            workspace_root=root_resolved,
        )
        if err is not None or not clean:
            return err or f"Invalid frozen_harness_paths entry '{path_str}'."
        resolved = (root_resolved / clean).resolve()
        if not resolved.is_file():
            return (
                f"frozen_harness_paths entry '{clean}' does not exist as a file in workspace. "
                "Do not fabricate benchmark paths; ask the user for the real benchmark script "
                "or dispatch 'pstack_craft' instead."
            )
    for path_str in config.write_scope:
        clean, err = _normalize_single_repo_path(
            path_str,
            field_name="write_scope",
            workspace_root=root_resolved,
        )
        if err is not None or not clean:
            return err or f"Invalid write_scope entry '{path_str}'."
    return None


def _default_task_type(definition: WorkflowDefinition) -> TaskTypeName:
    if definition.stop_after in ("goal", "design", "plan"):
        return "blueprint"
    if definition.name in ("pstack_bugfix", "repo_fast_patch"):
        return "fix"
    if definition.name in ("pstack_arena", "pstack_hillclimb"):
        return "refactor"
    return "feature"


def _extract_receipt_evidence(snap: Mapping[str, Any], events: Sequence[Any]) -> dict[str, Any]:
    changed_files: list[str] = []
    seen_files: set[str] = set()

    def _add_files(items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            cleaned = str(item).strip()
            if cleaned and cleaned not in seen_files:
                seen_files.add(cleaned)
                changed_files.append(cleaned)

    plan = snap.get("plan")
    accepted_tasks = 0
    failed_tasks = 0
    blocked_tasks = 0
    total_tasks = 0
    if plan is not None:
        tasks = getattr(plan, "tasks", ())
        total_tasks = len(tasks)
        for task in tasks:
            if task.status == TaskStatus.ACCEPTED:
                accepted_tasks += 1
                _add_files(list(task.write_scope))
            elif task.status == TaskStatus.FAILED:
                failed_tasks += 1
            elif task.status == TaskStatus.BLOCKED:
                blocked_tasks += 1

    latest_verification: dict[str, Any] | None = None
    latest_completion: dict[str, Any] | None = None
    for ev in events:
        payload = ev.payload if isinstance(ev.payload, Mapping) else {}
        for key in (
            "changed_paths",
            "applied_paths",
            "changed_files",
            "modified_files",
            "promoted_files",
        ):
            _add_files(payload.get(key))
        summary = {
            k: payload[k]
            for k in (
                "status",
                "passed",
                "check_count",
                "summary",
                "best_metric",
                "baseline_metric",
                "stopped_reason",
                "winner",
                "workflow",
            )
            if k in payload
        }
        if ev.event_type in (
            "craft.verify_recorded",
            "craft.investigation_report_recorded",
            "hillclimb.completed",
            "arena.judged",
            "arena.grafted",
            "task.accepted",
            "task.verified",
        ):
            latest_verification = {
                "event_type": ev.event_type,
                "stage": ev.stage,
                "seq": ev.event_seq,
                "summary": summary,
            }
        elif ev.event_type in ("session.completed", "craft.build_completed"):
            latest_completion = {
                "event_type": ev.event_type,
                "stage": ev.stage,
                "seq": ev.event_seq,
                "summary": summary,
            }

    return {
        "changed_files": changed_files[:50],
        "verification_summary": {
            "total_tasks": total_tasks,
            "accepted_tasks": accepted_tasks,
            "failed_tasks": failed_tasks,
            "blocked_tasks": blocked_tasks,
            "latest_verification": latest_verification,
            "latest_completion": latest_completion,
        },
    }


class ZeusToolkit:
    """Read-only workspace tools composed with Zeus's 4 deterministic control tools."""

    def __init__(
        self,
        *,
        store: RunStore,
        catalog: Mapping[str, WorkflowDefinition],
        run_dispatcher: ZeusRunDispatcher,
        workspace_root: Path | None = None,
        workspace_id: str | None = None,
        default_workspace_mode: WorkspaceModeName = "brownfield",
        default_base_ref: str | None = None,
        inherited_constraints: Sequence[str] = (),
        default_hillclimb_config: Mapping[str, Any] | None = None,
        max_dispatches_per_turn: int | None = None,
        require_explicit_hillclimb_config: bool = False,
        freshness_check: Callable[[], None] | None = None,
        turn_fence: tuple[str, int, int] | None = None,
    ) -> None:
        self.store = store
        self.catalog = dict(catalog)
        self.run_dispatcher = run_dispatcher
        self.workspace_root = workspace_root.resolve() if workspace_root is not None else None
        self.workspace_id = workspace_id
        self.default_workspace_mode = default_workspace_mode
        self.default_base_ref = default_base_ref
        self.inherited_constraints = [
            str(item).strip() for item in inherited_constraints if str(item).strip()
        ]
        self.default_hillclimb_config = (
            dict(default_hillclimb_config) if default_hillclimb_config is not None else None
        )
        self.max_dispatches_per_turn = max_dispatches_per_turn
        self.require_explicit_hillclimb_config = require_explicit_hillclimb_config
        self._freshness_check = freshness_check
        self._turn_fence = turn_fence
        self._workspace_toolkit: WorkspaceToolkit | None = None
        if self.workspace_root is not None and self.workspace_root.exists():
            self._workspace_toolkit = WorkspaceToolkit(
                self.workspace_root,
                allowed_write_scope=(),
                read_only=True,
            )
        self.dispatched_runs: list[ZeusDispatchedRun] = []
        self.dispatch_requests: list[ZeusDispatchRequest] = []
        self.tool_trace: list[dict[str, Any]] = []
        self._control_specs = self._build_control_specs()

    def _build_control_specs(self) -> dict[str, ToolSpec]:
        return {
            "list_workflows": ToolSpec(
                name="list_workflows",
                description=(
                    "Return all available workflow manifests (name, family, autonomy, "
                    "stop_after, dispatch_mode, applicable_scenarios, anti_patterns, "
                    "and prerequisite flags)."
                ),
                parameters={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            ),
            "dispatch_run": ToolSpec(
                name="dispatch_run",
                description=(
                    "Validate parameters and dispatch a downstream workflow run. "
                    "Returns structured validation errors if prerequisites (such as "
                    "hillclimb_config or a bound workspace) are missing or invalid."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "workflow_name": {
                            "type": "string",
                            "description": "Exact workflow name from list_workflows.",
                        },
                        "title": {
                            "type": "string",
                            "description": "Short run title summarizing the task.",
                        },
                        "raw_input": {
                            "type": "string",
                            "description": (
                                "Self-contained task brief including user intent, scoped files, "
                                "root-cause clues, and concrete acceptance criteria."
                            ),
                        },
                        "scope_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional repo-relative files or directories identified."
                            ),
                        },
                        "constraints": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional explicit user or architecture constraints.",
                        },
                        "workspace_mode": {
                            "type": "string",
                            "enum": ["brownfield", "greenfield", "spec_only"],
                        },
                        "task_type": {
                            "type": "string",
                            "enum": ["feature", "fix", "refactor", "blueprint"],
                        },
                        "base_ref": {
                            "type": "string",
                            "description": "Optional git base ref for worktree execution.",
                        },
                        "hillclimb_config": {
                            "type": "object",
                            "description": (
                                "Required for pstack_hillclimb: frozen_harness_paths, "
                                "metric_command, metric_regex, direction, write_scope."
                            ),
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Concise explanation of why this workflow was selected.",
                        },
                    },
                    "required": ["workflow_name", "title", "raw_input"],
                    "additionalProperties": False,
                },
            ),
            "list_runs": ToolSpec(
                name="list_runs",
                description="List recent workflow runs in the current workspace (newest first).",
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "description": "Maximum number of runs to return (default 10).",
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            "get_run_receipt": ToolSpec(
                name="get_run_receipt",
                description=(
                    "Read a compact status and acceptance receipt summary for one run_id "
                    "(status, workflow, blockers, changed files, verification evidence)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "run_id": {"type": "string", "description": "Target run ID."},
                    },
                    "required": ["run_id"],
                    "additionalProperties": False,
                },
            ),
        }

    def tool_specs(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        if self._workspace_toolkit is not None:
            for spec in self._workspace_toolkit.tool_specs():
                if spec.name in _READ_ONLY_WORKSPACE_TOOLS:
                    specs.append(spec)
        for name in sorted(self._control_specs):
            specs.append(self._control_specs[name])
        return specs

    def as_pre_tool_hook(self) -> Callable[[str, dict[str, Any]], tuple[bool, str]]:
        workspace_hook = (
            self._workspace_toolkit.as_pre_tool_hook()
            if self._workspace_toolkit is not None
            else None
        )
        root_resolved = self.workspace_root

        def _hook(tool_name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
            if tool_name not in _ALLOWED_ZEUS_TOOLS:
                return (
                    False,
                    f"Zeus is strictly read-only and may not call '{tool_name}'. "
                    f"Allowed tools: {', '.join(sorted(_ALLOWED_ZEUS_TOOLS))}.",
                )
            if tool_name in _READ_ONLY_WORKSPACE_TOOLS:
                if workspace_hook is None or root_resolved is None:
                    return False, "No workspace directory is bound for read-only inspection."
                raw_path = arguments.get("path")
                if raw_path is not None:
                    if not isinstance(raw_path, str) or not raw_path.strip():
                        return False, "path must be a non-empty absolute path inside workspace."
                    candidate = Path(raw_path)
                    if not candidate.is_absolute():
                        return (
                            False,
                            f"path '{raw_path}' must be an absolute path inside workspace.",
                        )
                    try:
                        resolved = candidate.resolve()
                        resolved.relative_to(root_resolved)
                    except ValueError:
                        return (
                            False,
                            f"path '{raw_path}' escapes workspace root '{root_resolved}'.",
                        )
                return workspace_hook(tool_name, arguments)
            return True, ""

        return _hook

    def _run_in_scope(self, run_record: Mapping[str, Any]) -> bool:
        if self.workspace_id is not None:
            run_ws_id = run_record.get("workspace_id")
            if run_ws_id is not None:
                return str(run_ws_id) == self.workspace_id
            if self.workspace_root is not None and run_record.get("workspace_root"):
                return Path(str(run_record["workspace_root"])).resolve() == self.workspace_root
            return False
        if self.workspace_root is not None:
            raw_root = run_record.get("workspace_root")
            if not raw_root:
                return False
            return Path(str(raw_root)).resolve() == self.workspace_root
        # Unbound global Zeus thread may only view unbound runs, never leak bound repos.
        return run_record.get("workspace_id") is None and not run_record.get("workspace_root")

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in _ALLOWED_ZEUS_TOOLS:
            output = (
                f"Error: Zeus is strictly read-only and cannot execute '{name}'. "
                f"Allowed tools: {', '.join(sorted(_ALLOWED_ZEUS_TOOLS))}"
            )
            self._record_trace(name, arguments, ok=False, summary=output)
            return output

        if name in _READ_ONLY_WORKSPACE_TOOLS:
            if self._workspace_toolkit is None:
                output = "Error: no workspace directory is bound for read-only inspection."
                self._record_trace(name, arguments, ok=False, summary=output)
                return output
            output = self._workspace_toolkit.execute(name, arguments)
            self._record_trace(
                name,
                arguments,
                ok=not output.startswith("Error:"),
                summary=output[:240],
            )
            return output

        if name == "list_workflows":
            return self._exec_list_workflows(arguments)
        if name == "dispatch_run":
            return self._exec_dispatch_run(arguments)
        if name == "list_runs":
            return self._exec_list_runs(arguments)
        if name == "get_run_receipt":
            return self._exec_get_run_receipt(arguments)
        return f"Error: unknown tool '{name}'."

    def _record_trace(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        ok: bool,
        summary: str,
    ) -> None:
        compact_args: dict[str, Any] = {}
        for key, value in arguments.items():
            if isinstance(value, str) and len(value) > 200:
                compact_args[key] = value[:200] + "..."
            else:
                compact_args[key] = value
        self.tool_trace.append(
            {
                "tool": name,
                "ok": ok,
                "arguments": compact_args,
                "summary": summary[:300],
            }
        )

    def _exec_list_workflows(self, arguments: Mapping[str, Any]) -> str:
        payload = {"workflows": summarize_workflow_catalog(self.catalog)}
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        self._record_trace(
            "list_workflows",
            arguments,
            ok=True,
            summary=f"listed {len(self.catalog)} workflows",
        )
        return text

    def _exec_dispatch_run(self, arguments: Mapping[str, Any]) -> str:
        if (
            self.max_dispatches_per_turn is not None
            and len(self.dispatched_runs) >= self.max_dispatches_per_turn
        ):
            prior = self.dispatched_runs[-1]
            err = (
                f"Error: dispatch limit ({self.max_dispatches_per_turn}) already reached for this "
                f"turn (dispatched {prior.workflow_name} -> {prior.run_id}). Summarize the "
                "dispatched run instead of dispatching again."
            )
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err

        workflow_name = str(arguments.get("workflow_name") or "").strip()
        if workflow_name not in self.catalog:
            available = ", ".join(sorted(self.catalog))
            err = (
                f"Error: unknown workflow '{workflow_name}'. "
                f"Choose one of: {available}"
            )
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err

        definition = self.catalog[workflow_name]
        title = str(arguments.get("title") or "").strip()
        raw_input = str(arguments.get("raw_input") or "").strip()
        if not title or not raw_input:
            err = "Error: dispatch_run requires non-empty 'title' and 'raw_input'."
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err

        # Caller-authorized spec_only / unbound workspace restrictions cannot be relaxed by LLM.
        caller_spec_only = self.default_workspace_mode == "spec_only" or self.workspace_root is None
        raw_mode = arguments.get("workspace_mode")
        workspace_mode: WorkspaceModeName
        if caller_spec_only:
            workspace_mode = "spec_only"
        elif raw_mode in ("brownfield", "greenfield", "spec_only"):
            workspace_mode = raw_mode
        else:
            workspace_mode = self.default_workspace_mode

        mutates = _workflow_mutates_workspace(definition)
        requires_ws = _workflow_requires_workspace(definition)
        if workspace_mode == "spec_only" and mutates:
            err = (
                f"Error: workflow '{workflow_name}' mutates the workspace and cannot run in "
                "spec_only mode. Use 'product_blueprint' for spec-only work or ask the user to "
                "bind an editable workspace."
            )
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err
        if self.workspace_root is None and requires_ws:
            err = (
                f"Error: workflow '{workflow_name}' requires a bound workspace directory. "
                "Use 'product_blueprint' for unbound spec-only work or ask the user for a path."
            )
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err

        scope_paths, scope_err = _normalize_scope_paths(
            arguments.get("scope_paths"),
            workspace_root=self.workspace_root,
        )
        if scope_err is not None:
            err = f"Error: {scope_err}"
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err

        raw_constraints = arguments.get("constraints")
        merged_constraints: list[str] = list(self.inherited_constraints)
        if isinstance(raw_constraints, list):
            for item in raw_constraints:
                cleaned = str(item).strip()
                if cleaned and cleaned not in merged_constraints:
                    merged_constraints.append(cleaned)

        raw_task_type = arguments.get("task_type")
        task_type: TaskTypeName = (
            raw_task_type
            if raw_task_type in ("feature", "fix", "refactor", "blueprint")
            else _default_task_type(definition)
        )

        raw_base_ref = arguments.get("base_ref")
        base_ref = (
            self.default_base_ref
            if self.default_base_ref is not None
            else (
                str(raw_base_ref).strip()
                if isinstance(raw_base_ref, str) and raw_base_ref.strip()
                else None
            )
        )

        # Caller-authorized hillclimb_config always takes precedence over model proposals.
        validated_hc: dict[str, Any] | None = None
        if _workflow_requires_hillclimb_config(definition):
            if self.default_hillclimb_config is not None:
                source_hc: Any = self.default_hillclimb_config
            elif self.require_explicit_hillclimb_config:
                err = (
                    "Error: workflow 'pstack_hillclimb' requires an explicit caller-confirmed "
                    "'hillclimb_config'. Ask the user to supply/confirm frozen_harness_paths, "
                    "metric_command, metric_regex, direction, and write_scope, or dispatch "
                    "'pstack_craft' instead."
                )
                self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                return err
            else:
                source_hc = arguments.get("hillclimb_config")

            if not isinstance(source_hc, Mapping) or not source_hc:
                err = (
                    "Error: workflow 'pstack_hillclimb' requires a valid 'hillclimb_config' "
                    "object with frozen_harness_paths (list[str]), metric_command (str), "
                    "metric_regex (str), direction ('minimize'|'maximize'), and write_scope "
                    "(list[str], disjoint from frozen_harness_paths). Ask the user for these "
                    "benchmark details or dispatch 'pstack_craft' instead."
                )
                self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                return err
            try:
                validated = HillclimbConfig.model_validate(dict(source_hc))
            except ValidationError as exc:
                err = (
                    f"Error: invalid hillclimb_config for 'pstack_hillclimb': {exc}. "
                    "Fix the configuration with user-provided values or dispatch 'pstack_craft'."
                )
                self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                return err
            if self.default_hillclimb_config is None:
                path_err = _validate_hillclimb_workspace_paths(
                    validated,
                    workspace_root=self.workspace_root,
                )
                if path_err is not None:
                    err = f"Error: {path_err}"
                    self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                    return err
            validated_hc = validated.model_dump(mode="json")
        elif self.default_hillclimb_config is not None:
            validated_hc = HillclimbConfig.model_validate(
                dict(self.default_hillclimb_config)
            ).model_dump(mode="json")
        else:
            raw_hc = arguments.get("hillclimb_config")
            if isinstance(raw_hc, Mapping) and raw_hc:
                try:
                    validated_hc = HillclimbConfig.model_validate(dict(raw_hc)).model_dump(
                        mode="json"
                    )
                except ValidationError as exc:
                    err = f"Error: invalid hillclimb_config: {exc}"
                    self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                    return err

        request = ZeusDispatchRequest(
            workflow_name=definition.name,
            title=title,
            raw_input=raw_input,
            scope_paths=scope_paths,
            constraints=merged_constraints,
            workspace_mode=workspace_mode,
            task_type=task_type,
            base_ref=base_ref,
            hillclimb_config=validated_hc,
            rationale=str(arguments.get("rationale") or "").strip(),
            workflow_family=definition.family,
            dispatch_mode=_workflow_dispatch_mode(definition),
            turn_fence=self._turn_fence,
        )
        if self._freshness_check is not None:
            self._freshness_check()
        try:
            dispatched = self.run_dispatcher(request)
        except ConcurrencyConflictError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface dispatcher error cleanly to model
            err = f"Error: failed to dispatch '{definition.name}': {exc}"
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err

        self.dispatch_requests.append(request)
        self.dispatched_runs.append(dispatched)
        payload = {
            "ok": True,
            **dispatched.model_dump(mode="json"),
        }
        self._record_trace(
            "dispatch_run",
            arguments,
            ok=True,
            summary=f"dispatched {dispatched.workflow_name} -> {dispatched.run_id}",
        )
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _exec_list_runs(self, arguments: Mapping[str, Any]) -> str:
        raw_limit = arguments.get("limit", 10)
        limit = max(1, min(50, int(raw_limit))) if isinstance(raw_limit, int) else 10
        runs = self.store.list_runs(
            limit=limit,
            workspace_id=self.workspace_id,
            workspace_root=(self.workspace_root if self.workspace_id is None else None),
            unbound_only=(self.workspace_id is None and self.workspace_root is None),
        )
        compact = [
            {
                "run_id": r["run_id"],
                "title": r["title"],
                "workflow_name": r["workflow_name"],
                "status": r["status"],
                "task_type": r.get("task_type"),
                "updated_at": r.get("updated_at"),
            }
            for r in runs[:limit]
        ]
        self._record_trace(
            "list_runs",
            arguments,
            ok=True,
            summary=f"listed {len(compact)} runs",
        )
        return json.dumps({"runs": compact}, ensure_ascii=False, indent=2)

    def _exec_get_run_receipt(self, arguments: Mapping[str, Any]) -> str:
        run_id = str(arguments.get("run_id") or "").strip()
        if not run_id:
            err = "Error: get_run_receipt requires a non-empty 'run_id'."
            self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
            return err
        try:
            snap = self.store.get_run(run_id)
        except NotFoundError:
            err = f"Error: run '{run_id}' not found."
            self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
            return err
        if not self._run_in_scope(snap):
            err = f"Error: run '{run_id}' is outside this Zeus thread's workspace."
            self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
            return err

        events = self.store.list_events(run_id)
        recent_events = [
            {
                "seq": ev.event_seq,
                "stage": ev.stage,
                "event_type": ev.event_type,
                "actor": ev.actor,
            }
            for ev in events[-10:]
        ]
        spec = snap.get("spec")
        blockers = spec.unresolved_blockers() if spec is not None else []
        evidence = _extract_receipt_evidence(snap, events)
        receipt: dict[str, Any] = {
            "run_id": snap["run_id"],
            "title": snap["title"],
            "workflow_name": snap["workflow_name"],
            "status": snap["status"].value,
            "workspace_mode": snap.get("workspace_mode"),
            "task_type": snap.get("task_type"),
            "scope_paths": list(snap.get("scope_paths") or []),
            "unresolved_blockers": blockers[:10],
            "changed_files": evidence["changed_files"],
            "verification_summary": evidence["verification_summary"],
            "event_count": len(events),
            "recent_events": recent_events,
        }
        self._record_trace(
            "get_run_receipt",
            arguments,
            ok=True,
            summary=f"read receipt for {run_id} ({receipt['status']})",
        )
        return json.dumps(receipt, ensure_ascii=False, indent=2)


class ZeusService:
    """Workspace-scoped Zeus Chief-of-Staff orchestration service.

    Designed for direct reuse across CLI, ``SessionRunner --workflow auto``,
    trajectory evals, and future Ariadne Web REST/SSE handlers.
    """

    def __init__(
        self,
        *,
        store: RunStore,
        provider: LLMProvider,
        config: ZeusConfig | None = None,
        run_dispatcher: ZeusRunDispatcher | None = None,
    ) -> None:
        self.store = store
        self.provider = provider
        self.config = config or ZeusConfig()
        self._run_dispatcher = run_dispatcher

    def build_workflow_catalog(self) -> list[dict[str, Any]]:
        catalog = load_workflow_catalog(self.config.custom_workflows)
        return summarize_workflow_catalog(catalog)

    def get_or_create_thread(
        self,
        *,
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
        title: str | None = None,
    ) -> ZeusThread:
        effective_ws_id = workspace_id if workspace_id is not None else self.config.workspace_id
        effective_ws_root = (
            workspace_root if workspace_root is not None else self.config.workspace_root
        )
        return self.store.get_or_create_zeus_thread(
            workspace_id=effective_ws_id,
            workspace_root=effective_ws_root,
            title=title,
        )

    def get_thread(self, thread_id: str) -> ZeusThread | None:
        return self.store.get_zeus_thread(thread_id)

    def list_threads(
        self,
        *,
        workspace_id: str | None = None,
        limit: int = 50,
    ) -> list[ZeusThread]:
        return self.store.list_zeus_threads(workspace_id=workspace_id, limit=limit)

    def list_messages(
        self,
        thread_id: str,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[ZeusMessage]:
        return self.store.list_zeus_messages(thread_id, after_seq=after_seq, limit=limit)

    def reset_thread(self, thread_id: str) -> int:
        return self.store.reset_zeus_thread(thread_id)

    def _assert_thread_matches_config(self, thread: ZeusThread) -> None:
        if (
            self.config.workspace_id is not None
            and thread.workspace_id is not None
            and self.config.workspace_id != thread.workspace_id
        ):
            raise ValueError(
                f"Zeus thread '{thread.thread_id}' is bound to workspace_id "
                f"'{thread.workspace_id}', not '{self.config.workspace_id}'"
            )
        if self.config.workspace_root is not None and thread.workspace_root is not None:
            cfg_root = self.config.workspace_root.resolve()
            thr_root = Path(thread.workspace_root).resolve()
            if cfg_root != thr_root:
                raise ValueError(
                    f"Zeus thread '{thread.thread_id}' is bound to workspace "
                    f"'{thr_root}', not '{cfg_root}'"
                )

    def _default_dispatcher(self, thread: ZeusThread) -> ZeusRunDispatcher:
        bound_root = Path(thread.workspace_root) if thread.workspace_root else None
        bound_ws_id = thread.workspace_id

        def _dispatch(req: ZeusDispatchRequest) -> ZeusDispatchedRun:
            run_id = self.store.create_run(
                title=req.title,
                mode=RunMode.EXECUTION,
                workflow_name=req.workflow_name,
                workspace_root=bound_root,
                workspace_id=bound_ws_id,
                workspace_mode=req.workspace_mode,
                task_type=req.task_type,
                base_ref=req.base_ref,
                scope_paths=list(req.scope_paths),
                actor="zeus",
                zeus_turn_fence=req.turn_fence,
            )
            payload: dict[str, Any] = {
                "raw_input": req.raw_input,
                "constraints": list(req.constraints),
                "workspace_id": bound_ws_id,
                "workspace_mode": req.workspace_mode,
                "task_type": req.task_type,
                "base_ref": req.base_ref,
                "scope_paths": list(req.scope_paths),
                "dispatched_by": "zeus",
                "zeus_thread_id": thread.thread_id,
                "zeus_rationale": req.rationale,
            }
            if req.hillclimb_config is not None:
                payload["hillclimb_config"] = dict(req.hillclimb_config)
            self.store.append_event(
                run_id=run_id,
                stage="graph",
                event_type="graph.input_recorded",
                actor="zeus",
                payload=payload,
            )
            return ZeusDispatchedRun(
                run_id=run_id,
                title=req.title,
                workflow_name=req.workflow_name,
                workflow_family=req.workflow_family,
                dispatch_mode=req.dispatch_mode,
                status="created",
                scope_paths=list(req.scope_paths),
                rationale=req.rationale,
            )

        return _dispatch

    def _build_turn_prompt(
        self,
        *,
        thread: ZeusThread,
        history: Sequence[ZeusMessage],
        user_message: str,
        catalog_summary: Sequence[Mapping[str, Any]],
        constraints: Sequence[str],
    ) -> str:
        sections: list[str] = []
        ws_lines = [
            f"thread_id: {thread.thread_id}",
            f"workspace_id: {thread.workspace_id or 'none'}",
            f"workspace_root: {thread.workspace_root or 'unbound (spec_only)'}",
            f"default_workspace_mode: {self.config.default_workspace_mode}",
        ]
        if self.config.default_base_ref:
            ws_lines.append(f"default_base_ref: {self.config.default_base_ref}")
        if constraints:
            ws_lines.append(
                "explicit_constraints: " + json.dumps(list(constraints), ensure_ascii=False)
            )
        sections.append("## Workspace Context\n" + "\n".join(ws_lines))

        wf_lines: list[str] = []
        for wf in catalog_summary:
            flags = [
                f"family={wf['family']}",
                f"autonomy={wf['autonomy']}",
                f"stop_after={wf['stop_after']}",
                f"mode={wf['dispatch_mode']}",
            ]
            if wf["requires_hillclimb_config"]:
                flags.append("REQUIRES=hillclimb_config")
            scenarios = "; ".join(wf["applicable_scenarios"][:3])
            anti = "; ".join(wf["anti_patterns"][:2])
            wf_lines.append(
                f"- `{wf['name']}` ({', '.join(flags)})\n"
                f"  use: {scenarios}\n"
                f"  avoid: {anti}"
            )
        sections.append("## Available Workflows\n" + "\n".join(wf_lines))

        if history:
            recent = list(history[-self.config.history_limit :])
            rendered: list[str] = []
            budget = self.config.history_char_budget
            for msg in reversed(recent):
                run_note = ""
                if msg.dispatched_runs:
                    tags = ", ".join(
                        f"{r.workflow_name}:{r.run_id}" for r in msg.dispatched_runs
                    )
                    run_note = f" [dispatched: {tags}]"
                line = f"[{msg.role}]{run_note}: {msg.content}"
                if budget - len(line) < 0 and rendered:
                    break
                budget -= len(line)
                rendered.append(line)
            rendered.reverse()
            sections.append("## Conversation History\n" + "\n".join(rendered))

        sections.append(f"## Current User Message\n{user_message}")
        return "\n\n".join(sections)

    def send_message(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        constraints: Sequence[str] = (),
        hillclimb_config: Mapping[str, Any] | None = None,
        run_dispatcher: ZeusRunDispatcher | None = None,
    ) -> tuple[ZeusTurnResult, list[ZeusDispatchRequest]]:
        """Process one user turn through Zeus and persist both turns in SQLite.

        Enforces workspace binding against the resolved thread and fences assistant
        commits against concurrent turns or mid-turn thread resets via ``generation``
        and ``expected_prev_seq``.
        """
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Zeus message must be non-empty")

        if thread_id is not None:
            existing = self.store.get_zeus_thread(thread_id)
            if existing is None:
                raise NotFoundError(f"Zeus thread '{thread_id}' not found")
            self._assert_thread_matches_config(existing)
            thread = existing
        else:
            thread = self.get_or_create_thread()

        turn_generation = thread.generation
        prior_history = self.store.list_zeus_messages(thread.thread_id)
        expected_before_user = prior_history[-1].seq if prior_history else 0
        user_msg = self.store.append_zeus_message(
            thread.thread_id,
            role="user",
            content=clean_message,
            expected_generation=turn_generation,
            expected_prev_seq=expected_before_user,
        )

        catalog = load_workflow_catalog(self.config.custom_workflows)
        catalog_summary = summarize_workflow_catalog(catalog)
        effective_ws_root = (
            Path(thread.workspace_root).resolve() if thread.workspace_root else None
        )
        dispatcher = (
            run_dispatcher
            or self._run_dispatcher
            or self._default_dispatcher(thread)
        )
        def _check_turn_fresh() -> None:
            self.store.assert_zeus_turn_fresh(
                thread.thread_id,
                expected_generation=turn_generation,
                expected_prev_seq=user_msg.seq,
            )

        turn_fence = (thread.thread_id, turn_generation, user_msg.seq)
        toolkit = ZeusToolkit(
            store=self.store,
            catalog=catalog,
            run_dispatcher=dispatcher,
            workspace_root=effective_ws_root,
            workspace_id=thread.workspace_id,
            default_workspace_mode=self.config.default_workspace_mode,
            default_base_ref=self.config.default_base_ref,
            inherited_constraints=constraints,
            default_hillclimb_config=hillclimb_config,
            max_dispatches_per_turn=self.config.max_dispatches_per_turn,
            require_explicit_hillclimb_config=self.config.require_explicit_hillclimb_config,
            freshness_check=_check_turn_fresh,
            turn_fence=turn_fence,
        )
        user_prompt = self._build_turn_prompt(
            thread=thread,
            history=prior_history,
            user_message=clean_message,
            catalog_summary=catalog_summary,
            constraints=constraints,
        )
        loop_result = _run_zeus_router_turn(
            provider=self.provider,
            toolkit=toolkit,
            system_prompt=_ZEUS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_steps=self.config.max_steps,
            temperature=self.config.temperature,
        )
        reply_text = loop_result.final_content.strip()
        if not reply_text:
            if toolkit.dispatched_runs:
                latest = toolkit.dispatched_runs[-1]
                reply_text = (
                    f"Dispatched {latest.workflow_name} ({latest.run_id}): {latest.title}"
                )
            else:
                reply_text = f"Zeus stopped ({loop_result.stop_reason}) without a response."

        usage = {
            "input_tokens": loop_result.total_input_tokens,
            "output_tokens": loop_result.total_output_tokens,
        }
        assistant_msg = self.store.append_zeus_message(
            thread.thread_id,
            role="assistant",
            content=reply_text,
            dispatched_runs=toolkit.dispatched_runs,
            tool_trace=toolkit.tool_trace,
            token_usage=usage,
            expected_generation=turn_generation,
            expected_prev_seq=user_msg.seq,
        )
        updated_thread = self.store.get_zeus_thread(thread.thread_id) or thread
        turn_result = ZeusTurnResult(
            thread=updated_thread,
            user_message=user_msg,
            assistant_message=assistant_msg,
            dispatched_runs=list(toolkit.dispatched_runs),
            steps_taken=loop_result.steps_taken,
            stop_reason=loop_result.stop_reason,
            input_tokens=loop_result.total_input_tokens,
            output_tokens=loop_result.total_output_tokens,
        )
        return turn_result, list(toolkit.dispatch_requests)


@dataclass(frozen=True)
class _ZeusRouterOutcome:
    final_content: str
    steps_taken: int
    stop_reason: str
    total_input_tokens: int
    total_output_tokens: int


def _is_transient_timeout(exc: BaseException) -> bool:
    """Detect built-in and HTTP/SDK timeout errors across __cause__ and __context__."""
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


def _run_zeus_router_turn(
    *,
    provider: LLMProvider,
    toolkit: ZeusToolkit,
    system_prompt: str,
    user_prompt: str,
    max_steps: int,
    temperature: float,
) -> _ZeusRouterOutcome:
    """Bounded read-only CoS routing turn over Zeus's control/read tools."""
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    tools = toolkit.tool_specs()
    pre_tool_hook = toolkit.as_pre_tool_hook()
    limit = max(1, max_steps)
    total_in = 0
    total_out = 0
    provider_calls = 0
    retried_timeout = False
    synthesis_prompt_appended = False

    while provider_calls < limit:
        synthesizing = provider_calls == limit - 1 and any(
            msg.role == "tool" for msg in messages
        )
        if synthesizing and not synthesis_prompt_appended:
            synthesis_prompt_appended = True
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "Tool step limit reached. Synthesize your final response concisely "
                        "using the evidence gathered so far, with no further tool calls."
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
        except Exception as exc:  # noqa: BLE001 - preserve dispatched runs and token accounting
            if not retried_timeout and _is_transient_timeout(exc) and provider_calls < limit:
                retried_timeout = True
                continue
            return _ZeusRouterOutcome(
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
            return _ZeusRouterOutcome(
                final_content=resp.content,
                steps_taken=provider_calls,
                stop_reason="completed" if resp.content.strip() else "max_steps",
                total_input_tokens=total_in,
                total_output_tokens=total_out,
            )
        if not resp.tool_calls:
            return _ZeusRouterOutcome(
                final_content=resp.content,
                steps_taken=provider_calls,
                stop_reason="completed",
                total_input_tokens=total_in,
                total_output_tokens=total_out,
            )
        for tc in resp.tool_calls:
            allowed, reason = pre_tool_hook(tc.name, tc.arguments)
            output = (
                f"BLOCKED: {reason}" if not allowed else toolkit.execute(tc.name, tc.arguments)
            )
            messages.append(
                ChatMessage(
                    role="tool",
                    content=output,
                    tool_call_id=tc.id,
                    name=tc.name,
                )
            )

    return _ZeusRouterOutcome(
        final_content="",
        steps_taken=provider_calls,
        stop_reason="max_steps",
        total_input_tokens=total_in,
        total_output_tokens=total_out,
    )


__all__ = [
    "ZeusConfig",
    "ZeusDispatchRequest",
    "ZeusRunDispatcher",
    "ZeusService",
    "ZeusToolkit",
    "load_workflow_catalog",
    "summarize_workflow_catalog",
]
