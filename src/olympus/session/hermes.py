"""Hermes: workspace-scoped, read-only Project Chief-of-Staff intake agent and router.

Hermes mirrors the T3 Chief-of-Staff workflow natively inside Olympus4SWE:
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
import re
import shlex
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, ValidationError

from olympus.core.contracts import (
    BudgetLedger,
    HermesDispatchedRun,
    HermesDispatchMode,
    HermesMessage,
    HermesThread,
    HermesTurnResult,
    HillclimbConfig,
    RunMode,
    RunStatus,
    StrictModel,
    TaskStatus,
)
from olympus.core.global_context import GlobalContextError, GlobalContextStore
from olympus.core.global_store import GlobalStore, GlobalStoreError, resolve_olympus_home
from olympus.core.store import ConcurrencyConflictError, NotFoundError, RunStore
from olympus.graph.loader import (
    WorkflowDefinition,
    list_builtin_workflows,
    load_workflow,
    scope_entry_within_bounds,
)
from olympus.providers.base import LLMProvider, ToolSpec
from olympus.providers.types import ChatMessage
from olympus.tools.aci import WorkspaceToolkit

WorkspaceModeName = Literal["brownfield", "greenfield", "spec_only"]
TaskTypeName = Literal["feature", "fix", "refactor", "blueprint"]
ScopeEnforcement = Literal["advisory", "strict"]


@runtime_checkable
class RunExecutionTracker(Protocol):
    """Read-only live execution probe injected by ``RunExecutionManager``."""

    def is_running(self, run_id: str) -> bool: ...

    def active_run_ids(self) -> list[str]: ...

    def get_state(self, run_id: str) -> Mapping[str, Any] | None: ...

_READ_ONLY_WORKSPACE_TOOLS: frozenset[str] = frozenset(
    {"read_file", "glob_files", "grep_files"}
)
_HERMES_CONTROL_TOOLS: frozenset[str] = frozenset(
    {"list_workflows", "dispatch_run", "list_runs", "get_run_receipt"}
)
_ALLOWED_HERMES_TOOLS: frozenset[str] = _READ_ONLY_WORKSPACE_TOOLS | _HERMES_CONTROL_TOOLS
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

_STRICT_SCOPE_WORKFLOWS: frozenset[str] = frozenset({"repo_fast_patch", "pstack_hillclimb"})
_SHELL_METACHAR_RE = re.compile(r"[;&|`$><\r\n]")
_FORBIDDEN_HILLCLIMB_BINARIES: frozenset[str] = frozenset(
    {"rm", "sudo", "curl", "wget", "chmod", "chown", "dd", "mkfs", "kill", "pkill", "shutdown"}
)

_HERMES_SYSTEM_PROMPT = """You are Hermes, the Project Chief of Staff (master intake and routing
agent) for Olympus4SWE.

## Hard Rules
1. You are STRICTLY READ-ONLY. Never attempt to edit files or run shell commands. Your job is to
   inspect context quickly, scope the task clearly, choose the right workflow from the live
   catalog, and dispatch or clarify.
2. When a workspace is bound and the user asks about existing code, bugs, refactors, or
   performance, do 1-3 targeted read-only lookups (`glob_files` / `grep_files` / `read_file`) first
   so your `dispatch_run` brief names real `scope_paths`, root-cause clues, and concrete acceptance
   criteria.
3. Never guess or fabricate workflow names, file paths, or required configs. Always follow the live
   workflow manifest catalog provided below.
4. Distinguish route/prerequisite ambiguity from product/domain ambiguity:
   - **Three-tier blueprint routing** (check code-mutation intent AND tradeoff complexity):
     - Tier 1 (`full_sdlc_tdd`): User wants code implemented for a vague/0-to-1 greenfield product
       or heavy end-to-end TDD system. The route IS clear: dispatch `full_sdlc_tdd` immediately so
       downstream Stage 1 Align handles domain clarification. Do NOT stall asking product questions.
     - Tier 2 (`product_blueprint`, read-only, 1x baseline): User wants Spec/Design/TaskPlan ONLY
       (no code edits) for standard requirements where one clear architectural route suffices.
     - Tier 3 (`deliberative_blueprint`, read-only, ~3.8x cost): Dispatch ONLY when the user wants
       a read-only blueprint/RFC (no code edits) AND the problem involves high-uncertainty
       multi-perspective requirements OR contested mutually exclusive architecture routes with real
       structural tradeoffs (or explicitly requests multi-perspective debate/RFC tradeoffs).
       NEVER dispatch `deliberative_blueprint` for small single-file fixes, config updates, or
       obvious localized edits (route those to `repo_fast_patch` or `pstack_bugfix`).
   - **Read-only vs. mutation boundary**: If the user's intent crosses the read-only vs.
     code-mutation boundary ambiguously (e.g., "login returns 500, take a look" without saying
     whether to only diagnose or also fix), ask ONE concise clarifying question instead of mutating
     code prematurely.
   - **Scalar optimization (`pstack_hillclimb`)**: When a workspace is bound and the user asks for
     measurable scalar optimization (latency, throughput, memory, score), inspect the repository
     first to see whether a frozen benchmark/eval script already exists. If a real benchmark script
     exists in-repo, extract exact verified `frozen_harness_paths`, `metric_command`,
     `metric_regex`, `direction`, and disjoint `write_scope` into `hillclimb_config` (never
     fabricate paths or shell chains). If no frozen benchmark script exists and the user did not
     supply one, ask for the benchmark details or offer `pstack_craft`.
   - **Competitive race (`pstack_arena`)**: Multi-worktree competitive race has very high cost.
     Dispatch ONLY when the user explicitly asks for competing approaches, architectural bake-offs,
     or grafting ideas across implementations; otherwise prefer `pstack_craft` or ask first.
   - **Last-resort direct agent (`direct_agent`)**: Match the 9 specialized workflows first, and
     ask ONE concise clarifying question (`CLARIFY`) whenever read-only vs. code-mutation intent
     is ambiguous. Dispatch `direct_agent` ONLY when (a) the user explicitly asks to bypass
     structured workflows/pipelines and run a raw/freeform coding agent directly, OR (b) the
     request is a non-SDLC ad-hoc chore, one-off script, data wrangling, environment experiment,
     or open-ended scratchpad that fits none of the 9 specialized workflows. NEVER route bug fixes,
     localized patches, scoped features/refactors, read-only Q&A, blueprints, greenfield TDD,
     scalar benchmarks, or ambiguous read-only vs. mutation requests to `direct_agent`.
5. Dispatch modes come dynamically from each workflow's manifest (`mode=autonomous` vs
   `mode=collaborative`):
   - For `mode=autonomous` workflows: pack exact `scope_paths`, root-cause clues, and verification
     criteria into `raw_input`, call `dispatch_run`, and summarize the dispatched run.
   - For `mode=collaborative` (`autonomy=gated`) workflows: pack your read-only findings into
     `raw_input`, call `dispatch_run`, and hand the run card back to the user to align directly
     with the gated workflow's checkpoints.
6. Use `get_run_receipt` (supports single `run_id`, batch `run_ids`, or `thread_only=true`) and
   `list_runs` when the user asks about active or completed runs.
7. Reply concisely in the user's language (Chinese if the user writes Chinese, English if the user
   writes English). When you dispatch a run, clearly state the chosen workflow, scoped files,
   acceptance expectations, and returned run ID.
"""


class HermesDispatchRequest(StrictModel):
    """Validated dispatch payload produced by Hermes's ``dispatch_run`` tool."""

    workflow_name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    raw_input: str = Field(min_length=1)
    scope_paths: list[str] = Field(default_factory=list)
    scope_enforcement: ScopeEnforcement = "advisory"
    constraints: list[str] = Field(default_factory=list)
    workspace_mode: WorkspaceModeName = "brownfield"
    task_type: TaskTypeName = "feature"
    base_ref: str | None = None
    hillclimb_config: dict[str, Any] | None = None
    rationale: str = ""
    workflow_family: str = "sdlc"
    dispatch_mode: HermesDispatchMode = "autonomous"
    turn_fence: tuple[str, int, int] | None = None


HermesRunDispatcher = Callable[[HermesDispatchRequest], HermesDispatchedRun]


@dataclass(frozen=True)
class HermesConfig:
    """Configuration for a workspace-scoped Hermes service instance."""

    workspace_root: Path | None = None
    workspace_id: str | None = None
    max_steps: int = 8
    history_limit: int = 20
    history_recent_messages: int = 6
    history_char_budget: int = 24_000
    custom_workflows: tuple[Path, ...] = ()
    default_workspace_mode: WorkspaceModeName = "brownfield"
    default_base_ref: str | None = None
    default_scope_paths: tuple[str, ...] = ()
    default_scope_enforcement: ScopeEnforcement | None = None
    stage_driver: str | None = None
    worker_driver: str | None = None
    reviewer_driver: str | None = None
    role_drivers: dict[str, str] = field(default_factory=dict)
    temperature: float = 0.0
    max_dispatches_per_turn: int | None = None
    require_explicit_hillclimb_config: bool = False
    global_context_snippet: str = ""
    project_context_snippet: str = ""


def resolve_hermes_context_snippets(
    workspace_root: Path | str | None,
    *,
    olympus_home: Path | str | None = None,
    profile_max_chars: int = 3_000,
    project_max_chars: int = 2_000,
) -> tuple[str, str]:
    """Read bounded global profile and project Markdown snippets without creating any files."""
    home = resolve_olympus_home(olympus_home)
    ctx_store = GlobalContextStore(
        home,
        profile_max_chars=max(1, profile_max_chars),
        project_max_chars=max(1, project_max_chars),
    )

    profile_snippet = ""
    try:
        profile_snippet = ctx_store.read_profile(max_chars=max(1, profile_max_chars)).strip()
    except (GlobalContextError, OSError):
        profile_snippet = ""

    project_snippet = ""
    global_db = home / "global.db"
    if workspace_root is not None and global_db.is_file():
        try:
            global_store = GlobalStore(global_db, read_only=True)
            project = global_store.get_project_by_root(workspace_root)
        except (GlobalStoreError, sqlite3.Error, OSError):
            project = None
        if project is not None and project.status == "active":
            try:
                project_snippet = ctx_store.read_project_context(
                    project.slug,
                    max_chars=max(1, project_max_chars),
                ).strip()
            except (GlobalContextError, OSError):
                project_snippet = ""

    return profile_snippet, project_snippet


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


def _workflow_dispatch_mode(definition: WorkflowDefinition) -> HermesDispatchMode:
    return "collaborative" if definition.autonomy == "gated" else "autonomous"


def _workflow_cost_tier(definition: WorkflowDefinition) -> str:
    if definition.cost_tier is not None:
        return definition.cost_tier
    if definition.autonomy == "read_only" or definition.family == "minimal":
        return "low"
    if definition.name in ("deliberative_blueprint", "pstack_arena"):
        return "very_high"
    if definition.stop_after in ("execute", "verify"):
        return "high"
    return "medium"


def _default_scope_enforcement(definition: WorkflowDefinition) -> ScopeEnforcement:
    if definition.name in _STRICT_SCOPE_WORKFLOWS or _workflow_requires_hillclimb_config(
        definition
    ):
        return "strict"
    return "advisory"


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
    """Render deterministic manifest metadata exposed to Hermes and Web/CLI callers."""
    entries: list[dict[str, Any]] = []
    ordered_names = sorted(
        catalog,
        key=lambda wf_name: (1 if catalog[wf_name].family == "direct" else 0, wf_name),
    )
    for name in ordered_names:
        definition = catalog[name]
        entries.append(
            {
                "name": definition.name,
                "family": definition.family,
                "autonomy": definition.autonomy,
                "cost_tier": _workflow_cost_tier(definition),
                "routing_cue": definition.routing_cue,
                "stop_after": definition.stop_after,
                "topology": definition.topology,
                "dispatch_mode": _workflow_dispatch_mode(definition),
                "default_scope_enforcement": _default_scope_enforcement(definition),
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


def _validate_hillclimb_command_safety(metric_command: str) -> str | None:
    """Reject shell chaining, redirection, and destructive/network binaries in LLM-proposed cmds."""
    cmd = metric_command.strip()
    if not cmd:
        return "hillclimb_config.metric_command must be non-empty."
    if _SHELL_METACHAR_RE.search(cmd):
        return (
            "hillclimb_config.metric_command must be a single direct benchmark command without "
            "shell chaining, pipes, redirection, or command substitution."
        )
    try:
        tokens = shlex.split(cmd)
    except ValueError as exc:
        return f"hillclimb_config.metric_command has invalid shell quoting: {exc}"
    if not tokens:
        return "hillclimb_config.metric_command must be non-empty."
    binary = Path(tokens[0]).name.lower()
    if binary in _FORBIDDEN_HILLCLIMB_BINARIES:
        return (
            f"hillclimb_config.metric_command binary '{binary}' is not permitted in "
            "model-proposed benchmark commands."
        )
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
    latest_pause: dict[str, Any] | None = None
    pending_gates: list[str] = []
    hermes_thread_id: str | None = None
    token_usage: dict[str, int] = {
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 0,
    }
    has_token_usage = False

    ledger = snap.get("budget_ledger")
    if isinstance(ledger, BudgetLedger) and (
        ledger.total_tokens > 0 or ledger.llm_calls_used > 0
    ):
        token_usage = {
            "llm_calls": ledger.llm_calls_used,
            "input_tokens": ledger.input_tokens,
            "output_tokens": ledger.output_tokens,
            "reasoning_tokens": ledger.reasoning_tokens,
            "cache_read_tokens": ledger.cache_read_tokens,
            "cache_write_tokens": ledger.cache_write_tokens,
            "total_tokens": ledger.total_tokens,
        }
        has_token_usage = True

    for ev in events:
        payload = ev.payload if isinstance(ev.payload, Mapping) else {}
        raw_meta = payload.get("metadata")
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        if hermes_thread_id is None:
            raw_tid = (
                payload.get("hermes_thread_id")
                or meta.get("hermes_thread_id")
                or payload.get("zeus_thread_id")
                or meta.get("zeus_thread_id")
            )
            if isinstance(raw_tid, str) and raw_tid.strip():
                hermes_thread_id = raw_tid.strip()
        for key in (
            "promoted_files",
            "applied_paths",
            "changed_paths",
            "changed_files",
            "modified_files",
        ):
            _add_files(payload.get(key))
        if not has_token_usage:
            raw_usage = payload.get("token_usage") or payload.get("usage")
            if isinstance(raw_usage, Mapping):
                in_tok = raw_usage.get("input_tokens")
                out_tok = raw_usage.get("output_tokens")
                tot_tok = raw_usage.get("total_tokens")
                if isinstance(in_tok, int) and isinstance(out_tok, int):
                    token_usage["llm_calls"] += 1
                    token_usage["input_tokens"] += in_tok
                    token_usage["output_tokens"] += out_tok
                    token_usage["total_tokens"] += (
                        tot_tok if isinstance(tot_tok, int) else (in_tok + out_tok)
                    )
                    has_token_usage = True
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
                "message",
                "assistant_reply",
                "workspace_path",
                "workspace_isolation",
                "turn_index",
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
            merged_summary = dict(summary)
            if (
                ev.event_type == "session.completed"
                and latest_completion is not None
                and latest_completion.get("event_type") == "craft.build_completed"
                and isinstance(latest_completion.get("summary"), Mapping)
            ):
                for key, value in latest_completion["summary"].items():
                    merged_summary.setdefault(key, value)
            latest_completion = {
                "event_type": ev.event_type,
                "stage": ev.stage,
                "seq": ev.event_seq,
                "summary": merged_summary,
            }
        elif ev.event_type in ("session.paused", "session.awaiting_human", "graph.paused"):
            gate_name = payload.get("gate") or payload.get("pause_gate")
            latest_pause = {
                "event_type": ev.event_type,
                "node": payload.get("node") or payload.get("paused_node"),
                "pause_kind": payload.get("pause_kind"),
                "gate": gate_name,
                "reason": str(payload.get("reason") or "")[:240],
            }
            if isinstance(gate_name, str) and gate_name and gate_name not in pending_gates:
                pending_gates.append(gate_name)

    run_status = snap.get("status")
    if run_status != RunStatus.AWAITING_HUMAN:
        pending_gates = []
    elif latest_pause is not None:
        latest_gate = latest_pause.get("gate")
        pending_gates = [latest_gate] if isinstance(latest_gate, str) and latest_gate else []

    return {
        "changed_files": changed_files[:50],
        "hermes_thread_id": hermes_thread_id,
        "latest_pause": latest_pause,
        "pending_gates": pending_gates,
        "token_usage": token_usage if has_token_usage else None,
        "verification_summary": {
            "total_tasks": total_tasks,
            "accepted_tasks": accepted_tasks,
            "failed_tasks": failed_tasks,
            "blocked_tasks": blocked_tasks,
            "latest_verification": latest_verification,
            "latest_completion": latest_completion,
        },
    }


class HermesToolkit:
    """Read-only workspace tools composed with Hermes's 4 deterministic control tools."""

    def __init__(
        self,
        *,
        store: RunStore,
        catalog: Mapping[str, WorkflowDefinition],
        run_dispatcher: HermesRunDispatcher,
        workspace_root: Path | None = None,
        workspace_id: str | None = None,
        default_workspace_mode: WorkspaceModeName = "brownfield",
        default_base_ref: str | None = None,
        default_scope_paths: Sequence[str] = (),
        default_scope_enforcement: ScopeEnforcement | None = None,
        inherited_constraints: Sequence[str] = (),
        default_hillclimb_config: Mapping[str, Any] | None = None,
        max_dispatches_per_turn: int | None = None,
        require_explicit_hillclimb_config: bool = False,
        freshness_check: Callable[[], None] | None = None,
        turn_fence: tuple[str, int, int] | None = None,
        thread_id: str | None = None,
        execution_tracker: RunExecutionTracker | None = None,
    ) -> None:
        self.store = store
        self.catalog = dict(catalog)
        self.run_dispatcher = run_dispatcher
        self.workspace_root = workspace_root.resolve() if workspace_root is not None else None
        self.workspace_id = workspace_id
        self.default_workspace_mode = default_workspace_mode
        self.default_base_ref = default_base_ref
        norm_default_scope, _ = _normalize_scope_paths(
            list(default_scope_paths) if default_scope_paths else None,
            workspace_root=self.workspace_root,
        )
        self.default_scope_paths = norm_default_scope
        self.default_scope_enforcement = default_scope_enforcement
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
        self.thread_id = thread_id
        self._execution_tracker = execution_tracker
        self._workspace_toolkit: WorkspaceToolkit | None = None
        if self.workspace_root is not None and self.workspace_root.exists():
            self._workspace_toolkit = WorkspaceToolkit(
                self.workspace_root,
                allowed_write_scope=(),
                read_only=True,
            )
        self.dispatched_runs: list[HermesDispatchedRun] = []
        self.dispatch_requests: list[HermesDispatchRequest] = []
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
                        "scope_enforcement": {
                            "type": "string",
                            "enum": ["advisory", "strict"],
                            "description": (
                                "Optional scope boundary mode: 'strict' locks DiffGate/plan "
                                "write_scope to scope_paths; bounded workflows and caller locks "
                                "always enforce 'strict'."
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
                description=(
                    "List recent workflow runs in the current workspace (newest first). "
                    "Pass thread_only=true to filter to runs dispatched by the current "
                    "Hermes thread."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "description": "Maximum number of runs to return (default 10).",
                        },
                        "thread_only": {
                            "type": "boolean",
                            "description": "When true, return only runs dispatched by this thread.",
                        },
                    },
                    "additionalProperties": False,
                },
            ),
            "get_run_receipt": ToolSpec(
                name="get_run_receipt",
                description=(
                    "Read a compact status and acceptance receipt summary for one run_id, "
                    "a batch of run_ids, or all runs in the current Hermes thread "
                    "(thread_only=true)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "run_id": {"type": "string", "description": "Single target run ID."},
                        "run_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Batch of up to 20 run IDs to aggregate.",
                        },
                        "thread_only": {
                            "type": "boolean",
                            "description": (
                                "When true, aggregate receipts for runs dispatched by this thread."
                            ),
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 200,
                            "description": (
                                "Optional max receipts returned in batch/thread mode (newest "
                                "first; summary still reports total_matching)."
                            ),
                        },
                    },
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
            if tool_name not in _ALLOWED_HERMES_TOOLS:
                return (
                    False,
                    f"Hermes is strictly read-only and may not call '{tool_name}'. "
                    f"Allowed tools: {', '.join(sorted(_ALLOWED_HERMES_TOOLS))}.",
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
        # Unbound Hermes thread may only view unbound runs, never leak bound repos.
        return run_record.get("workspace_id") is None and not run_record.get("workspace_root")

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in _ALLOWED_HERMES_TOOLS:
            output = (
                f"Error: Hermes is strictly read-only and cannot execute '{name}'. "
                f"Allowed tools: {', '.join(sorted(_ALLOWED_HERMES_TOOLS))}"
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

    @staticmethod
    def _check_json_schema_value(
        key: str, value: Any, prop_schema: Mapping[str, Any]
    ) -> str | None:
        expected_type = prop_schema.get("type")
        if expected_type == "string":
            if not isinstance(value, str):
                return f"argument '{key}' must be a string."
        elif expected_type == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                return f"argument '{key}' must be an integer."
            minimum = prop_schema.get("minimum")
            maximum = prop_schema.get("maximum")
            if isinstance(minimum, int) and value < minimum:
                return f"argument '{key}' must be >= {minimum}."
            if isinstance(maximum, int) and value > maximum:
                return f"argument '{key}' must be <= {maximum}."
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                return f"argument '{key}' must be a boolean."
        elif expected_type == "object":
            if not isinstance(value, Mapping):
                return f"argument '{key}' must be a JSON object."
        elif expected_type == "array":
            if not isinstance(value, list):
                return f"argument '{key}' must be a list."
            item_schema = prop_schema.get("items")
            if isinstance(item_schema, Mapping) and item_schema.get("type") == "string":
                for idx, item in enumerate(value):
                    if not isinstance(item, str):
                        return f"argument '{key}[{idx}]' must be a string."
        allowed_enum = prop_schema.get("enum")
        if isinstance(allowed_enum, list) and value not in allowed_enum:
            return f"argument '{key}' must be one of {allowed_enum}."
        return None

    def _validate_control_arguments(
        self, tool_name: str, arguments: Mapping[str, Any]
    ) -> str | None:
        spec = self._control_specs.get(tool_name)
        if spec is None:
            return f"unknown tool '{tool_name}'."
        if not isinstance(arguments, Mapping):
            return f"{tool_name} arguments must be a JSON object."
        props = spec.parameters.get("properties", {})
        allowed = set(props.keys())
        unexpected = sorted(str(key) for key in arguments if str(key) not in allowed)
        if unexpected:
            return (
                f"{tool_name} received unsupported argument(s): {', '.join(unexpected)}. "
                f"Allowed keys: {', '.join(sorted(allowed)) or '(none)'}."
            )
        for key, value in arguments.items():
            prop_schema = props.get(key)
            if isinstance(prop_schema, Mapping):
                type_err = self._check_json_schema_value(str(key), value, prop_schema)
                if type_err is not None:
                    return f"{tool_name} invalid argument: {type_err}"
        return None

    def _exec_list_workflows(self, arguments: Mapping[str, Any]) -> str:
        arg_err = self._validate_control_arguments("list_workflows", arguments)
        if arg_err is not None:
            err = f"Error: {arg_err}"
            self._record_trace("list_workflows", arguments, ok=False, summary=err)
            return err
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
        arg_err = self._validate_control_arguments("dispatch_run", arguments)
        if arg_err is not None:
            err = f"Error: {arg_err}"
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err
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

        workflow_default_enforcement = _default_scope_enforcement(definition)
        raw_enforcement = arguments.get("scope_enforcement")
        if raw_enforcement is not None and raw_enforcement not in ("advisory", "strict"):
            err = "Error: scope_enforcement must be 'advisory' or 'strict'."
            self._record_trace("dispatch_run", arguments, ok=False, summary=err)
            return err
        if self.default_scope_enforcement == "strict" or workflow_default_enforcement == "strict":
            scope_enforcement: ScopeEnforcement = "strict"
        elif raw_enforcement in ("advisory", "strict"):
            scope_enforcement = raw_enforcement
        else:
            scope_enforcement = self.default_scope_enforcement or workflow_default_enforcement

        caller_locked_scope = (
            list(self.default_scope_paths)
            if self.default_scope_enforcement == "strict" and self.default_scope_paths
            else []
        )
        if caller_locked_scope:
            if not scope_paths:
                scope_paths = list(caller_locked_scope)
            else:
                escaped = [
                    p
                    for p in scope_paths
                    if not scope_entry_within_bounds(p, caller_locked_scope)
                ]
                if escaped:
                    err = (
                        f"Error: scope_paths {escaped} escapes caller-locked strict scope "
                        f"{caller_locked_scope}."
                    )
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
                cmd_err = _validate_hillclimb_command_safety(validated.metric_command)
                if cmd_err is not None:
                    err = f"Error: {cmd_err}"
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
                    parsed_hc = HillclimbConfig.model_validate(dict(raw_hc))
                except ValidationError as exc:
                    err = f"Error: invalid hillclimb_config: {exc}"
                    self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                    return err
                cmd_err = _validate_hillclimb_command_safety(parsed_hc.metric_command)
                if cmd_err is not None:
                    err = f"Error: {cmd_err}"
                    self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                    return err
                validated_hc = parsed_hc.model_dump(mode="json")

        if validated_hc is not None:
            hc_scope = list(validated_hc.get("write_scope") or [])
            strict_bound = caller_locked_scope or (
                scope_paths if scope_enforcement == "strict" and scope_paths else []
            )
            if strict_bound and self.default_hillclimb_config is None:
                escaped_hc = [
                    p for p in hc_scope if not scope_entry_within_bounds(p, strict_bound)
                ]
                if escaped_hc:
                    err = (
                        f"Error: hillclimb_config.write_scope {escaped_hc} escapes strict "
                        f"authorized scope_paths {strict_bound}."
                    )
                    self._record_trace("dispatch_run", arguments, ok=False, summary=err)
                    return err

        request = HermesDispatchRequest(
            workflow_name=definition.name,
            title=title,
            raw_input=raw_input,
            scope_paths=scope_paths,
            scope_enforcement=scope_enforcement,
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

    def _thread_dispatched_run_ids(self) -> list[str]:
        run_ids: list[str] = []
        seen: set[str] = set()
        if self.thread_id is not None:
            for msg in self.store.list_hermes_messages(self.thread_id):
                for run in msg.dispatched_runs:
                    if run.run_id and run.run_id not in seen:
                        seen.add(run.run_id)
                        run_ids.append(run.run_id)
        for run in self.dispatched_runs:
            if run.run_id and run.run_id not in seen:
                seen.add(run.run_id)
                run_ids.append(run.run_id)
        return run_ids

    def _build_single_receipt(self, run_id: str) -> tuple[dict[str, Any] | None, str | None]:
        try:
            snap = self.store.get_run(run_id)
        except NotFoundError:
            return None, f"run '{run_id}' not found."
        if not self._run_in_scope(snap):
            return None, f"run '{run_id}' is outside this Hermes thread's workspace."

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
        live_state: Mapping[str, Any] | None = (
            self._execution_tracker.get_state(run_id)
            if self._execution_tracker is not None
            else None
        )
        receipt: dict[str, Any] = {
            "run_id": snap["run_id"],
            "title": snap["title"],
            "workflow_name": snap["workflow_name"],
            "status": snap["status"].value,
            "workspace_mode": snap.get("workspace_mode"),
            "task_type": snap.get("task_type"),
            "scope_paths": list(snap.get("scope_paths") or []),
            "unresolved_blockers": blockers[:10],
            "pending_gates": evidence["pending_gates"],
            "latest_pause": evidence["latest_pause"],
            "changed_files": evidence["changed_files"],
            "verification_summary": evidence["verification_summary"],
            "token_usage": evidence["token_usage"],
            "event_count": len(events),
            "recent_events": recent_events,
        }
        if live_state is not None:
            receipt["live_execution"] = dict(live_state)
        return receipt, None

    def _exec_list_runs(self, arguments: Mapping[str, Any]) -> str:
        arg_err = self._validate_control_arguments("list_runs", arguments)
        if arg_err is not None:
            err = f"Error: {arg_err}"
            self._record_trace("list_runs", arguments, ok=False, summary=err)
            return err
        raw_limit = arguments.get("limit", 10)
        limit = (
            max(1, min(50, int(raw_limit)))
            if isinstance(raw_limit, int) and not isinstance(raw_limit, bool)
            else 10
        )
        thread_only = bool(arguments.get("thread_only", False))
        thread_run_ids = set(self._thread_dispatched_run_ids()) if thread_only else None
        runs = self.store.list_runs(
            limit=max(limit, 50) if thread_only else limit,
            workspace_id=self.workspace_id,
            workspace_root=(self.workspace_root if self.workspace_id is None else None),
            unbound_only=(self.workspace_id is None and self.workspace_root is None),
        )
        compact: list[dict[str, Any]] = []
        for r in runs:
            if thread_run_ids is not None and r["run_id"] not in thread_run_ids:
                continue
            entry: dict[str, Any] = {
                "run_id": r["run_id"],
                "title": r["title"],
                "workflow_name": r["workflow_name"],
                "status": r["status"],
                "task_type": r.get("task_type"),
                "updated_at": r.get("updated_at"),
            }
            if self._execution_tracker is not None:
                live = self._execution_tracker.get_state(r["run_id"])
                if live is not None:
                    entry["live_state"] = live.get("state")
            compact.append(entry)
            if len(compact) >= limit:
                break
        self._record_trace(
            "list_runs",
            arguments,
            ok=True,
            summary=f"listed {len(compact)} runs",
        )
        return json.dumps({"runs": compact}, ensure_ascii=False, indent=2)

    def _exec_get_run_receipt(self, arguments: Mapping[str, Any]) -> str:
        arg_err = self._validate_control_arguments("get_run_receipt", arguments)
        if arg_err is not None:
            err = f"Error: {arg_err}"
            self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
            return err

        raw_run_id = str(arguments.get("run_id") or "").strip()
        raw_run_ids = arguments.get("run_ids")
        thread_only = bool(arguments.get("thread_only", False))
        raw_limit = arguments.get("limit")
        receipt_limit = (
            max(1, min(200, int(raw_limit)))
            if isinstance(raw_limit, int) and not isinstance(raw_limit, bool)
            else 50
        )

        # Backward-compatible single run lookup
        if raw_run_id and raw_run_ids is None and not thread_only:
            receipt, rec_err = self._build_single_receipt(raw_run_id)
            if rec_err is not None or receipt is None:
                err = f"Error: {rec_err}"
                self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
                return err
            self._record_trace(
                "get_run_receipt",
                arguments,
                ok=True,
                summary=f"read receipt for {raw_run_id} ({receipt['status']})",
            )
            return json.dumps(receipt, ensure_ascii=False, indent=2)

        target_ids: list[str] = []
        seen_ids: set[str] = set()
        if raw_run_id:
            seen_ids.add(raw_run_id)
            target_ids.append(raw_run_id)
        if raw_run_ids is not None:
            if not isinstance(raw_run_ids, list):
                err = "Error: run_ids must be a list of run ID strings."
                self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
                return err
            for item in raw_run_ids:
                cleaned = str(item).strip()
                if cleaned and cleaned not in seen_ids:
                    seen_ids.add(cleaned)
                    target_ids.append(cleaned)
        if thread_only:
            # Order newest-first so recent dispatches are never silently dropped behind old runs.
            for tid_run in reversed(self._thread_dispatched_run_ids()):
                if tid_run not in seen_ids:
                    seen_ids.add(tid_run)
                    target_ids.append(tid_run)

        if not target_ids and not thread_only:
            err = (
                "Error: get_run_receipt requires 'run_id', 'run_ids', or 'thread_only=true'."
            )
            self._record_trace("get_run_receipt", arguments, ok=False, summary=err)
            return err

        receipts: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
        by_status: dict[str, int] = {}
        active_run_ids: list[str] = []
        awaiting_human_run_ids: list[str] = []
        completed_run_ids: list[str] = []
        failed_run_ids: list[str] = []
        total_matching = len(target_ids)
        for rid in target_ids:
            rec, rec_err = self._build_single_receipt(rid)
            if rec_err is not None or rec is None:
                errors[rid] = rec_err or "unknown error"
                continue
            status_val = str(rec["status"])
            by_status[status_val] = by_status.get(status_val, 0) + 1
            live_status = (
                str(rec["live_execution"].get("state"))
                if isinstance(rec.get("live_execution"), Mapping)
                else None
            )
            if live_status in ("queued", "running") or status_val in ("running", "created"):
                active_run_ids.append(rid)
            elif status_val == "awaiting_human":
                awaiting_human_run_ids.append(rid)
            elif status_val == "completed":
                completed_run_ids.append(rid)
            elif status_val in ("failed", "cancelled", "halted"):
                failed_run_ids.append(rid)
            if len(receipts) < receipt_limit:
                receipts.append(rec)

        aggregate = {
            "summary": {
                "total": sum(by_status.values()),
                "total_matching": total_matching,
                "returned": len(receipts),
                "limit": receipt_limit,
                "truncated": len(receipts) < sum(by_status.values()),
                "by_status": by_status,
                "active_run_ids": active_run_ids,
                "awaiting_human_run_ids": awaiting_human_run_ids,
                "completed_run_ids": completed_run_ids,
                "failed_run_ids": failed_run_ids,
            },
            "receipts": receipts,
            "errors": errors,
        }
        self._record_trace(
            "get_run_receipt",
            arguments,
            ok=True,
            summary=(
                f"aggregated {sum(by_status.values())} runs "
                f"(returned {len(receipts)}, {len(errors)} errors)"
            ),
        )
        return json.dumps(aggregate, ensure_ascii=False, indent=2)


class HermesService:
    """Workspace-scoped Hermes Project Chief-of-Staff orchestration service.

    Designed for direct reuse across CLI, ``SessionRunner --workflow auto``,
    trajectory evals, and future Ariadne Web REST/SSE handlers.
    """

    def __init__(
        self,
        *,
        store: RunStore,
        provider: LLMProvider,
        config: HermesConfig | None = None,
        run_dispatcher: HermesRunDispatcher | None = None,
        execution_tracker: RunExecutionTracker | None = None,
    ) -> None:
        self.store = store
        self.provider = provider
        self.config = config or HermesConfig()
        self._run_dispatcher = run_dispatcher
        self._execution_tracker = execution_tracker

    def build_workflow_catalog(self) -> list[dict[str, Any]]:
        catalog = load_workflow_catalog(self.config.custom_workflows)
        return summarize_workflow_catalog(catalog)

    def get_or_create_thread(
        self,
        *,
        workspace_id: str | None = None,
        workspace_root: Path | str | None = None,
        title: str | None = None,
    ) -> HermesThread:
        effective_ws_id = workspace_id if workspace_id is not None else self.config.workspace_id
        effective_ws_root = (
            workspace_root if workspace_root is not None else self.config.workspace_root
        )
        return self.store.get_or_create_hermes_thread(
            workspace_id=effective_ws_id,
            workspace_root=effective_ws_root,
            title=title,
        )

    def get_thread(self, thread_id: str) -> HermesThread | None:
        return self.store.get_hermes_thread(thread_id)

    def list_threads(
        self,
        *,
        workspace_id: str | None = None,
        limit: int = 50,
    ) -> list[HermesThread]:
        return self.store.list_hermes_threads(workspace_id=workspace_id, limit=limit)

    def list_messages(
        self,
        thread_id: str,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[HermesMessage]:
        return self.store.list_hermes_messages(thread_id, after_seq=after_seq, limit=limit)

    def reset_thread(self, thread_id: str) -> int:
        return self.store.reset_hermes_thread(thread_id)

    def _assert_thread_matches_config(self, thread: HermesThread) -> None:
        if (
            self.config.workspace_id is not None
            and thread.workspace_id is not None
            and self.config.workspace_id != thread.workspace_id
        ):
            raise ValueError(
                f"Hermes thread '{thread.thread_id}' is bound to workspace_id "
                f"'{thread.workspace_id}', not '{self.config.workspace_id}'"
            )
        if self.config.workspace_root is not None and thread.workspace_root is not None:
            cfg_root = self.config.workspace_root.resolve()
            thr_root = Path(thread.workspace_root).resolve()
            if cfg_root != thr_root:
                raise ValueError(
                    f"Hermes thread '{thread.thread_id}' is bound to workspace "
                    f"'{thr_root}', not '{cfg_root}'"
                )

    def _default_dispatcher(self, thread: HermesThread) -> HermesRunDispatcher:
        bound_root = Path(thread.workspace_root) if thread.workspace_root else None
        bound_ws_id = thread.workspace_id

        def _dispatch(req: HermesDispatchRequest) -> HermesDispatchedRun:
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
                actor="hermes",
                hermes_turn_fence=req.turn_fence,
            )
            payload: dict[str, Any] = {
                "raw_input": req.raw_input,
                "constraints": list(req.constraints),
                "workspace_id": bound_ws_id,
                "workspace_mode": req.workspace_mode,
                "task_type": req.task_type,
                "base_ref": req.base_ref,
                "scope_paths": list(req.scope_paths),
                "scope_enforcement": req.scope_enforcement,
                "dispatched_by": "hermes",
                "hermes_thread_id": thread.thread_id,
                "hermes_rationale": req.rationale,
            }
            if req.hillclimb_config is not None:
                payload["hillclimb_config"] = dict(req.hillclimb_config)
            self.store.append_event(
                run_id=run_id,
                stage="graph",
                event_type="graph.input_recorded",
                actor="hermes",
                payload=payload,
            )
            return HermesDispatchedRun(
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

    def _build_context_preamble(
        self,
        *,
        thread: HermesThread,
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
        if self.config.default_scope_enforcement:
            ws_lines.append(f"default_scope_enforcement: {self.config.default_scope_enforcement}")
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
                f"cost={wf['cost_tier']}",
                f"stop_after={wf['stop_after']}",
                f"mode={wf['dispatch_mode']}",
                "mutates=yes" if wf["mutates_workspace"] else "mutates=no",
                f"scope={wf['default_scope_enforcement']}",
            ]
            if wf["requires_workspace"]:
                flags.append("requires_ws=yes")
            if wf["requires_hillclimb_config"]:
                flags.append("REQUIRES=hillclimb_config")
            cue = str(wf.get("routing_cue") or wf.get("description") or "").strip()
            scenarios = "; ".join(wf["applicable_scenarios"][:3])
            anti = "; ".join(wf["anti_patterns"][:2])
            detail_lines = [f"- `{wf['name']}` ({', '.join(flags)})"]
            if cue:
                detail_lines.append(f"  cue: {cue}")
            if scenarios:
                detail_lines.append(f"  use: {scenarios}")
            if anti:
                detail_lines.append(f"  avoid: {anti}")
            wf_lines.append("\n".join(detail_lines))
        sections.append("## Available Workflows\n" + "\n".join(wf_lines))

        global_snippet = self.config.global_context_snippet.strip()[:3_000]
        if global_snippet:
            sections.append(f"## Global Preferences & Rules (Read-Only)\n{global_snippet}")

        project_snippet = self.config.project_context_snippet.strip()[:2_000]
        if project_snippet:
            sections.append(f"## Project Context (Read-Only)\n{project_snippet}")

        return "\n\n".join(sections)

    @staticmethod
    def _is_failed_empty_assistant_turn(msg: HermesMessage) -> bool:
        return (
            msg.role == "assistant"
            and not msg.dispatched_runs
            and (
                msg.content.startswith("Hermes stopped (provider_error:")
                or msg.content.startswith("Zeus stopped (provider_error:")
            )
        )

    def _build_turn_messages(
        self,
        *,
        thread: HermesThread,
        history: Sequence[HermesMessage],
        user_message: str,
        catalog_summary: Sequence[Mapping[str, Any]],
        constraints: Sequence[str],
    ) -> list[ChatMessage]:
        preamble = self._build_context_preamble(
            thread=thread,
            catalog_summary=catalog_summary,
            constraints=constraints,
        )
        # Group cleaned history into complete (user, assistant) turn pairs so Q&A pairs are
        # never split or orphaned when sliced by history_limit, and enforce one unified
        # history_char_budget across verbatim tail + dispatched run ledger + folded summary.
        turn_units: list[list[HermesMessage]] = []
        idx = 0
        raw_recent = (
            list(history[-self.config.history_limit :])
            if self.config.history_limit > 0
            else []
        )
        while idx < len(raw_recent):
            cur = raw_recent[idx]
            if cur.role == "user":
                if idx + 1 < len(raw_recent) and raw_recent[idx + 1].role == "assistant":
                    nxt = raw_recent[idx + 1]
                    if not self._is_failed_empty_assistant_turn(nxt):
                        turn_units.append([cur, nxt])
                    idx += 2
                    continue
                idx += 1
                continue
            # Drop orphaned assistant messages whose user prompt was sliced off or missing.
            idx += 1

        def _render_msg(msg: HermesMessage) -> ChatMessage:
            content = msg.content
            if msg.dispatched_runs:
                tags = ", ".join(
                    f"{r.workflow_name}:{r.run_id}({r.status})" for r in msg.dispatched_runs
                )
                content = f"{content}\n[dispatched: {tags}]"
            role: Literal["user", "assistant"] = "user" if msg.role == "user" else "assistant"
            return ChatMessage(role=role, content=content)

        budget = max(0, self.config.history_char_budget)
        recent_cap = max(2, self.config.history_recent_messages)

        # 1) Build pinned dispatched-runs ledger strictly within budget.
        all_dispatched_lines: list[str] = []
        seen_runs: set[str] = set()
        for unit in turn_units:
            for msg in unit:
                for run in msg.dispatched_runs:
                    if run.run_id in seen_runs:
                        continue
                    seen_runs.add(run.run_id)
                    scope_note = (
                        f" scope={','.join(run.scope_paths[:4])}" if run.scope_paths else ""
                    )
                    all_dispatched_lines.append(
                        f"- {run.run_id}: {run.workflow_name} [{run.status}] "
                        f"{run.title}{scope_note}"
                    )

        ledger_header = "## Thread Dispatched Runs Ledger\n"
        summary_header = "## Folded Earlier Conversation Summary\n"
        used_chars = 0
        dispatched_ledger: list[str] = []
        if all_dispatched_lines and budget > len(ledger_header):
            ledger_cap = min(budget, max(len(ledger_header), budget // 2))
            ledger_used = len(ledger_header)
            for line in reversed(all_dispatched_lines[-20:]):
                cost = len(line) + (1 if dispatched_ledger else 0)
                if ledger_used + cost > ledger_cap:
                    break
                dispatched_ledger.append(line)
                ledger_used += cost
            dispatched_ledger.reverse()
            if dispatched_ledger:
                used_chars += ledger_used

        # 2) Pack newest whole turn units verbatim without splitting any user+assistant pair.
        selected_units: list[list[ChatMessage]] = []
        selected_msg_count = 0
        split_at = 0
        for u_idx in range(len(turn_units) - 1, -1, -1):
            unit_msgs = [_render_msg(m) for m in turn_units[u_idx]]
            unit_chars = sum(len(m.content) for m in unit_msgs)
            if (
                selected_msg_count + len(unit_msgs) > recent_cap
                or used_chars + unit_chars > budget
            ):
                split_at = u_idx + 1
                break
            selected_units.append(unit_msgs)
            selected_msg_count += len(unit_msgs)
            used_chars += unit_chars
        selected_units.reverse()
        verbatim_tail = [m for unit in selected_units for m in unit]

        # 3) Fold earlier turns strictly within remaining budget.
        folded_lines: list[str] = []
        folded_source = [m for unit in turn_units[:split_at] for m in unit]
        remaining = budget - used_chars
        if folded_source and remaining > len(summary_header) + 16:
            folded_used = len(summary_header)
            for msg in folded_source:
                snippet = " ".join(msg.content.split())[:100]
                line = f"- [{msg.role}] {snippet}"
                cost = len(line) + (1 if folded_lines else 0)
                if folded_used + cost > remaining:
                    avail = remaining - folded_used - (1 if folded_lines else 0)
                    if avail >= 16:
                        folded_lines.append(line[:avail])
                    break
                folded_lines.append(line)
                folded_used += cost

        system_parts = [_HERMES_SYSTEM_PROMPT.strip(), preamble]
        if dispatched_ledger:
            system_parts.append(ledger_header + "\n".join(dispatched_ledger))
        if folded_lines:
            system_parts.append(summary_header + "\n".join(folded_lines))

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content="\n\n".join(system_parts))
        ]
        messages.extend(verbatim_tail)
        messages.append(ChatMessage(role="user", content=user_message))
        return messages

    def send_message(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        constraints: Sequence[str] = (),
        hillclimb_config: Mapping[str, Any] | None = None,
        run_dispatcher: HermesRunDispatcher | None = None,
    ) -> tuple[HermesTurnResult, list[HermesDispatchRequest]]:
        """Process one user turn through Hermes and persist both turns in SQLite.

        Enforces workspace binding against the resolved thread and fences assistant
        commits against concurrent turns or mid-turn thread resets via ``generation``
        and ``expected_prev_seq``.
        """
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Hermes message must be non-empty")

        if thread_id is not None:
            existing = self.store.get_hermes_thread(thread_id)
            if existing is None:
                raise NotFoundError(f"Hermes thread '{thread_id}' not found")
            self._assert_thread_matches_config(existing)
            thread = existing
        else:
            thread = self.get_or_create_thread()

        turn_generation = thread.generation
        prior_history = self.store.list_hermes_messages(thread.thread_id)
        expected_before_user = prior_history[-1].seq if prior_history else 0
        user_msg = self.store.append_hermes_message(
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
            self.store.assert_hermes_turn_fresh(
                thread.thread_id,
                expected_generation=turn_generation,
                expected_prev_seq=user_msg.seq,
            )

        turn_fence = (thread.thread_id, turn_generation, user_msg.seq)
        toolkit = HermesToolkit(
            store=self.store,
            catalog=catalog,
            run_dispatcher=dispatcher,
            workspace_root=effective_ws_root,
            workspace_id=thread.workspace_id,
            default_workspace_mode=self.config.default_workspace_mode,
            default_base_ref=self.config.default_base_ref,
            default_scope_paths=self.config.default_scope_paths,
            default_scope_enforcement=self.config.default_scope_enforcement,
            inherited_constraints=constraints,
            default_hillclimb_config=hillclimb_config,
            max_dispatches_per_turn=self.config.max_dispatches_per_turn,
            require_explicit_hillclimb_config=self.config.require_explicit_hillclimb_config,
            freshness_check=_check_turn_fresh,
            turn_fence=turn_fence,
            thread_id=thread.thread_id,
            execution_tracker=self._execution_tracker,
        )
        initial_messages = self._build_turn_messages(
            thread=thread,
            history=prior_history,
            user_message=clean_message,
            catalog_summary=catalog_summary,
            constraints=constraints,
        )
        loop_result = _run_hermes_router_turn(
            provider=self.provider,
            toolkit=toolkit,
            initial_messages=initial_messages,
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
                reply_text = f"Hermes stopped ({loop_result.stop_reason}) without a response."

        usage = {
            "input_tokens": loop_result.total_input_tokens,
            "output_tokens": loop_result.total_output_tokens,
        }
        assistant_msg = self.store.append_hermes_message(
            thread.thread_id,
            role="assistant",
            content=reply_text,
            dispatched_runs=toolkit.dispatched_runs,
            tool_trace=toolkit.tool_trace,
            token_usage=usage,
            expected_generation=turn_generation,
            expected_prev_seq=user_msg.seq,
        )
        updated_thread = self.store.get_hermes_thread(thread.thread_id) or thread
        turn_result = HermesTurnResult(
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
class _HermesRouterOutcome:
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


def _run_hermes_router_turn(
    *,
    provider: LLMProvider,
    toolkit: HermesToolkit,
    initial_messages: Sequence[ChatMessage],
    max_steps: int,
    temperature: float,
) -> _HermesRouterOutcome:
    """Bounded read-only CoS routing turn over Hermes's control/read tools."""
    messages: list[ChatMessage] = list(initial_messages)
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
            return _HermesRouterOutcome(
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
            return _HermesRouterOutcome(
                final_content=resp.content,
                steps_taken=provider_calls,
                stop_reason="completed" if resp.content.strip() else "max_steps",
                total_input_tokens=total_in,
                total_output_tokens=total_out,
            )
        if not resp.tool_calls:
            return _HermesRouterOutcome(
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

    return _HermesRouterOutcome(
        final_content="",
        steps_taken=provider_calls,
        stop_reason="max_steps",
        total_input_tokens=total_in,
        total_output_tokens=total_out,
    )


__all__ = [
    "HermesConfig",
    "HermesDispatchRequest",
    "HermesRunDispatcher",
    "HermesService",
    "HermesToolkit",
    "RunExecutionTracker",
    "ScopeEnforcement",
    "load_workflow_catalog",
    "resolve_hermes_context_snippets",
    "summarize_workflow_catalog",
]
