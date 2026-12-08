"""Declarative YAML workflow loading bound to Olympus stage node handlers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import yaml
from pydantic import Field

from olympus.core.contracts import (
    ChallengeItem,
    CritiqueSeverity,
    DesignSpec,
    GoalSpec,
    InputMaturity,
    RunStatus,
    SpecStatus,
    StrictModel,
    pending_blocking_challenge_ids,
    unresolved_fact_challenge_ids,
)
from olympus.core.control import RunControl
from olympus.core.dag import validate_design_spec, validate_goal_spec, validate_plan
from olympus.core.fingerprint import content_hash
from olympus.core.store import RunStore
from olympus.graph.engine import END, Graph, GraphPaused, Node
from olympus.graph.progress import GATE_SPECS, is_artifact_approved
from olympus.harness.activity import LiveActivity
from olympus.harness.driver import ActiveTurnHandle, DriverRegistry, ExecutionDriversConfig
from olympus.providers.base import LLMProvider
from olympus.stages.align import AlignStage
from olympus.stages.arena import ArenaStage
from olympus.stages.craft import CraftPause, CraftStage
from olympus.stages.deliberation import DeliberationStage, DirectionBlockedError
from olympus.stages.design import DesignStage, triage_input
from olympus.stages.hillclimb import HillclimbPause, HillclimbStage
from olympus.stages.orchestrate import OrchestrateStage

WORKFLOW_DIR = Path(__file__).resolve().parent / "workflows"

# A gate decider returns "auto_approve", "await_human", or "block" for one artifact gate.
GateDecider = Callable[[str, Any, "WorkflowRuntime", str], str]

_NODE_TYPES: tuple[str, ...] = (
    "intake_triage",
    "align_goal",
    "critic_parallel",
    "design_deliberate",
    "direction_gate",
    "design_spec",
    "validate_design",
    "pm_decompose",
    "validate_plan",
    "execute_task_dag",
    "human_gate",
    "explore_reproduce",
    "architect_sketch",
    "build_direct",
    "hygiene_pass",
    "interrogate_review",
    "verify_surface",
    "arena_race",
    "hillclimb_loop",
)


WorkflowAutonomy = Literal["gated", "autonomous_hard_stops", "read_only"]
WorkflowStopAfter = Literal["goal", "design", "plan", "execute", "verify", "report"]
WorkflowGod = Literal["prometheus", "athena", "hephaestus", "momus", "argus"]
WorkflowCostTier = Literal["low", "medium", "high", "very_high"]
WorkflowContinuationMode = Literal["structured", "conversational"]

# Grandfathered builtin workflow hashes kept resumable across deliberate topology slimming.
_LEGACY_COMPATIBLE_WORKFLOW_HASHES: dict[str, frozenset[str]] = {
    "pstack_bugfix": frozenset(
        {
            "sha256:de29f255ff0c64f35d9060e199d66a3d938d8e5cbcd4b6a33e7239ffb02c8dbe",
            "sha256:80113e28e2fabda672bc775ff318871f7b1dae82759865fa0afcdac95837b51d",
            "sha256:494f1d38eca1f8869d771c0beb3c269b840a369f62590ecd4b2955c0cf7c0f40",
        }
    ),
}


def _is_none(value: object) -> bool:
    return value is None


def _is_empty_seq(value: object) -> bool:
    return not value


def _is_default_family(value: object) -> bool:
    return value == "sdlc"


def _is_default_autonomy(value: object) -> bool:
    return value == "gated"


def _is_default_continuation_mode(value: object) -> bool:
    return value == "structured"


class WorkflowNodeDef(StrictModel):
    name: str = Field(min_length=1)
    type: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    max_visits: int = Field(default=1, ge=1)
    on_error: str | None = None
    god: WorkflowGod | None = Field(default=None, exclude_if=_is_none)
    phase: str | None = Field(default=None, exclude_if=_is_none)
    role: str | None = Field(default=None, exclude_if=_is_none)
    skill_refs: list[str] = Field(default_factory=list, exclude_if=_is_empty_seq)


class WorkflowEdgeDef(StrictModel):
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)


class WorkflowRouterDef(StrictModel):
    at: str = Field(min_length=1)
    key: str = "route"
    rules: dict[str, str] = Field(default_factory=dict)
    default: str = END


_DESCRIPTIVE_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "family",
        "autonomy",
        "cost_tier",
        "routing_cue",
        "applicable_scenarios",
        "anti_patterns",
    }
)
_SDLC_WATERFALL_NODE_TYPES: frozenset[str] = frozenset(
    {
        "align_goal",
        "design_spec",
        "validate_design",
        "pm_decompose",
        "validate_plan",
        "execute_task_dag",
    }
)


GateMode = Literal["require_human", "auto_if_clean", "auto"]


class StageGatePolicy(StrictModel):
    """Per-gate configurable HITL policy usable on both WorkflowDefinition and WorkflowRuntime."""

    gate_spec: GateMode = "require_human"
    gate_direction: GateMode = "require_human"
    gate_design: GateMode = "require_human"
    gate_plan: GateMode = "require_human"

    def mode_for(self, gate: str) -> GateMode:
        if gate in ("spec", "direction", "design", "plan"):
            return cast(GateMode, getattr(self, f"gate_{gate}"))
        return "require_human"

    def __call__(
        self, gate: str, artifact: Any, runtime: WorkflowRuntime | None, run_id: str
    ) -> str:
        return _decide_stage_gate(self.mode_for(gate), gate, artifact, runtime, run_id)


class WorkflowDefinition(StrictModel):
    name: str = Field(min_length=1)
    description: str = ""
    family: str = Field(default="sdlc", exclude_if=_is_default_family)
    autonomy: WorkflowAutonomy = Field(default="gated", exclude_if=_is_default_autonomy)
    cost_tier: WorkflowCostTier | None = Field(default=None, exclude_if=_is_none)
    routing_cue: str = Field(default="", exclude_if=_is_empty_seq)
    applicable_scenarios: list[str] = Field(default_factory=list, exclude_if=_is_empty_seq)
    anti_patterns: list[str] = Field(default_factory=list, exclude_if=_is_empty_seq)
    stop_after: WorkflowStopAfter = "plan"
    topology: str = "modular_product"
    continuation_mode: WorkflowContinuationMode = Field(
        default="structured", exclude_if=_is_default_continuation_mode
    )
    nodes: list[WorkflowNodeDef] = Field(min_length=1)
    edges: list[WorkflowEdgeDef] = Field(default_factory=list)
    routers: list[WorkflowRouterDef] = Field(default_factory=list)
    gates: dict[str, bool] = Field(default_factory=dict)
    gate_policy: StageGatePolicy | None = Field(default=None, exclude_if=_is_none)

    def _hash_payload(self) -> dict[str, Any]:
        """Executable graph structure payload excluding descriptive manifest metadata."""
        return self.model_dump(mode="json", exclude=set(_DESCRIPTIVE_MANIFEST_FIELDS))

    def execution_hash(self) -> str:
        """Return a deterministic SHA-256 fingerprint of executable graph structure."""
        return content_hash(self._hash_payload())

    @property
    def content_hash(self) -> str:
        """Return the legacy full-model SHA-256 fingerprint for backward-compatible resume."""
        return content_hash(self.model_dump(mode="json"))

    def compatible_hashes(self) -> set[str]:
        """Return current and explicitly grandfathered builtin workflow hashes for resume.

        Grandfathered hashes apply ONLY when this definition matches the current builtin
        executable graph of the same name (never to an unrelated custom YAML sharing the name).
        """
        current_exec = self.execution_hash()
        hashes = {current_exec, self.content_hash}
        legacy = _LEGACY_COMPATIBLE_WORKFLOW_HASHES.get(self.name)
        if legacy and (WORKFLOW_DIR / f"{self.name}.yaml").is_file():
            builtin_def = load_workflow(self.name)
            if builtin_def.execution_hash() == current_exec:
                hashes.update(legacy)
        return hashes

    def uses_sdlc_artifacts(self) -> bool:
        """Return whether this workflow executes legacy SDLC artifact nodes."""
        return any(node.type in _SDLC_WATERFALL_NODE_TYPES for node in self.nodes)

    def node(self, name: str) -> WorkflowNodeDef | None:
        return next((n for n in self.nodes if n.name == name), None)

    def align_strict_canonical(self) -> bool:
        """Return the ``align_goal`` node's canonical-contract switch."""
        for node in self.nodes:
            if node.type == "align_goal":
                return bool(node.params.get("strict_canonical", True))
        return True


@dataclass
class WorkflowRuntime:
    """Everything node handlers may touch while a workflow executes."""

    store: RunStore
    workspace_root: Path
    artifacts_root: Path
    provider: LLMProvider
    auto_approve: bool = False
    approver: str = "zeus"
    enable_critique: bool = False
    max_steps: int = 16
    worker_max_steps: int | None = None
    apply_to_workspace: bool = False
    topology: str = "modular_product"
    extra: dict[str, Any] = field(default_factory=dict)
    gate_policy: GateDecider | StageGatePolicy | None = None
    sandbox_root: Path | None = None
    execution_drivers: ExecutionDriversConfig = field(
        default_factory=ExecutionDriversConfig.resolve
    )
    driver_registry: DriverRegistry = field(default_factory=DriverRegistry)
    model_provider: Callable[[str], LLMProvider] | None = None
    on_driver_handle: Callable[[ActiveTurnHandle], None] | None = None
    live_activity: LiveActivity | None = None


def _runtime(state: Mapping[str, Any]) -> WorkflowRuntime:
    runtime = state.get("_runtime")
    if not isinstance(runtime, WorkflowRuntime):
        raise RuntimeError("Workflow node requires a '_runtime' WorkflowRuntime in state")
    return runtime


def _run_id(state: Mapping[str, Any]) -> str:
    run_id = state.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise RuntimeError("Workflow node requires a 'run_id' in state")
    return run_id


def _align_stage(runtime: WorkflowRuntime) -> AlignStage:
    return AlignStage(
        store=runtime.store,
        provider=runtime.provider,
        workspace_root=runtime.workspace_root,
        trace_dir=runtime.artifacts_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
    )


def _design_stage(runtime: WorkflowRuntime) -> DesignStage:
    return DesignStage(
        store=runtime.store,
        provider=runtime.provider,
        workspace_root=runtime.workspace_root,
        artifacts_root=runtime.artifacts_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
    )


def _deliberation_stage(runtime: WorkflowRuntime) -> DeliberationStage:
    return DeliberationStage(
        store=runtime.store,
        provider=runtime.provider,
        workspace_root=runtime.workspace_root,
        artifacts_root=runtime.artifacts_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
    )


def _orchestrate_stage(runtime: WorkflowRuntime) -> OrchestrateStage:
    return OrchestrateStage(
        store=runtime.store,
        provider=runtime.provider,
        workspace_root=runtime.workspace_root,
        artifacts_root=runtime.artifacts_root,
        sandbox_root=runtime.sandbox_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
        on_driver_handle=runtime.on_driver_handle,
        live_activity=runtime.live_activity,
    )


def _node_intake(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    del params
    runtime = _runtime(state)
    run_id = _run_id(state)
    workspace_mode = str(state.get("workspace_mode") or "brownfield")
    task_type = str(state.get("task_type") or "feature")
    raw_base_ref = state.get("base_ref")
    base_ref = str(raw_base_ref) if isinstance(raw_base_ref, str) else None
    scope_paths = [str(item) for item in (state.get("scope_paths") or [])]
    scope_payload: dict[str, Any] = {
        "workspace_id": state.get("workspace_id"),
        "workspace_mode": workspace_mode,
        "task_type": task_type,
        "base_ref": base_ref,
        "scope_paths": scope_paths,
    }
    runtime.store.append_event(
        run_id=run_id,
        stage="graph",
        event_type="graph.scope_bound",
        actor="intake",
        payload=scope_payload,
    )
    result = triage_input(
        state.get("raw_input", ""),
        provider=runtime.provider,
        store=runtime.store,
        run_id=run_id,
        workspace_mode=workspace_mode,
        task_type=task_type,
        base_ref=base_ref,
        scope_paths=scope_paths,
    )
    updates: dict[str, Any] = {"triage": result.model_dump(mode="json")}

    if result.maturity == InputMaturity.DESIGN_SPEC_READY and result.extracted_design is not None:
        design = result.extracted_design.model_copy(update={"status": SpecStatus.AWAITING_HUMAN})
        runtime.store.save_design(run_id, design, actor="intake")
        updates["design"] = design.model_dump(mode="json")
        updates["route"] = "design_ready"
        return updates

    if result.maturity == InputMaturity.GOAL_SPEC_READY and result.extracted_goal is not None:
        spec = result.extracted_goal.model_copy(update={"status": SpecStatus.AWAITING_HUMAN})
        runtime.store.save_spec(run_id, spec, actor="intake")
        updates["spec"] = spec.model_dump(mode="json")
        updates["route"] = "blocked" if spec.unresolved_blockers() else "goal_ready"
        return updates

    updates["route"] = "raw"
    return updates


def _node_align(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    stage = _align_stage(runtime)
    raw_rev_seq = state.get("revision_event_seq")
    expected_rev_seq = (
        raw_rev_seq
        if isinstance(raw_rev_seq, int) and not isinstance(raw_rev_seq, bool)
        else None
    )
    deliberate = bool(params.get("deliberation", False))
    spec = stage.propose_spec(
        run_id=run_id,
        raw_goal=str(state.get("raw_input", "")),
        constraints=list(state.get("constraints") or []),
        enable_critique=bool(params.get("critique", False)) or deliberate,
        deliberate=deliberate,
        max_steps=runtime.max_steps,
        strict_canonical=bool(params.get("strict_canonical", True)),
        workspace_mode=state.get("workspace_mode"),
        task_type=state.get("task_type"),
        base_ref=state.get("base_ref"),
        scope_paths=list(state.get("scope_paths") or []),
        expected_revision_event_seq=expected_rev_seq,
    )
    if bool(params.get("auto_approve", False)) and not spec.unresolved_blockers():
        spec = stage.confirm_spec(run_id=run_id, approver=runtime.approver)
    return {
        "spec": spec.model_dump(mode="json"),
        "route": "blocked" if spec.unresolved_blockers() else "ready",
    }


def _node_critique(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    deliberate = bool(params.get("deliberation", False))
    if not (runtime.enable_critique or bool(params.get("enabled", False)) or deliberate):
        return {"route": "ready"}
    spec = _align_stage(runtime).critique_spec(run_id=run_id, aggregate=deliberate)
    return {
        "spec": spec.model_dump(mode="json"),
        "route": "blocked" if spec.unresolved_blockers() else "ready",
    }


def _node_design_deliberate(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    del params
    runtime = _runtime(state)
    run_id = _run_id(state)
    delib = _deliberation_stage(runtime)
    snap = runtime.store.get_run(run_id)
    spec: GoalSpec | None = snap["spec"]
    existing = delib.load_state(run_id)
    if existing is not None and spec is not None and existing.spec_hash == spec.content_hash:
        return {"deliberation": existing.model_dump(mode="json"), "route": "ready"}
    try:
        delib_state = delib.run_deliberation(run_id=run_id, max_steps=runtime.max_steps)
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean graph pause
        raise GraphPaused(
            "deliberate_design",
            str(exc),
            {"route": "blocked", "pause_kind": "blocked"},
        ) from exc
    return {"deliberation": delib_state.model_dump(mode="json"), "route": "ready"}


def _node_direction_gate(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    pause_node = str(params.get("_node_name") or "gate_direction")
    auto = _gate_auto(runtime) or not bool(params.get("enabled", True))
    delib = _deliberation_stage(runtime)
    delib_state = delib.load_state(run_id)
    spec: GoalSpec | None = runtime.store.get_run(run_id).get("spec")
    if delib_state is None or spec is None or delib_state.spec_hash != spec.content_hash:
        raise GraphPaused(
            pause_node,
            "Stage 2 deliberation has not produced route options for the current GoalSpec",
            {"route": "awaiting", "pause_kind": "direction"},
        )
    decision = delib_state.decision
    if decision is not None and decision.spec_hash == delib_state.spec_hash:
        chosen = next(
            (opt for opt in delib_state.options if opt.option_id == decision.selected_option_id),
            None,
        )
        blocking = pending_blocking_challenge_ids(delib_state.review.challenges)
        if chosen is not None and not chosen.invalidated and not blocking:
            return {
                "direction_decision": decision.model_dump(mode="json"),
                "route": "selected",
            }
    policy = runtime.gate_policy or params.get("_stage_policy")
    gate_decision = "await_human"
    if not auto and policy is not None:
        gate_decision = policy("direction", delib_state.review, runtime, run_id)
    if (auto or gate_decision == "auto_approve") and not pending_blocking_challenge_ids(
        delib_state.review.challenges
    ):
        first_valid = next((opt for opt in delib_state.options if not opt.invalidated), None)
        if first_valid is not None:
            try:
                auto_decision = delib.select_direction(
                    run_id,
                    selected_option_id=first_valid.option_id,
                    actor=runtime.approver,
                )
                return {
                    "direction_decision": auto_decision.model_dump(mode="json"),
                    "route": "selected",
                }
            except DirectionBlockedError:
                pass
    raise GraphPaused(
        pause_node,
        "Stage 2 direction selection is awaiting human input",
        {"route": "awaiting", "pause_kind": "direction"},
    )


def _node_design(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    del params
    runtime = _runtime(state)
    run_id = _run_id(state)
    delib_state = _deliberation_stage(runtime).load_state(run_id)
    decision = delib_state.decision if delib_state is not None else None
    selected_opt = (
        next((o for o in delib_state.options if o.option_id == decision.selected_option_id), None)
        if delib_state is not None and decision is not None
        else None
    )
    rejected = (
        [o for o in delib_state.options if o.option_id != decision.selected_option_id]
        if delib_state is not None and decision is not None
        else ()
    )
    try:
        design = _design_stage(runtime).propose_design(
            run_id,
            auto_approve=False,
            approver=runtime.approver,
            max_steps=runtime.max_steps,
            decision=decision,
            selected_option=selected_opt,
            rejected_options=rejected,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean graph pause
        raise GraphPaused(
            "design_spec",
            str(exc),
            {"route": "blocked", "pause_kind": "blocked"},
        ) from exc
    return {"design": design.model_dump(mode="json"), "route": "ready"}


def _node_validate_design(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    del params
    runtime = _runtime(state)
    run_id = _run_id(state)
    snap = runtime.store.get_run(run_id)
    design: DesignSpec | None = snap["design"]
    spec: GoalSpec | None = snap["spec"]
    if design is None:
        raise GraphPaused(
            "validate_design",
            "Run has no DesignSpec to validate",
            {"route": "blocked", "pause_kind": "blocked"},
        )
    violations = validate_design_spec(design, spec)
    if violations:
        raise GraphPaused(
            "validate_design",
            "; ".join(violations),
            {"route": "blocked", "pause_kind": "blocked"},
        )
    return {"route": "ok"}


def _node_pm_decompose(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    use_design = bool(params.get("use_design", True))
    auto_approve = bool(params.get("auto_approve", runtime.auto_approve))
    stage = _orchestrate_stage(runtime)
    try:
        plan = stage.propose_plan(
            run_id=run_id,
            auto_approve=auto_approve,
            approver=runtime.approver,
            max_steps=runtime.max_steps,
            topology=runtime.topology,
            use_design=use_design,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean graph pause
        raise GraphPaused(
            "pm_decompose",
            str(exc),
            {"route": "blocked", "pause_kind": "blocked"},
        ) from exc
    return {"plan": plan.model_dump(mode="json"), "route": "ready"}


def _strict_scope_enabled(state: Mapping[str, Any], params: Mapping[str, Any]) -> bool:
    if _strict_scope_locked(state):
        return True
    return bool(params.get("strict_scope", True))


def _strict_scope_locked(state: Mapping[str, Any]) -> bool:
    return state.get("scope_enforcement") == "strict" and bool(
        [str(item).strip() for item in (state.get("scope_paths") or []) if str(item).strip()]
    )


def _authorized_strict_scope(state: Mapping[str, Any]) -> list[str]:
    if state.get("scope_enforcement") != "strict":
        return []
    return [str(item).strip() for item in (state.get("scope_paths") or []) if str(item).strip()]


def _normalize_rel_scope(raw: str) -> str:
    clean = raw.replace("\\", "/").strip()
    while clean.startswith("./"):
        clean = clean[2:]
    return clean.rstrip("/")


def scope_entry_within_bounds(candidate: str, allowed_scope: Sequence[str]) -> bool:
    clean_cand = _normalize_rel_scope(candidate)
    if not clean_cand:
        return False
    cand_parts = PurePosixPath(clean_cand).parts
    if ".." in cand_parts:
        return False
    for raw_allowed in allowed_scope:
        clean_allowed = _normalize_rel_scope(str(raw_allowed))
        if not clean_allowed:
            continue
        if clean_cand == clean_allowed:
            return True
        if clean_allowed.endswith("/**"):
            prefix = clean_allowed[:-3].rstrip("/")
            if not prefix or clean_cand == prefix or clean_cand.startswith(f"{prefix}/"):
                return True
        if clean_allowed.endswith("/*"):
            prefix = clean_allowed[:-2].rstrip("/")
            if not prefix or clean_cand.startswith(f"{prefix}/"):
                return True
        if clean_cand.startswith(f"{clean_allowed}/"):
            return True
    return False


_scope_entry_within_bounds = scope_entry_within_bounds


def _enforce_strict_write_scope(
    node_name: str,
    label: str,
    write_scope: Sequence[str] | None,
    state: Mapping[str, Any],
) -> None:
    allowed_scope = _authorized_strict_scope(state)
    if not allowed_scope or not write_scope:
        return
    escaped = [
        str(entry)
        for entry in write_scope
        if str(entry).strip() and not scope_entry_within_bounds(str(entry), allowed_scope)
    ]
    if escaped:
        raise GraphPaused(
            node_name,
            f"{label} write_scope {escaped} escapes strict authorized scope_paths {allowed_scope}",
            {"route": "blocked", "pause_kind": "blocked"},
        )


def _strict_state_for_execution(state: dict[str, Any]) -> dict[str, Any]:
    allowed_scope = _authorized_strict_scope(state)
    if not allowed_scope:
        return state
    cloned = dict(state)
    brief = cloned.get("evidence_brief")
    if isinstance(brief, Mapping) and isinstance(brief.get("candidate_files"), list):
        filtered_candidates = [
            str(item)
            for item in brief["candidate_files"]
            if scope_entry_within_bounds(str(item), allowed_scope)
        ]
        cloned["evidence_brief"] = {**dict(brief), "candidate_files": filtered_candidates}
    return cloned


def _node_validate_plan(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    topology = state.get("topology") or params.get("topology") or runtime.topology
    snap = runtime.store.get_run(run_id)
    plan = snap["plan"]
    if plan is None:
        raise GraphPaused(
            "validate_plan",
            "Run has no TaskPlan to validate",
            {"route": "blocked", "pause_kind": "blocked"},
        )
    violations = validate_plan(
        plan,
        snap["spec"],
        design=snap["design"],
        workspace_root=runtime.workspace_root,
        topology=topology,
    )
    allowed_scope = _authorized_strict_scope(state)
    if allowed_scope:
        for task in plan.tasks:
            for entry in task.write_scope:
                if not scope_entry_within_bounds(entry, allowed_scope):
                    violations.append(
                        f"Task '{task.task_id}' write_scope '{entry}' escapes strict "
                        f"authorized scope_paths {allowed_scope}"
                    )
    if violations:
        raise GraphPaused(
            "validate_plan",
            "; ".join(violations),
            {"route": "blocked", "pause_kind": "blocked"},
        )
    return {"route": "ok"}


def _gate_auto(runtime: WorkflowRuntime) -> bool:
    return runtime.auto_approve


def _auto_approve_gate(
    runtime: WorkflowRuntime,
    gate: str,
    run_id: str,
    artifact: Any,
    *,
    expected_revision: int,
) -> None:
    control = RunControl(runtime.store)
    if gate == "spec":
        blockers = artifact.unresolved_blockers()
        control.confirm_spec(
            run_id=run_id,
            approver=runtime.approver,
            accept_risk=bool(blockers),
            reason="workflow auto-approve" if blockers else "",
            expected_revision=expected_revision,
        )
    elif gate == "design":
        control.approve_design(
            run_id=run_id,
            approver=runtime.approver,
            reason="workflow auto-approve",
            expected_revision=expected_revision,
        )
    else:
        control.approve_plan(
            run_id=run_id,
            approver=runtime.approver,
            reason="workflow auto-approve",
            expected_revision=expected_revision,
        )


def _node_human_gate(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    gate = str(params.get("gate", "spec"))
    auto = _gate_auto(runtime) or not bool(params.get("enabled", True))
    snap = runtime.store.get_run(run_id)

    gate_spec = GATE_SPECS.get(gate)
    if gate_spec is None:
        pause_node = str(params.get("_node_name") or f"gate_{gate}")
        raise GraphPaused(pause_node, f"Unknown human gate '{gate}'")

    pause_node = str(params.get("_node_name") or gate_spec["node"])
    artifact = snap[gate_spec["snapshot_key"]]
    if artifact is None:
        raise GraphPaused(pause_node, f"Run has no {gate_spec['label']} to approve")

    approved = is_artifact_approved(runtime.store, run_id, gate, snap)
    policy = runtime.gate_policy or params.get("_stage_policy")
    if not approved and not auto and policy is not None:
        decision = policy(gate, artifact, runtime, run_id)
        if decision == "block":
            raise GraphPaused(
                pause_node,
                f"{gate_spec['label']} failed deterministic validation",
                {"route": "blocked", "pause_kind": "blocked"},
            )
        if decision != "auto_approve":
            kind = "clarify" if gate == "spec" and _has_blockers(artifact) else "approval"
            raise GraphPaused(
                pause_node,
                f"{gate_spec['label']} is awaiting human approval",
                {"route": "awaiting", "pause_kind": kind},
            )
        auto = True
    if not approved and auto:
        _auto_approve_gate(
            runtime, gate, run_id, artifact, expected_revision=int(snap["state_revision"])
        )
        approved = True
    if not approved:
        target_id = getattr(artifact, gate_spec["id_attr"])
        raise GraphPaused(
            pause_node,
            f"{gate_spec['label']} {target_id} is awaiting human approval",
            {"route": "awaiting"},
        )
    return {"route": "approved"}


def _has_blockers(artifact: Any) -> bool:
    resolver = getattr(artifact, "unresolved_blockers", None)
    return bool(resolver()) if callable(resolver) else False


def _has_open_concerns(artifact: Any) -> bool:
    if bool(getattr(artifact, "has_open_items", False)):
        return True
    if isinstance(artifact, GoalSpec) and (
        any(not a.answer for a in artifact.open_ambiguities)
        or any(
            n.severity == CritiqueSeverity.WARNING and not n.resolved
            for n in artifact.minority_notes
        )
    ):
        return True
    ch = getattr(artifact, "challenges", None)
    return isinstance(ch, list) and any(
        isinstance(c, ChallengeItem) and c.disposition is None and not c.resolved for c in ch
    )


def _gate_violations(
    gate: str, artifact: Any, runtime: WorkflowRuntime | None, run_id: str
) -> list[str]:
    if gate == "spec" and isinstance(artifact, GoalSpec):
        strict_ears = artifact.deliverable_kind is not None or bool(artifact.observable_surfaces)
        clean = artifact.model_copy(update={"open_ambiguities": [], "minority_notes": []})
        return validate_goal_spec(clean, strict_ears=strict_ears)
    if gate == "design" and isinstance(artifact, DesignSpec):
        spec = runtime.store.get_run(run_id).get("spec") if runtime is not None else None
        return validate_design_spec(artifact, spec, strict_v2=True)
    if gate == "plan" and runtime is not None:
        snap = runtime.store.get_run(run_id)
        return validate_plan(
            artifact,
            snap.get("spec"),
            design=snap.get("design"),
            workspace_root=runtime.workspace_root,
            topology=runtime.topology,
        )
    return []


def _decide_stage_gate(
    mode: str, gate: str, artifact: Any, runtime: WorkflowRuntime | None, run_id: str
) -> str:
    ch = getattr(artifact, "challenges", None)
    has_dissent = bool(getattr(artifact, "unresolved_blocking_ids", None)) or (
        isinstance(ch, list)
        and all(isinstance(c, ChallengeItem) for c in ch)
        and bool(pending_blocking_challenge_ids(ch) or unresolved_fact_challenge_ids(ch))
    )
    if (
        _gate_violations(gate, artifact, runtime, run_id)
        or _has_blockers(artifact)
        or has_dissent
        or mode == "require_human"
        or (mode == "auto_if_clean" and _has_open_concerns(artifact))
    ):
        return "await_human"
    return "auto_approve"


def _node_execute(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    del params
    runtime = _runtime(state)
    run_id = _run_id(state)
    snap = _orchestrate_stage(runtime).run_execution(
        run_id=run_id,
        apply_to_workspace=runtime.apply_to_workspace,
        worker_max_steps=runtime.worker_max_steps,
        strict_scope=True if _strict_scope_locked(state) else None,
    )
    plan = snap["plan"]
    return {
        "execution": {
            "status": snap["status"].value,
            "tasks": [
                {"task_id": t.task_id, "status": t.status.value}
                for t in (plan.tasks if plan is not None else [])
            ],
        },
        "route": "done",
    }


def _craft_stage(runtime: WorkflowRuntime) -> CraftStage:
    return CraftStage(
        store=runtime.store,
        workspace_root=runtime.workspace_root,
        provider=runtime.provider,
        artifacts_root=runtime.artifacts_root,
        sandbox_root=runtime.sandbox_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
        on_driver_handle=runtime.on_driver_handle,
    )


def _craft_step_budget(
    params: Mapping[str, Any],
    runtime: WorkflowRuntime,
    default_cap: int,
    *,
    use_worker_steps: bool = False,
) -> int:
    """Resolve a craft node's step budget without altering builtin workflow YAML hashes."""
    if params.get("max_steps") is not None:
        return int(params["max_steps"])
    if use_worker_steps:
        if runtime.worker_max_steps is not None:
            return min(int(runtime.worker_max_steps), default_cap)
        return default_cap if runtime.max_steps == 16 else runtime.max_steps
    return min(runtime.max_steps, default_cap)


def _optional_craft_step_budget(
    params: Mapping[str, Any],
    runtime: WorkflowRuntime,
    default_cap: int,
    *,
    use_worker_steps: bool = False,
) -> int | None:
    """Resolve an optional step budget; explicit ``max_steps: null`` or ``<= 0`` is uncapped."""
    if "max_steps" in params:
        raw = params["max_steps"]
        if raw is None:
            return None
        parsed = int(raw)
        return None if parsed <= 0 else parsed
    return _craft_step_budget(params, runtime, default_cap, use_worker_steps=use_worker_steps)


def _node_explore_reproduce(
    state: dict[str, Any], params: Mapping[str, Any]
) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    raw_base_ref = state.get("base_ref")
    base_ref = (
        raw_base_ref.strip() if isinstance(raw_base_ref, str) and raw_base_ref.strip() else None
    )
    try:
        return _craft_stage(runtime).explore_reproduce(
            run_id=run_id,
            raw_input=str(state.get("raw_input", "")),
            constraints=list(state.get("constraints", [])),
            scope_paths=list(state.get("scope_paths", [])),
            base_ref=base_ref,
            node_name=str(params.get("_node_name") or "explore"),
            role=str(params.get("_node_role") or "explorer"),
            skill_refs=tuple(params.get("_node_skill_refs") or ()),
            require_repro=bool(params.get("require_repro", False)),
            read_only_report=bool(params.get("read_only_report", False)),
            max_steps=_craft_step_budget(params, runtime, 8),
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused


def _extract_sketch_scope(container: Mapping[str, Any]) -> list[str] | None:
    for key in ("architect_sketch", "sketch"):
        raw = container.get(key)
        if isinstance(raw, Mapping) and isinstance(raw.get("write_scope"), list):
            return [str(item) for item in raw["write_scope"]]
    return None


def _extract_changed_paths(container: Mapping[str, Any]) -> list[str] | None:
    for key in ("craft_changed_paths", "changed_paths"):
        raw = container.get(key)
        if isinstance(raw, list):
            return [str(item) for item in raw]
    build_res = container.get("build_result")
    if isinstance(build_res, Mapping) and isinstance(build_res.get("changed_paths"), list):
        return [str(item) for item in build_res["changed_paths"]]
    return None


def _node_architect_sketch(
    state: dict[str, Any], params: Mapping[str, Any]
) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    node_name = str(params.get("_node_name") or "architect")
    try:
        result = _craft_stage(runtime).architect_sketch(
            run_id=run_id,
            raw_input=str(state.get("raw_input", "")),
            state=_strict_state_for_execution(state),
            constraints=list(state.get("constraints", [])),
            scope_paths=list(state.get("scope_paths", [])),
            node_name=node_name,
            role=str(params.get("_node_role") or "architect"),
            skill_refs=tuple(params.get("_node_skill_refs") or ()),
            max_steps=_craft_step_budget(params, runtime, 6),
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused
    sketch_scope = _extract_sketch_scope(result)
    if sketch_scope is not None:
        _enforce_strict_write_scope(node_name, "ArchitectSketch", sketch_scope, state)
    return result


def _node_build_direct(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    node_name = str(params.get("_node_name") or "build")
    skip_diff_gate = bool(params.get("skip_diff_gate", False))
    direct_mode_raw = str(params.get("direct_mode") or "bugfix").strip()
    direct_mode: Literal["bugfix", "general"] = (
        "general" if direct_mode_raw == "general" else "bugfix"
    )
    iso_raw = str(params.get("isolation_profile") or "hermetic").strip()
    isolation_profile: Literal["hermetic", "native"] = (
        "native" if iso_raw == "native" else "hermetic"
    )
    ws_iso_raw = str(
        state.get("workspace_isolation") or params.get("workspace_isolation") or "worktree"
    ).strip()
    workspace_isolation: Literal["worktree", "shared"] = (
        "shared" if ws_iso_raw == "shared" else "worktree"
    )
    enable_driver_session = bool(params.get("enable_driver_session", False))
    existing_scope = _extract_sketch_scope(state)
    if existing_scope is not None and not skip_diff_gate:
        _enforce_strict_write_scope(node_name, "ArchitectSketch", existing_scope, state)
    try:
        result = _craft_stage(runtime).build_direct(
            run_id=run_id,
            raw_input=str(state.get("raw_input", "")),
            state=_strict_state_for_execution(state),
            node_name=node_name,
            role=str(params.get("_node_role") or "builder"),
            skill_refs=tuple(params.get("_node_skill_refs") or ()),
            strict_scope=False if skip_diff_gate else _strict_scope_enabled(state, params),
            failing_test_first=bool(params.get("failing_test_first", False)),
            require_sketch=bool(params.get("require_sketch", True)),
            max_diff_gate_retries=int(params.get("max_diff_gate_retries", 2)),
            max_steps=_optional_craft_step_budget(params, runtime, 24, use_worker_steps=True),
            direct_mode=direct_mode,
            isolation_profile=isolation_profile,
            workspace_isolation=workspace_isolation,
            skip_diff_gate=skip_diff_gate,
            enable_driver_session=enable_driver_session,
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused
    if not skip_diff_gate:
        returned_scope = _extract_sketch_scope(result)
        if returned_scope is not None:
            _enforce_strict_write_scope(node_name, "ArchitectSketch", returned_scope, state)
        changed_paths = _extract_changed_paths(result)
        if changed_paths is not None:
            _enforce_strict_write_scope(node_name, "BuildResult", changed_paths, state)
    return result


def _node_hygiene_pass(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    node_name = str(params.get("_node_name") or "hygiene")
    existing_scope = _extract_sketch_scope(state)
    if existing_scope is not None:
        _enforce_strict_write_scope(node_name, "ArchitectSketch", existing_scope, state)
    try:
        result = _craft_stage(runtime).hygiene_pass(
            run_id=run_id,
            state=_strict_state_for_execution(state),
            node_name=node_name,
            role=str(params.get("_node_role") or "hygiene"),
            skill_refs=tuple(params.get("_node_skill_refs") or ()),
            strict_scope=_strict_scope_enabled(state, params),
            max_steps=_craft_step_budget(params, runtime, 4),
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused
    changed_paths = _extract_changed_paths(result)
    if changed_paths is not None:
        _enforce_strict_write_scope(node_name, "HygieneResult", changed_paths, state)
    return result


def _node_interrogate_review(
    state: dict[str, Any], params: Mapping[str, Any]
) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    visit_cap = int(params.get("_node_loop_visit_cap") or params.get("_node_max_visits") or 3)
    requested_cycles = int(params.get("max_cycles") or visit_cap)
    max_cycles = max(1, min(requested_cycles, visit_cap))
    try:
        return _craft_stage(runtime).interrogate_review(
            run_id=run_id,
            raw_input=str(state.get("raw_input", "")),
            state=state,
            node_name=str(params.get("_node_name") or "interrogate"),
            role=str(params.get("_node_role") or "interrogator"),
            skill_refs=tuple(params.get("_node_skill_refs") or ()),
            enable_thermo=bool(params.get("enable_thermo", False)),
            max_cycles=max_cycles,
            max_steps=_craft_step_budget(params, runtime, 6),
            skip_if_empty_diff=bool(params.get("skip_if_empty_diff", False)),
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused


def _hillclimb_stage(runtime: WorkflowRuntime) -> HillclimbStage:
    return HillclimbStage(
        store=runtime.store,
        workspace_root=runtime.workspace_root,
        provider=runtime.provider,
        artifacts_root=runtime.artifacts_root,
        sandbox_root=runtime.sandbox_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
        on_driver_handle=runtime.on_driver_handle,
    )


def _is_hillclimb_run(runtime: WorkflowRuntime, run_id: str, state: Mapping[str, Any]) -> bool:
    """Identify hillclimb runs even on direct resume at ``verify_surface`` with fresh state."""
    if "architect_sketch" in state:
        return False
    if "hillclimb_report" in state or "hillclimb_config" in state:
        return True
    if (runtime.artifacts_root / run_id / "hillclimb" / "state.json").is_file():
        return True
    for event in runtime.store.list_events(run_id):
        if event.event_type in {
            "hillclimb.baseline_recorded",
            "hillclimb.iteration_recorded",
            "hillclimb.completed",
        }:
            return True
    try:
        snap = runtime.store.get_run(run_id)
    except Exception:  # noqa: BLE001
        return False
    return snap.get("workflow_name") == "pstack_hillclimb"


def _node_hillclimb_loop(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    node_name = str(params.get("_node_name") or "hillclimb")
    raw_cfg = params.get("hillclimb_config")
    if not isinstance(raw_cfg, Mapping):
        extra_cfg = runtime.extra.get("hillclimb_config")
        raw_cfg = extra_cfg if isinstance(extra_cfg, Mapping) else None
    explicit_cfg: Mapping[str, Any] | None = raw_cfg if isinstance(raw_cfg, Mapping) else None
    effective_hc = explicit_cfg or (
        state.get("hillclimb_config")
        if isinstance(state.get("hillclimb_config"), Mapping)
        else None
    )
    if isinstance(effective_hc, Mapping) and isinstance(effective_hc.get("write_scope"), list):
        _enforce_strict_write_scope(
            node_name, "HillclimbConfig", effective_hc["write_scope"], state
        )
    try:
        return _hillclimb_stage(runtime).hillclimb_loop(
            run_id=run_id,
            raw_input=str(state.get("raw_input", "")),
            state=state,
            config=explicit_cfg,
            node_name=node_name,
            role=str(params.get("_node_role") or "builder"),
            skill_refs=tuple(params.get("_node_skill_refs") or ("pstack/hillclimb",)),
            max_steps=_optional_craft_step_budget(
                params,
                runtime,
                runtime.worker_max_steps or runtime.max_steps,
                use_worker_steps=True,
            ),
            metric_timeout_s=int(params.get("metric_timeout_s", 60)),
            apply_to_workspace=bool(params.get("apply_to_workspace", False)),
        )
    except HillclimbPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused


def _node_verify_surface(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    raw_commands = params.get("commands")
    commands = list(raw_commands) if isinstance(raw_commands, list) else None
    if _is_hillclimb_run(runtime, run_id, state):
        try:
            return _hillclimb_stage(runtime).verify_surface(
                run_id=run_id,
                state=state,
                node_name=str(params.get("_node_name") or "verify_surface"),
                role=str(params.get("_node_role") or "verifier"),
                commands=commands,
                apply_to_workspace=runtime.apply_to_workspace,
                timeout_s=int(params.get("timeout_s", 120)),
            )
        except HillclimbPause as paused:
            raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused
    try:
        return _craft_stage(runtime).verify_surface(
            run_id=run_id,
            state=state,
            node_name=str(params.get("_node_name") or "verify_surface"),
            role=str(params.get("_node_role") or "verifier"),
            commands=commands,
            apply_to_workspace=runtime.apply_to_workspace,
            require_commands=bool(params.get("require_commands", True)),
            timeout_s=int(params.get("timeout_s", 120)),
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused


def _arena_stage(runtime: WorkflowRuntime) -> ArenaStage:
    return ArenaStage(
        store=runtime.store,
        workspace_root=runtime.workspace_root,
        provider=runtime.provider,
        artifacts_root=runtime.artifacts_root,
        sandbox_root=runtime.sandbox_root,
        execution_drivers=runtime.execution_drivers,
        driver_registry=runtime.driver_registry,
        model_provider=runtime.model_provider,
        on_driver_handle=runtime.on_driver_handle,
    )


def _node_arena_race(state: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _runtime(state)
    run_id = _run_id(state)
    node_name = str(params.get("_node_name") or "arena_race")
    existing_rubric = state.get("arena_rubric")
    if isinstance(existing_rubric, Mapping) and isinstance(
        existing_rubric.get("write_scope"), list
    ):
        _enforce_strict_write_scope(
            node_name, "ArenaRubric", existing_rubric["write_scope"], state
        )
    raw_roles = params.get("candidate_roles")
    candidate_roles = (
        [str(item) for item in raw_roles if str(item).strip()]
        if isinstance(raw_roles, list)
        else None
    )
    raw_base_ref = params.get("base_ref")
    base_ref = str(raw_base_ref) if isinstance(raw_base_ref, str) else None
    try:
        result = _arena_stage(runtime).arena_race(
            run_id=run_id,
            raw_input=str(state.get("raw_input", "")),
            state=_strict_state_for_execution(state),
            constraints=list(state.get("constraints", [])),
            scope_paths=list(state.get("scope_paths", [])),
            node_name=node_name,
            skill_refs=tuple(params.get("_node_skill_refs") or ()),
            num_candidates=int(params.get("num_candidates", 2)),
            candidate_roles=candidate_roles,
            base_ref=base_ref,
            strict_scope=_strict_scope_enabled(state, params),
            max_steps=int(
                params.get("max_steps") or runtime.worker_max_steps or runtime.max_steps
            ),
            verify_timeout_s=int(params.get("verify_timeout_s", 120)),
            max_graft_items=int(params.get("max_graft_items", 2)),
        )
    except CraftPause as paused:
        raise GraphPaused(paused.node_name, paused.reason, paused.state_updates) from paused
    returned_rubric = result.get("arena_rubric")
    if isinstance(returned_rubric, Mapping) and isinstance(
        returned_rubric.get("write_scope"), list
    ):
        _enforce_strict_write_scope(
            node_name, "ArenaRubric", returned_rubric["write_scope"], state
        )
    return result


_HANDLERS: dict[str, Callable[[dict[str, Any], Mapping[str, Any]], dict[str, Any]]] = {
    "intake_triage": _node_intake,
    "align_goal": _node_align,
    "critic_parallel": _node_critique,
    "design_deliberate": _node_design_deliberate,
    "direction_gate": _node_direction_gate,
    "design_spec": _node_design,
    "validate_design": _node_validate_design,
    "pm_decompose": _node_pm_decompose,
    "validate_plan": _node_validate_plan,
    "execute_task_dag": _node_execute,
    "human_gate": _node_human_gate,
    "explore_reproduce": _node_explore_reproduce,
    "architect_sketch": _node_architect_sketch,
    "build_direct": _node_build_direct,
    "hygiene_pass": _node_hygiene_pass,
    "interrogate_review": _node_interrogate_review,
    "verify_surface": _node_verify_surface,
    "arena_race": _node_arena_race,
    "hillclimb_loop": _node_hillclimb_loop,
}


def _bind(
    handler: Callable[[dict[str, Any], Mapping[str, Any]], dict[str, Any]],
    params: Mapping[str, Any],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _call(state: dict[str, Any]) -> dict[str, Any]:
        return handler(state, params)

    return _call


def _bind_router(definition: WorkflowRouterDef) -> Callable[[Mapping[str, Any]], str]:
    rules = dict(definition.rules)
    default = definition.default
    key = definition.key

    def _route(state: Mapping[str, Any]) -> str:
        raw = state.get(key)
        route_key = str(raw) if raw is not None else default
        return rules.get(route_key, default)

    return _route


def build_graph(definition: WorkflowDefinition, *, runtime: WorkflowRuntime | None = None) -> Graph:
    """Bind one declarative definition into an executable wave graph."""
    del runtime  # runtime travels inside state['_runtime']
    graph = Graph(name=definition.name)
    gate_flags = dict(definition.gates)
    for node_def in definition.nodes:
        handler = _HANDLERS.get(node_def.type)
        if handler is None:
            raise ValueError(
                f"Unknown node type '{node_def.type}' in workflow '{definition.name}'. "
                f"Known types: {', '.join(_NODE_TYPES)}"
            )
        params: dict[str, Any] = dict(node_def.params)
        if node_def.type in ("human_gate", "direction_gate"):
            default_gate = "direction" if node_def.type == "direction_gate" else "spec"
            gate_name = str(params.get("gate", default_gate))
            params.setdefault("enabled", gate_flags.get(f"approve_{gate_name}", True))
            params.setdefault("_node_name", node_def.name)
            if definition.gate_policy is not None:
                params.setdefault("_stage_policy", definition.gate_policy)
        elif node_def.type in (
            "explore_reproduce",
            "architect_sketch",
            "build_direct",
            "hygiene_pass",
            "interrogate_review",
            "verify_surface",
            "arena_race",
            "hillclimb_loop",
        ):
            params.setdefault("_node_name", node_def.name)
            if node_def.role is not None:
                params.setdefault("_node_role", node_def.role)
            if node_def.skill_refs:
                params.setdefault("_node_skill_refs", tuple(node_def.skill_refs))
            params.setdefault("_node_max_visits", node_def.max_visits)
            if node_def.type == "interrogate_review":
                loop_caps = [node_def.max_visits]
                for router in definition.routers:
                    if router.at != node_def.name:
                        continue
                    findings_target = router.rules.get("findings")
                    if findings_target:
                        target_def = definition.node(findings_target)
                        if target_def is not None:
                            loop_caps.append(target_def.max_visits)
                params.setdefault("_node_loop_visit_cap", min(loop_caps))
        graph.add_node(
            Node(
                name=node_def.name,
                fn=_bind(handler, params),
                kind=node_def.type,
                max_visits=node_def.max_visits,
                on_error=node_def.on_error,
                god=node_def.god,
                phase=node_def.phase,
                role=node_def.role,
                skill_refs=tuple(node_def.skill_refs),
            )
        )
    for edge in definition.edges:
        graph.add_edge(edge.source, edge.target)
    for router in definition.routers:
        graph.add_router(
            router.at,
            _bind_router(router),
            targets=[*router.rules.values(), router.default],
        )
    return graph


def _resolve_path(name_or_path: str | Path) -> Path:
    candidate = Path(name_or_path)
    if isinstance(name_or_path, Path) or candidate.suffix in (".yaml", ".yml"):
        if not candidate.is_file():
            raise FileNotFoundError(f"Workflow file not found: {candidate}")
        return candidate
    builtin = WORKFLOW_DIR / f"{name_or_path}.yaml"
    if builtin.is_file():
        return builtin
    raise FileNotFoundError(
        f"Unknown workflow '{name_or_path}'. Builtin workflows: "
        f"{', '.join(list_builtin_workflows())}"
    )


def load_workflow(name_or_path: str | Path) -> WorkflowDefinition:
    """Load and schema-validate a builtin name or a ``.yaml``/``.yml`` path."""
    path = _resolve_path(name_or_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Workflow file {path} must contain a YAML mapping")
    definition = WorkflowDefinition.model_validate(raw)
    unknown = sorted({n.type for n in definition.nodes} - set(_NODE_TYPES))
    if unknown:
        raise ValueError(
            f"Workflow '{definition.name}' declares unknown node types: {', '.join(unknown)}"
        )
    return definition


def list_builtin_workflows() -> list[str]:
    """Return the names of the YAML workflows shipped inside the package."""
    return sorted(p.stem for p in WORKFLOW_DIR.glob("*.yaml"))


def describe_workflow(definition: WorkflowDefinition) -> dict[str, Any]:
    """Human/API-facing summary combining metadata with the bound graph topology."""
    graph = build_graph(definition)
    return {
        "name": definition.name,
        "description": definition.description,
        "family": definition.family,
        "autonomy": definition.autonomy,
        "applicable_scenarios": list(definition.applicable_scenarios),
        "anti_patterns": list(definition.anti_patterns),
        "stop_after": definition.stop_after,
        "topology": definition.topology,
        "gates": dict(definition.gates),
        "graph": graph.describe(),
    }


def workflow_status_seed(definition: WorkflowDefinition) -> dict[str, str]:
    """Initial per-node status map for projections."""
    return {node.name: "pending" for node in definition.nodes}


__all__ = [
    "END",
    "GateMode",
    "StageGatePolicy",
    "WORKFLOW_DIR",
    "WorkflowDefinition",
    "WorkflowEdgeDef",
    "WorkflowNodeDef",
    "WorkflowRouterDef",
    "WorkflowRuntime",
    "build_graph",
    "describe_workflow",
    "list_builtin_workflows",
    "load_workflow",
    "workflow_status_seed",
    "RunStatus",
]
