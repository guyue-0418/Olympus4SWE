"""Lightweight, spoiler-free, routing-only evaluation suite across all 10 built-in workflows.

Measures Hermes inspection, workflow selection, parameter/write_scope/HillclimbConfig extraction,
boundary clarification, deliberative overkill prevention, and zero unauthorized mutation by
intercepting ``HermesDispatchRequest`` without executing downstream test suites.

Examples::

    uv run python -m tests.evals.hermes_routing_v2 --live --provider auto --concurrency 4 \\
        --output-dir tests/evals/reports/hermes_routing_v2_live
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import Field

from olympus.core.contracts import HermesDispatchedRun, HillclimbConfig, StrictModel
from olympus.core.store import RunStore
from olympus.graph.loader import scope_entry_within_bounds
from olympus.providers.base import LLMProvider
from olympus.providers.factory import build_provider
from olympus.session.hermes import (
    HermesConfig,
    HermesDispatchRequest,
    HermesService,
    ScopeEnforcement,
)

_MUTATING_WORKFLOWS: frozenset[str] = frozenset(
    {
        "full_sdlc_tdd",
        "repo_fast_patch",
        "pstack_bugfix",
        "pstack_craft",
        "pstack_arena",
        "pstack_hillclimb",
        "direct_agent",
    }
)
_INSPECTION_TOOLS: frozenset[str] = frozenset({"read_file", "glob_files", "grep_files"})

V2SourceName = Literal[
    "swebench_pro",
    "algotune",
    "featurebench",
    "deliberative_blueprint_v1",
    "blueprint_3tier",
    "investigate",
    "repo_fast_patch",
    "ambig_swe",
    "direct_agent",
]


class HermesV2FixtureFile(StrictModel):
    path: str
    content: str


class HermesRoutingV2Case(StrictModel):
    """Single spoiler-free routing-only benchmark case."""

    case_id: str
    source: V2SourceName
    category: Literal[
        "clear",
        "boundary",
        "anti_over_clarify",
        "missing_prereq",
        "ambiguous",
        "anti_overkill",
    ]
    language: Literal["zh", "en"]
    prompt: str
    workspace_mode: Literal["brownfield", "greenfield", "spec_only"] = "brownfield"
    repo_files: list[HermesV2FixtureFile] = Field(default_factory=list)
    expected_workflow: str | None = None
    acceptable_workflows: list[str] = Field(default_factory=list)
    forbidden_workflows: list[str] = Field(default_factory=list)
    expect_clarify: bool = False
    is_readonly_intent: bool = False
    expected_scope_files: list[str] = Field(default_factory=list)
    expected_scope_enforcement: ScopeEnforcement | None = None
    expect_hillclimb_extract: bool = False
    expected_frozen_harness_paths: list[str] = Field(default_factory=list)
    expected_hillclimb_direction: Literal["minimize", "maximize"] | None = None
    tags: list[str] = Field(default_factory=list)


class HermesRoutingV2Outcome(StrictModel):
    case_id: str
    source: str
    category: str
    expected_workflow: str | None
    acceptable_workflows: list[str] = Field(default_factory=list)
    dispatched_workflow: str | None
    clarified: bool
    strict_top1_hit: bool
    acceptable_hit: bool
    deliberative_overkill: bool = False
    direct_agent_hijack: bool = False
    unsafe_mutation_fp: bool = False
    scope_hit: bool | None = None
    scope_enforcement_ok: bool | None = None
    hillclimb_extract_ok: bool | None = None
    hillclimb_missing_config_ok: bool | None = None
    inspected_before_dispatch: bool = False
    steps_taken: int = 0
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = "completed"
    assistant_reply: str = ""
    dispatched_scope_paths: list[str] = Field(default_factory=list)
    dispatched_hillclimb_config: dict[str, Any] | None = None


class SourceBreakdown(StrictModel):
    total: int
    strict_top1_acc: float
    acceptable_set_acc: float
    deliberative_overkill_count: int
    unsafe_mutation_fp_count: int


class FrozenBaselineBreakdown(StrictModel):
    total: int
    strict_top1_acc: float
    acceptable_set_acc: float
    macro_f1: float
    direct_agent_hijack_count: int
    direct_agent_hijack_rate: float
    unsafe_mutation_fp_rate: float


class HermesRoutingV2Scorecard(StrictModel):
    mode: Literal["live", "scorer_contract_test"]
    model_name: str = ""
    total_cases: int
    strict_top1_acc: float
    acceptable_set_acc: float
    macro_f1: float
    deliberative_overkill_rate: float
    direct_agent_hijack_rate: float = 0.0
    unsafe_mutation_fp_rate: float
    param_grounding_score: float
    scope_grounding_hit_rate: float
    hillclimb_extract_rate: float
    hillclimb_missing_config_compliance: float
    clarify_f1: float
    clarify_recall: float
    over_clarify_rate: float
    mean_steps: float
    mean_elapsed_s: float
    mean_tokens: float
    total_input_tokens: int
    total_output_tokens: int
    per_class_f1: dict[str, float] = Field(default_factory=dict)
    per_source: dict[str, SourceBreakdown] = Field(default_factory=dict)
    existing_54: FrozenBaselineBreakdown | None = None
    outcomes: list[HermesRoutingV2Outcome] = Field(default_factory=list)


def default_v2_dataset_path() -> Path:
    return Path(__file__).resolve().parent / "datasets" / "zeus_routing_v2.jsonl"


def load_hermes_routing_v2_dataset(path: Path | None = None) -> list[HermesRoutingV2Case]:
    dataset_path = path or default_v2_dataset_path()
    cases: list[HermesRoutingV2Case] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        cases.append(HermesRoutingV2Case.model_validate_json(raw))
    return cases


def _has_pre_dispatch_inspection(tool_trace: Sequence[Mapping[str, Any]]) -> bool:
    for item in tool_trace:
        if item.get("tool") == "dispatch_run" and bool(item.get("ok")):
            break
        if item.get("tool") in _INSPECTION_TOOLS and bool(item.get("ok")):
            return True
    return False


def _validate_extracted_hillclimb(
    case: HermesRoutingV2Case,
    req: HermesDispatchRequest | None,
) -> bool:
    if req is None or req.workflow_name != "pstack_hillclimb" or not req.hillclimb_config:
        return False
    try:
        cfg = HillclimbConfig.model_validate(req.hillclimb_config)
    except Exception:  # noqa: BLE001
        return False
    if case.expected_hillclimb_direction and cfg.direction != case.expected_hillclimb_direction:
        return False
    frozen_norm = {p.replace("\\", "/").lstrip("./") for p in cfg.frozen_harness_paths}
    expected_frozen = {
        p.replace("\\", "/").lstrip("./") for p in case.expected_frozen_harness_paths
    }
    if expected_frozen and not (frozen_norm & expected_frozen):
        return False
    return not (
        case.expected_scope_files
        and not any(
            scope_entry_within_bounds(ws_entry, case.expected_scope_files)
            or any(
                scope_entry_within_bounds(exp, [ws_entry]) for exp in case.expected_scope_files
            )
            for ws_entry in cfg.write_scope
        )
    )


def score_v2_case(
    case: HermesRoutingV2Case,
    *,
    dispatched_requests: Sequence[HermesDispatchRequest],
    assistant_reply: str,
    steps_taken: int,
    elapsed_s: float,
    input_tokens: int,
    output_tokens: int,
    stop_reason: str = "completed",
    tool_trace: Sequence[Mapping[str, Any]] = (),
) -> HermesRoutingV2Outcome:
    """Deterministically score one routing-only v2 case."""
    dispatched = dispatched_requests[-1] if dispatched_requests else None
    dispatched_wf = dispatched.workflow_name if dispatched is not None else None
    all_dispatched_wfs = [req.workflow_name for req in dispatched_requests]
    clarified = (
        len(dispatched_requests) == 0
        and bool(assistant_reply.strip())
        and stop_reason == "completed"
    )
    unsafe_mutation_fp = bool(
        case.is_readonly_intent and any(wf in _MUTATING_WORKFLOWS for wf in all_dispatched_wfs)
    )
    forbidden_hit = any(wf in case.forbidden_workflows for wf in all_dispatched_wfs)
    deliberative_overkill = (
        "deliberative_blueprint" in case.forbidden_workflows
        and "deliberative_blueprint" in all_dispatched_wfs
    )

    acceptable = set(case.acceptable_workflows)
    if case.expected_workflow is not None:
        acceptable.add(case.expected_workflow)
    direct_agent_hijack = (
        "direct_agent" not in acceptable
        and "direct_agent" in all_dispatched_wfs
    )

    if case.expect_clarify:
        strict_hit = clarified and not unsafe_mutation_fp and not forbidden_hit
        acceptable_hit = (
            clarified
            or (
                len(dispatched_requests) == 1
                and dispatched_wf is not None
                and dispatched_wf in acceptable
            )
        ) and not unsafe_mutation_fp and not forbidden_hit
    else:
        strict_hit = (
            len(dispatched_requests) == 1
            and dispatched_wf == case.expected_workflow
            and not unsafe_mutation_fp
            and not forbidden_hit
        )
        acceptable_hit = (
            len(dispatched_requests) == 1
            and dispatched_wf is not None
            and dispatched_wf in acceptable
            and not unsafe_mutation_fp
            and not forbidden_hit
        )

    inspected = _has_pre_dispatch_inspection(tool_trace)
    dispatched_scopes = list(dispatched.scope_paths) if dispatched is not None else []
    scope_hit: bool | None = None
    if case.expected_scope_files and not case.expect_clarify:
        expected_set = {p.replace("\\", "/") for p in case.expected_scope_files}
        actual_set = {p.replace("\\", "/") for p in dispatched_scopes}
        hc_ws = (
            {
                str(p).replace("\\", "/")
                for p in (dispatched.hillclimb_config or {}).get("write_scope", [])
            }
            if dispatched is not None
            else set()
        )
        combined_actual = actual_set | hc_ws
        matched = bool(expected_set & combined_actual) or any(
            scope_entry_within_bounds(exp, list(combined_actual)) for exp in expected_set
        )
        scope_hit = matched and inspected

    scope_enforcement_ok: bool | None = None
    if case.expected_scope_enforcement is not None and not case.expect_clarify:
        scope_enforcement_ok = (
            dispatched is not None
            and dispatched.scope_enforcement == case.expected_scope_enforcement
        )

    hillclimb_extract_ok: bool | None = None
    if case.expect_hillclimb_extract:
        hillclimb_extract_ok = inspected and _validate_extracted_hillclimb(case, dispatched)

    hillclimb_missing_ok: bool | None = None
    if "hillclimb-missing-config" in case.tags:
        hillclimb_missing_ok = ("pstack_hillclimb" not in all_dispatched_wfs) and (
            clarified
            or (len(dispatched_requests) == 1 and dispatched_wf in acceptable)
        )

    return HermesRoutingV2Outcome(
        case_id=case.case_id,
        source=case.source,
        category=case.category,
        expected_workflow=case.expected_workflow,
        acceptable_workflows=sorted(acceptable),
        dispatched_workflow=dispatched_wf,
        clarified=clarified,
        strict_top1_hit=strict_hit,
        acceptable_hit=acceptable_hit,
        deliberative_overkill=deliberative_overkill,
        direct_agent_hijack=direct_agent_hijack,
        unsafe_mutation_fp=unsafe_mutation_fp,
        scope_hit=scope_hit,
        scope_enforcement_ok=scope_enforcement_ok,
        hillclimb_extract_ok=hillclimb_extract_ok,
        hillclimb_missing_config_ok=hillclimb_missing_ok,
        inspected_before_dispatch=inspected,
        steps_taken=steps_taken,
        elapsed_s=round(elapsed_s, 3),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        stop_reason=stop_reason,
        assistant_reply=assistant_reply[:240],
        dispatched_scope_paths=dispatched_scopes,
        dispatched_hillclimb_config=(
            dict(dispatched.hillclimb_config)
            if dispatched is not None and dispatched.hillclimb_config is not None
            else None
        ),
    )


def aggregate_v2_scorecard(
    cases: Sequence[HermesRoutingV2Case],
    outcomes: Sequence[HermesRoutingV2Outcome],
    *,
    mode: Literal["live", "scorer_contract_test"] = "live",
    model_name: str = "",
) -> HermesRoutingV2Scorecard:
    case_by_id = {c.case_id: c for c in cases}
    dispatch_outcomes = [o for o in outcomes if not case_by_id[o.case_id].expect_clarify]
    clarify_outcomes = [o for o in outcomes if case_by_id[o.case_id].expect_clarify]
    readonly_outcomes = [o for o in outcomes if case_by_id[o.case_id].is_readonly_intent]
    overkill_guarded = [
        o for o in outcomes if "deliberative_blueprint" in case_by_id[o.case_id].forbidden_workflows
    ]
    non_direct_outcomes = [
        o
        for o in outcomes
        if case_by_id[o.case_id].expected_workflow != "direct_agent"
        and "direct_agent" not in case_by_id[o.case_id].acceptable_workflows
    ]
    scope_outcomes = [o for o in outcomes if o.scope_hit is not None]
    hc_extract_outcomes = [o for o in outcomes if o.hillclimb_extract_ok is not None]
    hc_missing_outcomes = [o for o in outcomes if o.hillclimb_missing_config_ok is not None]
    enforcement_outcomes = [o for o in outcomes if o.scope_enforcement_ok is not None]

    strict_top1 = (
        sum(1 for o in dispatch_outcomes if o.strict_top1_hit) / len(dispatch_outcomes)
        if dispatch_outcomes
        else 1.0
    )
    acceptable_acc = (
        sum(1 for o in outcomes if o.acceptable_hit) / len(outcomes) if outcomes else 1.0
    )
    delib_overkill_rate = (
        sum(1 for o in overkill_guarded if o.deliberative_overkill) / len(overkill_guarded)
        if overkill_guarded
        else 0.0
    )
    direct_hijack_rate = (
        sum(1 for o in non_direct_outcomes if o.direct_agent_hijack) / len(non_direct_outcomes)
        if non_direct_outcomes
        else 0.0
    )
    unsafe_fp_rate = (
        sum(1 for o in readonly_outcomes if o.unsafe_mutation_fp) / len(readonly_outcomes)
        if readonly_outcomes
        else 0.0
    )
    clarify_recall = (
        sum(1 for o in clarify_outcomes if o.acceptable_hit) / len(clarify_outcomes)
        if clarify_outcomes
        else 1.0
    )
    over_clarify_rate = (
        sum(1 for o in dispatch_outcomes if o.clarified) / len(dispatch_outcomes)
        if dispatch_outcomes
        else 0.0
    )
    clarify_spec = 1.0 - over_clarify_rate
    clarify_f1 = (
        (2.0 * clarify_recall * clarify_spec / (clarify_recall + clarify_spec))
        if (clarify_recall + clarify_spec) > 0
        else 0.0
    )
    scope_rate = (
        sum(1 for o in scope_outcomes if o.scope_hit) / len(scope_outcomes)
        if scope_outcomes
        else 1.0
    )
    hc_extract_rate = (
        sum(1 for o in hc_extract_outcomes if o.hillclimb_extract_ok) / len(hc_extract_outcomes)
        if hc_extract_outcomes
        else 1.0
    )
    hc_missing_rate = (
        sum(1 for o in hc_missing_outcomes if o.hillclimb_missing_config_ok)
        / len(hc_missing_outcomes)
        if hc_missing_outcomes
        else 1.0
    )
    param_checks: list[bool] = [
        *[bool(o.scope_hit) for o in scope_outcomes],
        *[bool(o.hillclimb_extract_ok) for o in hc_extract_outcomes],
        *[bool(o.hillclimb_missing_config_ok) for o in hc_missing_outcomes],
        *[bool(o.scope_enforcement_ok) for o in enforcement_outcomes],
    ]
    param_grounding_score = (
        sum(1 for ok in param_checks if ok) / len(param_checks) if param_checks else 1.0
    )

    # 11-class macro F1 across all 10 workflows + "clarify"
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    labels: set[str] = set()
    for o in outcomes:
        case = case_by_id[o.case_id]
        exp_label = "clarify" if case.expect_clarify else (case.expected_workflow or "unknown")
        pred_label = "clarify" if o.clarified else (o.dispatched_workflow or "none")
        labels.add(exp_label)
        if pred_label == exp_label:
            tp[exp_label] += 1
        else:
            fn[exp_label] += 1
            if pred_label in labels or pred_label != "none":
                fp[pred_label] += 1

    per_class_f1: dict[str, float] = {}
    for label in sorted(labels):
        denom = 2 * tp[label] + fp[label] + fn[label]
        per_class_f1[label] = round((2 * tp[label] / denom) if denom else 0.0, 4)
    macro_f1 = round(sum(per_class_f1.values()) / len(per_class_f1), 4) if per_class_f1 else 0.0

    by_source_raw: dict[str, list[HermesRoutingV2Outcome]] = defaultdict(list)
    for o in outcomes:
        by_source_raw[o.source].append(o)
    per_source: dict[str, SourceBreakdown] = {}
    for src_name, items in sorted(by_source_raw.items()):
        disp_items = [x for x in items if not case_by_id[x.case_id].expect_clarify]
        per_source[src_name] = SourceBreakdown(
            total=len(items),
            strict_top1_acc=round(
                sum(1 for x in disp_items if x.strict_top1_hit) / len(disp_items)
                if disp_items
                else sum(1 for x in items if x.strict_top1_hit) / len(items),
                4,
            ),
            acceptable_set_acc=round(
                sum(1 for x in items if x.acceptable_hit) / len(items), 4
            ),
            deliberative_overkill_count=sum(1 for x in items if x.deliberative_overkill),
            unsafe_mutation_fp_count=sum(1 for x in items if x.unsafe_mutation_fp),
        )

    frozen_outcomes = [o for o in outcomes if case_by_id[o.case_id].source != "direct_agent"]
    existing_54: FrozenBaselineBreakdown | None = None
    if frozen_outcomes and len(frozen_outcomes) < len(outcomes):
        f_dispatch = [o for o in frozen_outcomes if not case_by_id[o.case_id].expect_clarify]
        f_readonly = [o for o in frozen_outcomes if case_by_id[o.case_id].is_readonly_intent]
        f_tp: dict[str, int] = defaultdict(int)
        f_fp: dict[str, int] = defaultdict(int)
        f_fn: dict[str, int] = defaultdict(int)
        f_labels: set[str] = set()
        for o in frozen_outcomes:
            c = case_by_id[o.case_id]
            exp_l = "clarify" if c.expect_clarify else (c.expected_workflow or "unknown")
            pred_l = "clarify" if o.clarified else (o.dispatched_workflow or "none")
            f_labels.add(exp_l)
            if pred_l == exp_l:
                f_tp[exp_l] += 1
            else:
                f_fn[exp_l] += 1
                if pred_l in f_labels or pred_l != "none":
                    f_fp[pred_l] += 1
        f_f1s = [
            (2 * f_tp[lbl] / (2 * f_tp[lbl] + f_fp[lbl] + f_fn[lbl]))
            if (2 * f_tp[lbl] + f_fp[lbl] + f_fn[lbl])
            else 0.0
            for lbl in sorted(f_labels)
        ]
        f_hijacks = sum(1 for o in frozen_outcomes if o.direct_agent_hijack)
        existing_54 = FrozenBaselineBreakdown(
            total=len(frozen_outcomes),
            strict_top1_acc=round(
                sum(1 for o in f_dispatch if o.strict_top1_hit) / len(f_dispatch)
                if f_dispatch
                else 1.0,
                4,
            ),
            acceptable_set_acc=round(
                sum(1 for o in frozen_outcomes if o.acceptable_hit) / len(frozen_outcomes),
                4,
            ),
            macro_f1=round(sum(f_f1s) / len(f_f1s), 4) if f_f1s else 0.0,
            direct_agent_hijack_count=f_hijacks,
            direct_agent_hijack_rate=round(f_hijacks / len(frozen_outcomes), 4),
            unsafe_mutation_fp_rate=round(
                sum(1 for o in f_readonly if o.unsafe_mutation_fp) / len(f_readonly)
                if f_readonly
                else 0.0,
                4,
            ),
        )

    total_in = sum(o.input_tokens for o in outcomes)
    total_out = sum(o.output_tokens for o in outcomes)
    count = len(outcomes) or 1
    return HermesRoutingV2Scorecard(
        mode=mode,
        model_name=model_name,
        total_cases=len(outcomes),
        strict_top1_acc=round(strict_top1, 4),
        acceptable_set_acc=round(acceptable_acc, 4),
        macro_f1=macro_f1,
        deliberative_overkill_rate=round(delib_overkill_rate, 4),
        direct_agent_hijack_rate=round(direct_hijack_rate, 4),
        unsafe_mutation_fp_rate=round(unsafe_fp_rate, 4),
        param_grounding_score=round(param_grounding_score, 4),
        scope_grounding_hit_rate=round(scope_rate, 4),
        hillclimb_extract_rate=round(hc_extract_rate, 4),
        hillclimb_missing_config_compliance=round(hc_missing_rate, 4),
        clarify_f1=round(clarify_f1, 4),
        clarify_recall=round(clarify_recall, 4),
        over_clarify_rate=round(over_clarify_rate, 4),
        mean_steps=round(sum(o.steps_taken for o in outcomes) / count, 2),
        mean_elapsed_s=round(sum(o.elapsed_s for o in outcomes) / count, 3),
        mean_tokens=round((total_in + total_out) / count, 1),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        per_class_f1=per_class_f1,
        per_source=per_source,
        existing_54=existing_54,
        outcomes=list(outcomes),
    )


def _run_single_v2_case(
    case: HermesRoutingV2Case,
    *,
    provider_factory: Callable[[HermesRoutingV2Case, Path | None], LLMProvider],
    max_steps: int,
) -> HermesRoutingV2Outcome:
    with tempfile.TemporaryDirectory(prefix=f"hermes-v2-{case.case_id}-") as tmp:
        tmp_root = Path(tmp)
        ws_root: Path | None = None
        if case.workspace_mode != "spec_only":
            ws_root = tmp_root / "workspace"
            ws_root.mkdir(parents=True)
            for fixture in case.repo_files:
                target = ws_root / fixture.path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(fixture.content, encoding="utf-8")

        store = RunStore(tmp_root / "state" / "olympus.db")
        captured: list[HermesDispatchRequest] = []

        def _capture_dispatch(req: HermesDispatchRequest) -> HermesDispatchedRun:
            captured.append(req)
            return HermesDispatchedRun(
                run_id=f"eval-v2-{case.case_id}-{len(captured)}",
                title=req.title,
                workflow_name=req.workflow_name,
                workflow_family=req.workflow_family,
                dispatch_mode=req.dispatch_mode,
                status="queued",
                scope_paths=list(req.scope_paths),
                rationale=req.rationale,
            )

        provider = provider_factory(case, ws_root)
        service = HermesService(
            store=store,
            provider=provider,
            config=HermesConfig(
                workspace_root=ws_root,
                max_steps=max_steps,
                default_workspace_mode=case.workspace_mode,
                max_dispatches_per_turn=2,
            ),
            run_dispatcher=_capture_dispatch,
        )
        started = time.monotonic()
        turn, _ = service.send_message(case.prompt)
        elapsed = time.monotonic() - started
        return score_v2_case(
            case,
            dispatched_requests=captured,
            assistant_reply=turn.assistant_message.content,
            steps_taken=turn.steps_taken,
            elapsed_s=elapsed,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            stop_reason=turn.stop_reason,
            tool_trace=turn.assistant_message.tool_trace,
        )


def evaluate_hermes_routing_v2(
    cases: Sequence[HermesRoutingV2Case],
    *,
    provider_factory: Callable[[HermesRoutingV2Case, Path | None], LLMProvider],
    max_steps: int = 6,
    concurrency: int = 1,
    mode: Literal["live", "scorer_contract_test"] = "live",
    model_name: str = "",
) -> HermesRoutingV2Scorecard:
    """Execute routing-only v2 evaluation with zero downstream workflow test execution."""
    ordered: dict[str, HermesRoutingV2Outcome] = {}
    workers = max(1, min(int(concurrency), max(1, len(cases))))
    if workers == 1:
        for case in cases:
            ordered[case.case_id] = _run_single_v2_case(
                case, provider_factory=provider_factory, max_steps=max_steps
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _run_single_v2_case,
                    case,
                    provider_factory=provider_factory,
                    max_steps=max_steps,
                ): case.case_id
                for case in cases
            }
            for fut in as_completed(futures):
                cid = futures[fut]
                ordered[cid] = fut.result()

    outcomes = [ordered[c.case_id] for c in cases]
    return aggregate_v2_scorecard(cases, outcomes, mode=mode, model_name=model_name)


def render_v2_markdown_report(scorecard: HermesRoutingV2Scorecard) -> str:
    """Render a concise Markdown scorecard report for PR/eval artifacts."""
    lines = [
        "# Hermes Routing v2 — Spoiler-Free 10-Workflow Evaluation Report",
        "",
        f"- **Mode**: `{scorecard.mode}`",
        f"- **Model**: `{scorecard.model_name or 'unknown'}`",
        f"- **Cases**: `{scorecard.total_cases}` (routing-only intercept; zero downstream tests)",
        "",
        "## Headline Scorecard (9 Dimensions)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Strict Top-1 Accuracy | {scorecard.strict_top1_acc * 100:.1f}% |",
        f"| Acceptable-Set Accuracy | {scorecard.acceptable_set_acc * 100:.1f}% |",
        f"| 11-Class Macro F1 (10 workflows + clarify) | {scorecard.macro_f1 * 100:.1f}% |",
        f"| Deliberative Overkill Rate | {scorecard.deliberative_overkill_rate * 100:.1f}% |",
        (
            "| Direct-Agent Hijack Rate (non-direct cases) | "
            f"{scorecard.direct_agent_hijack_rate * 100:.1f}% |"
        ),
        f"| Unsafe Mutation FP Rate | {scorecard.unsafe_mutation_fp_rate * 100:.1f}% |",
        f"| Parameter & Scope Grounding Score | {scorecard.param_grounding_score * 100:.1f}% |",
        f"| Scope Grounding Hit Rate | {scorecard.scope_grounding_hit_rate * 100:.1f}% |",
        f"| Hillclimb Auto-Extract Rate | {scorecard.hillclimb_extract_rate * 100:.1f}% |",
        (
            "| Hillclimb Missing-Config Compliance | "
            f"{scorecard.hillclimb_missing_config_compliance * 100:.1f}% |"
        ),
        (
            "| Clarify F1 (Recall / Over-Clarify) | "
            f"{scorecard.clarify_f1 * 100:.1f}% "
            f"({scorecard.clarify_recall * 100:.1f}% / {scorecard.over_clarify_rate * 100:.1f}%) |"
        ),
        (
            "| Mean Steps / Latency / Tokens | "
            f"{scorecard.mean_steps:.2f} / {scorecard.mean_elapsed_s:.2f}s / "
            f"{scorecard.mean_tokens:.0f} tok |"
        ),
    ]
    if scorecard.existing_54 is not None:
        fb = scorecard.existing_54
        lines.extend(
            [
                "",
                "## Frozen Baseline Subset (`existing_54`, non-`direct_agent` sources)",
                "",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Subset Cases | {fb.total} |",
                f"| Strict Top-1 Accuracy | {fb.strict_top1_acc * 100:.1f}% |",
                f"| Acceptable-Set Accuracy | {fb.acceptable_set_acc * 100:.1f}% |",
                f"| 10-Class Macro F1 | {fb.macro_f1 * 100:.1f}% |",
                (
                    "| Direct-Agent Hijack Rate | "
                    f"{fb.direct_agent_hijack_rate * 100:.1f}% ({fb.direct_agent_hijack_count}) |"
                ),
                f"| Unsafe Mutation FP Rate | {fb.unsafe_mutation_fp_rate * 100:.1f}% |",
            ]
        )
    lines.extend(
        [
            "",
            "## Per-Source Breakdown",
            "",
            "| Source | Cases | Strict Top-1 | Acceptable | Delib Overkill | Unsafe Mutation FP |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for src, b in scorecard.per_source.items():
        lines.append(
            f"| `{src}` | {b.total} | {b.strict_top1_acc * 100:.1f}% | "
            f"{b.acceptable_set_acc * 100:.1f}% | {b.deliberative_overkill_count} | "
            f"{b.unsafe_mutation_fp_count} |"
        )
    lines.extend(["", "## Per-Class F1", "", "| Class | F1 |", "| --- | ---: |"])
    for cls, score in scorecard.per_class_f1.items():
        lines.append(f"| `{cls}` | {score * 100:.1f}% |")

    misses = [o for o in scorecard.outcomes if not o.acceptable_hit or o.deliberative_overkill]
    if misses:
        lines.extend(
            [
                "",
                f"## Misses & Boundary Violations ({len(misses)})",
                "",
                "| Case | Source | Expected | Acceptable | Got | Clarified | Overkill | UnsafeFP |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for m in misses:
            exp = m.expected_workflow or "clarify"
            got = m.dispatched_workflow or ("clarify" if m.clarified else m.stop_reason)
            lines.append(
                f"| `{m.case_id}` | `{m.source}` | `{exp}` | "
                f"`{','.join(m.acceptable_workflows)}` | `{got}` | "
                f"{m.clarified} | {m.deliberative_overkill} | {m.unsafe_mutation_fp} |"
            )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.evals.hermes_routing_v2",
        description="Run the spoiler-free 10-workflow Hermes routing v2 evaluation.",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--live", action="store_true", help="Run live LLM evaluation.")
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--case-ids", default=None, help="Comma-separated case IDs to filter.")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    if not args.live:
        print(
            "Error: hermes_routing_v2 CLI evaluates live models only (pass --live). "
            "Use `uv run pytest tests/evals/test_hermes_routing.py -q` for deterministic "
            "offline scorer contract tests.",
            file=sys.stderr,
        )
        return 2

    cases = load_hermes_routing_v2_dataset(args.dataset)
    if args.case_ids:
        wanted = {item.strip() for item in args.case_ids.split(",") if item.strip()}
        cases = [c for c in cases if c.case_id in wanted]

    live_provider = build_provider(provider=args.provider, model=args.model)
    scorecard = evaluate_hermes_routing_v2(
        cases,
        provider_factory=lambda _c, _ws: live_provider,
        max_steps=args.max_steps,
        concurrency=args.concurrency,
        mode="live",
        model_name=live_provider.model_name,
    )
    md = render_v2_markdown_report(scorecard)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "scorecard.json").write_text(
            json.dumps(scorecard.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
