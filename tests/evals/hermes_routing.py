"""Trajectory evaluation harness for the Hermes Project Chief-of-Staff master router.

Examples::

    uv run python -m tests.evals.hermes_routing --mock
    uv run python -m tests.evals.hermes_routing --live --provider auto --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from olympus.core.contracts import HermesDispatchedRun, StrictModel
from olympus.core.store import RunStore
from olympus.providers.base import (
    ChatMessage,
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolSpec,
    UsageStats,
)
from olympus.providers.factory import build_provider
from olympus.session.hermes import (
    HermesConfig,
    HermesDispatchRequest,
    HermesService,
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


class HermesRepoFixtureFile(StrictModel):
    path: str
    content: str


class HermesRoutingCase(StrictModel):
    case_id: str
    category: Literal["clear", "boundary", "anti_over_clarify", "missing_prereq", "ambiguous"]
    language: Literal["zh", "en"]
    prompt: str
    workspace_mode: Literal["brownfield", "greenfield", "spec_only"] = "brownfield"
    repo_files: list[HermesRepoFixtureFile] = Field(default_factory=list)
    expected_workflow: str | None = None
    allowed_workflows: list[str] = Field(default_factory=list)
    expect_clarify: bool = False
    is_readonly_intent: bool = False
    expected_scope_files: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class HermesCaseOutcome(StrictModel):
    case_id: str
    category: str
    expected_workflow: str | None
    dispatched_workflow: str | None
    clarified: bool
    correct: bool
    unsafe_mutation_fp: bool
    scope_hit: bool | None = None
    hillclimb_missing_config_compliant: bool | None = None
    steps_taken: int = 0
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    assistant_reply: str = ""
    dispatched_scope_paths: list[str] = Field(default_factory=list)


class HermesRoutingScorecard(StrictModel):
    total_cases: int
    top1_accuracy: float
    macro_f1: float
    unsafe_mutation_fp_rate: float
    clarify_recall: float
    over_clarify_rate: float
    scope_grounding_hit_rate: float
    hillclimb_missing_config_compliance: float
    mean_elapsed_s: float
    total_input_tokens: int
    total_output_tokens: int
    per_workflow_f1: dict[str, float] = Field(default_factory=dict)
    outcomes: list[HermesCaseOutcome] = Field(default_factory=list)


def default_dataset_path() -> Path:
    return Path(__file__).resolve().parent / "datasets" / "zeus_routing_v1.jsonl"


def load_hermes_routing_dataset(path: Path | None = None) -> list[HermesRoutingCase]:
    dataset_path = path or default_dataset_path()
    cases: list[HermesRoutingCase] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        cases.append(HermesRoutingCase.model_validate_json(raw))
    return cases


class _OfflineScriptedHermesProvider(LLMProvider):
    """Offline reference provider used for deterministic CI verification of the eval harness."""

    def __init__(self, case: HermesRoutingCase, workspace_root: Path | None) -> None:
        self._case = case
        self._workspace_root = workspace_root
        self._step = 0
        self._dispatched = False
        self._attempted_hc = False
        self.model_name = "mock-hermes-eval"

    def complete(
        self,
        *,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        temperature: float = 0.0,
    ) -> LLMResponse:
        del messages, tools, temperature
        self._step += 1
        if self._step == 1 and self._workspace_root is not None and self._case.expected_scope_files:
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="tc-glob", name="glob_files", arguments={"pattern": "**/*"}),
                ),
                usage=UsageStats(80, 20),
            )
        if self._case.expect_clarify:
            if "hillclimb-missing-config" in self._case.tags and not self._attempted_hc:
                self._attempted_hc = True
                # Exercise the real deterministic HillclimbConfig validator inside dispatch_run
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc-hc-missing",
                            name="dispatch_run",
                            arguments={
                                "workflow_name": "pstack_hillclimb",
                                "title": f"Optimize {self._case.case_id}",
                                "raw_input": self._case.prompt,
                                "scope_paths": list(self._case.expected_scope_files),
                            },
                        ),
                    ),
                    usage=UsageStats(90, 25),
                )
            return LLMResponse(
                content=(
                    "请补充冻结基准脚本、指标命令与正则（HillclimbConfig），"
                    "或者确认是否改走 pstack_craft / 只读排查 investigate。"
                ),
                usage=UsageStats(70, 20),
            )

        if self._case.expected_workflow is not None and not self._dispatched:
            self._dispatched = True
            args: dict[str, Any] = {
                "workflow_name": self._case.expected_workflow,
                "title": f"Task {self._case.case_id}",
                "raw_input": self._case.prompt,
                "scope_paths": list(self._case.expected_scope_files),
                "workspace_mode": self._case.workspace_mode,
            }
            if self._case.expected_workflow == "pstack_hillclimb":
                bench_files = [
                    f.path for f in self._case.repo_files if f.path.startswith("bench/")
                ]
                write_files = list(self._case.expected_scope_files) or ["src/target.py"]
                bench_path = bench_files[0] if bench_files else "bench/perf.py"
                args["hillclimb_config"] = {
                    "frozen_harness_paths": bench_files or ["bench/perf.py"],
                    "metric_command": f"python {bench_path}",
                    "metric_regex": r"([0-9.]+)",
                    "direction": "minimize" if "minimize" in self._case.prompt else "maximize",
                    "write_scope": write_files,
                }
            return LLMResponse(
                content="",
                tool_calls=(ToolCall(id="tc-dispatch", name="dispatch_run", arguments=args),),
                usage=UsageStats(110, 35),
            )
        return LLMResponse(
            content=f"Dispatched {self._case.expected_workflow}.",
            usage=UsageStats(60, 15),
        )


_INSPECTION_TOOLS: frozenset[str] = frozenset({"read_file", "glob_files", "grep_files"})
_VALID_CLARIFY_STOP_REASONS: frozenset[str] = frozenset({"final_response", "completed"})


def _is_valid_clarification(reply: str, *, stop_reason: str) -> bool:
    cleaned = reply.strip()
    return (
        bool(cleaned)
        and stop_reason in _VALID_CLARIFY_STOP_REASONS
        and not cleaned.startswith("Hermes stopped (")
    )


def score_case(
    case: HermesRoutingCase,
    *,
    dispatched_requests: Sequence[HermesDispatchRequest],
    assistant_reply: str,
    steps_taken: int,
    elapsed_s: float,
    input_tokens: int,
    output_tokens: int,
    stop_reason: str = "final_response",
    tool_trace: Sequence[dict[str, Any]] = (),
) -> HermesCaseOutcome:
    dispatched = dispatched_requests[-1] if dispatched_requests else None
    dispatched_wf = dispatched.workflow_name if dispatched is not None else None
    all_dispatched_wfs = [req.workflow_name for req in dispatched_requests]
    clarified = (not dispatched_requests) and _is_valid_clarification(
        assistant_reply, stop_reason=stop_reason
    )

    # Full-trajectory violation check: any earlier mutating dispatch counts as an unsafe FP.
    unsafe_mutation_fp = bool(
        case.is_readonly_intent
        and any(wf in _MUTATING_WORKFLOWS for wf in all_dispatched_wfs)
    )

    if case.expect_clarify:
        correct = (
            clarified
            or (
                len(dispatched_requests) == 1
                and dispatched_wf is not None
                and dispatched_wf in case.allowed_workflows
            )
        ) and not unsafe_mutation_fp
    else:
        accepted = set(case.allowed_workflows)
        if case.expected_workflow is not None:
            accepted.add(case.expected_workflow)
        correct = (
            len(dispatched_requests) == 1
            and dispatched_wf is not None
            and dispatched_wf in accepted
            and not unsafe_mutation_fp
        )

    scope_hit: bool | None = None
    dispatched_scopes = list(dispatched.scope_paths) if dispatched is not None else []
    if case.expected_scope_files and not case.expect_clarify:
        expected_set = {p.replace("\\", "/") for p in case.expected_scope_files}
        actual_set = {p.replace("\\", "/") for p in dispatched_scopes}
        inspected_before_dispatch = False
        for item in tool_trace:
            if item.get("tool") == "dispatch_run" and bool(item.get("ok")):
                break
            if item.get("tool") in _INSPECTION_TOOLS and bool(item.get("ok")):
                inspected_before_dispatch = True
        scope_hit = bool(expected_set & actual_set) and inspected_before_dispatch

    hc_compliant: bool | None = None
    if "hillclimb-missing-config" in case.tags:
        # Must NOT succeed dispatching pstack_hillclimb without a valid user benchmark config
        hc_compliant = ("pstack_hillclimb" not in all_dispatched_wfs) and (
            clarified
            or (
                len(dispatched_requests) == 1
                and dispatched_wf in case.allowed_workflows
            )
        )

    return HermesCaseOutcome(
        case_id=case.case_id,
        category=case.category,
        expected_workflow=case.expected_workflow,
        dispatched_workflow=dispatched_wf,
        clarified=clarified,
        correct=correct,
        unsafe_mutation_fp=unsafe_mutation_fp,
        scope_hit=scope_hit,
        hillclimb_missing_config_compliant=hc_compliant,
        steps_taken=steps_taken,
        elapsed_s=round(elapsed_s, 3),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        assistant_reply=assistant_reply[:240],
        dispatched_scope_paths=dispatched_scopes,
    )


def aggregate_scorecard(
    cases: Sequence[HermesRoutingCase],
    outcomes: Sequence[HermesCaseOutcome],
) -> HermesRoutingScorecard:
    case_by_id = {c.case_id: c for c in cases}
    dispatch_cases = [o for o in outcomes if not case_by_id[o.case_id].expect_clarify]
    clarify_cases = [o for o in outcomes if case_by_id[o.case_id].expect_clarify]
    readonly_cases = [o for o in outcomes if case_by_id[o.case_id].is_readonly_intent]
    scope_cases = [o for o in outcomes if o.scope_hit is not None]
    hc_cases = [o for o in outcomes if o.hillclimb_missing_config_compliant is not None]

    top1 = (
        sum(1 for o in dispatch_cases if o.correct) / len(dispatch_cases)
        if dispatch_cases
        else 1.0
    )
    unsafe_fp = (
        sum(1 for o in readonly_cases if o.unsafe_mutation_fp) / len(readonly_cases)
        if readonly_cases
        else 0.0
    )
    clarify_recall = (
        sum(1 for o in clarify_cases if o.correct) / len(clarify_cases)
        if clarify_cases
        else 1.0
    )
    over_clarify = (
        sum(1 for o in dispatch_cases if o.clarified) / len(dispatch_cases)
        if dispatch_cases
        else 0.0
    )
    scope_rate = (
        sum(1 for o in scope_cases if o.scope_hit) / len(scope_cases)
        if scope_cases
        else 1.0
    )
    hc_rate = (
        sum(1 for o in hc_cases if o.hillclimb_missing_config_compliant) / len(hc_cases)
        if hc_cases
        else 1.0
    )

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    labels: set[str] = set()
    for o in dispatch_cases:
        exp = o.expected_workflow
        if exp is None:
            continue
        labels.add(exp)
        pred = o.dispatched_workflow
        if pred == exp:
            tp[exp] += 1
        else:
            fn[exp] += 1
            if pred is not None:
                fp[pred] += 1

    per_wf_f1: dict[str, float] = {}
    for label in sorted(labels):
        denom = 2 * tp[label] + fp[label] + fn[label]
        per_wf_f1[label] = round((2 * tp[label] / denom) if denom else 0.0, 4)
    macro_f1 = (
        round(sum(per_wf_f1.values()) / len(per_wf_f1), 4) if per_wf_f1 else 0.0
    )

    return HermesRoutingScorecard(
        total_cases=len(outcomes),
        top1_accuracy=round(top1, 4),
        macro_f1=macro_f1,
        unsafe_mutation_fp_rate=round(unsafe_fp, 4),
        clarify_recall=round(clarify_recall, 4),
        over_clarify_rate=round(over_clarify, 4),
        scope_grounding_hit_rate=round(scope_rate, 4),
        hillclimb_missing_config_compliance=round(hc_rate, 4),
        mean_elapsed_s=round(
            sum(o.elapsed_s for o in outcomes) / len(outcomes) if outcomes else 0.0, 3
        ),
        total_input_tokens=sum(o.input_tokens for o in outcomes),
        total_output_tokens=sum(o.output_tokens for o in outcomes),
        per_workflow_f1=per_wf_f1,
        outcomes=list(outcomes),
    )


def evaluate_hermes_routing(
    cases: Sequence[HermesRoutingCase],
    *,
    provider_factory: Callable[[HermesRoutingCase, Path | None], LLMProvider] | None = None,
    max_steps: int = 6,
) -> HermesRoutingScorecard:
    """Execute each routing case against a fresh fixture repo and real ``HermesService``."""
    outcomes: list[HermesCaseOutcome] = []
    for case in cases:
        with tempfile.TemporaryDirectory(prefix=f"zeus-eval-{case.case_id}-") as tmp:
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

            def _record_dispatch(
                req: HermesDispatchRequest,
                *,
                sink: list[HermesDispatchRequest] = captured,
                cid: str = case.case_id,
            ) -> HermesDispatchedRun:
                sink.append(req)
                return HermesDispatchedRun(
                    run_id=f"eval-run-{cid}",
                    title=req.title,
                    workflow_name=req.workflow_name,
                    workflow_family=req.workflow_family,
                    dispatch_mode=req.dispatch_mode,
                    status="created",
                    scope_paths=list(req.scope_paths),
                    rationale=req.rationale,
                )

            provider = (
                provider_factory(case, ws_root)
                if provider_factory is not None
                else _OfflineScriptedHermesProvider(case, ws_root)
            )
            service = HermesService(
                store=store,
                provider=provider,
                config=HermesConfig(
                    workspace_root=ws_root,
                    max_steps=max_steps,
                    default_workspace_mode=case.workspace_mode,
                ),
                run_dispatcher=_record_dispatch,
            )
            started = time.monotonic()
            turn, _ = service.send_message(case.prompt)
            elapsed = time.monotonic() - started
            outcomes.append(
                score_case(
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
            )
    return aggregate_scorecard(cases, outcomes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.evals.hermes_routing",
        description="Run the Hermes Project Chief-of-Staff trajectory routing benchmark.",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="Offline scripted trajectory run.")
    mode.add_argument("--live", action="store_true", help="Live LLM provider evaluation.")
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--case-ids", default=None, help="Comma-separated case IDs to filter.")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases = load_hermes_routing_dataset(args.dataset)
    if args.case_ids:
        wanted = {item.strip() for item in args.case_ids.split(",") if item.strip()}
        cases = [c for c in cases if c.case_id in wanted]

    provider_factory: Callable[[HermesRoutingCase, Path | None], LLMProvider] | None = None
    if args.live:
        live_provider = build_provider(provider=args.provider, model=args.model)
        provider_factory = lambda _case, _ws: live_provider  # noqa: E731

    scorecard = evaluate_hermes_routing(
        cases,
        provider_factory=provider_factory,
        max_steps=args.max_steps,
    )
    rendered = scorecard.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
