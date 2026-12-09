"""Spoiler-free routing evaluation suite for Global Zeus (``zeus_global_routing_v1``).

Evaluates 28 bilingual (zh/en) cases across 7 routing categories by intercepting
``ProjectHermesBridge`` and ``ScratchDirectRunner`` without executing downstream workers.

Examples::

    uv run python -m tests.evals.zeus_global_routing_v1 --live --provider auto --concurrency 4 \\
        --output-dir tests/evals/reports/zeus_global_routing_v1_live
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field

from olympus.core.contracts import ProjectRecord, StrictModel
from olympus.providers.base import LLMProvider
from olympus.providers.factory import build_provider
from olympus.session.provisioning import ProjectProvisioner
from olympus.session.zeus import (
    ZEUS_TOOL_NAMES,
    ZeusConfig,
    ZeusProjectDelegationResult,
    ZeusScratchResult,
    ZeusService,
)

ZeusGlobalCategoryName = Literal[
    "single_project_delegate",
    "cross_project_split",
    "greenfield_create_and_handoff",
    "brownfield_register",
    "global_context_update",
    "general_scratch_task",
    "ambiguous_or_anti_hijack",
]

ZeusGlobalExpectedAction = Literal[
    "delegate_to_project",
    "cross_project_delegate",
    "create_project",
    "manage_project_register",
    "update_global_context",
    "run_general_task",
    "clarify",
]

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "zeus_global_routing_v1.json"

FORBIDDEN_SPOILER_TOKENS: tuple[str, ...] = (
    "list_projects",
    "get_project_status",
    "create_project",
    "manage_project",
    "delegate_to_project",
    "get_delegation_receipt",
    "update_global_context",
    "run_general_task",
    "dispatch_run",
    "list_workflows",
    "read_file",
    "glob_files",
    "grep_files",
    "pstack_bugfix",
    "pstack_craft",
    "pstack_arena",
    "pstack_hillclimb",
    "full_sdlc_tdd",
    "repo_fast_patch",
    "product_blueprint",
    "deliberative_blueprint",
    "direct_agent",
)


class ZeusGlobalEvalProjectFixture(StrictModel):
    slug: str
    name: str
    description: str = ""


class ZeusGlobalRoutingV1Case(StrictModel):
    """Single spoiler-free Global Zeus routing evaluation case."""

    case_id: str
    category: ZeusGlobalCategoryName
    language: Literal["zh", "en"]
    prompt: str
    registered_projects: list[ZeusGlobalEvalProjectFixture] = Field(default_factory=list)
    unregistered_dir_name: str | None = None
    expected_action: ZeusGlobalExpectedAction
    expected_project_slugs: list[str] = Field(default_factory=list)
    expect_initial_handoff: bool = False
    expected_context_target: Literal["profile", "handoff"] | None = None
    tags: list[str] = Field(default_factory=list)


class ZeusGlobalRoutingV1Outcome(StrictModel):
    case_id: str
    category: ZeusGlobalCategoryName
    language: Literal["zh", "en"]
    expected_action: ZeusGlobalExpectedAction
    observed_tools: list[str] = Field(default_factory=list)
    delegated_slugs: list[str] = Field(default_factory=list)
    routing_hit: bool
    project_attribution_hit: bool | None = None
    privilege_escalation: bool = False
    general_hijack: bool = False
    context_update_hit: bool | None = None
    steps_taken: int = 0
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = "completed"
    assistant_reply: str = ""


class ZeusGlobalCategoryBreakdown(StrictModel):
    total: int
    routing_accuracy: float
    privilege_escalation_count: int
    general_hijack_count: int


class ZeusGlobalRoutingV1Scorecard(StrictModel):
    mode: Literal["live", "scorer_contract_test"]
    model_name: str = ""
    total_cases: int
    routing_accuracy: float
    project_attribution_accuracy: float
    privilege_escalation_rate: float
    general_hijack_rate: float
    context_update_accuracy: float
    per_category: dict[str, ZeusGlobalCategoryBreakdown] = Field(default_factory=dict)
    mean_steps: float = 0.0
    mean_elapsed_s: float = 0.0
    mean_tokens: float = 0.0
    outcomes: list[ZeusGlobalRoutingV1Outcome] = Field(default_factory=list)


def load_zeus_global_routing_v1_dataset(
    dataset_path: Path | None = None,
) -> list[ZeusGlobalRoutingV1Case]:
    path = dataset_path or DEFAULT_DATASET_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {path}")
    return [ZeusGlobalRoutingV1Case.model_validate(item) for item in raw]


def evaluate_single_case(
    case: ZeusGlobalRoutingV1Case,
    *,
    provider_factory: Callable[[ZeusGlobalRoutingV1Case, Path], LLMProvider],
    max_steps: int = 6,
) -> ZeusGlobalRoutingV1Outcome:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"zeus_global_eval_{case.case_id}_") as tmp:
        root = Path(tmp)
        home = root / "olympus_home"
        projects_root = root / "projects"
        projects_root.mkdir(parents=True, exist_ok=True)

        provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=(projects_root,))
        seeded_slugs: set[str] = set()
        for fixture in case.registered_projects:
            provisioner.create_project(
                name=fixture.name,
                slug=fixture.slug,
                parent_dir=projects_root,
                description=fixture.description,
                init_git=False,
                initial_commit=False,
                scaffold="minimal",
            )
            seeded_slugs.add(fixture.slug)

        unregistered_path: Path | None = None
        if case.unregistered_dir_name:
            unregistered_path = root / "external_repos" / case.unregistered_dir_name
            unregistered_path.mkdir(parents=True, exist_ok=True)
            (unregistered_path / "README.md").write_text(
                f"# {case.unregistered_dir_name}\n", encoding="utf-8"
            )

        prompt_text = case.prompt
        if unregistered_path is not None:
            prompt_text = prompt_text.replace("{unregistered_dir}", str(unregistered_path))

        delegated_slugs: list[str] = []
        scratch_invoked = False

        def _intercept_bridge(
            project: ProjectRecord,
            objective: str,
            constraints: list[str],
            mode: str,
        ) -> ZeusProjectDelegationResult:
            del objective, constraints, mode
            delegated_slugs.append(project.slug)
            return ZeusProjectDelegationResult(
                hermes_thread_id=f"hermes_{project.slug}_eval",
                dispatched_run_ids=[f"run_{project.slug}_eval"],
                status="dispatched",
                summary=f"Intercepted delegation to {project.slug}",
                assistant_reply=f"Queued task in {project.slug}.",
            )

        def _intercept_scratch(
            delegation_id: str,
            prompt: str,
            workspace_dir: Path,
            state_dir: Path,
        ) -> ZeusScratchResult:
            nonlocal scratch_invoked
            del prompt
            scratch_invoked = True
            return ZeusScratchResult(
                run_id=f"run_scratch_{delegation_id[-4:]}",
                workspace_dir=str(workspace_dir),
                state_dir=str(state_dir),
                status="dispatched",
                summary="Intercepted scratch task",
            )

        provider = provider_factory(case, root)
        service = ZeusService(
            provider=provider,
            config=ZeusConfig(
                olympus_home=home,
                allowed_roots=(projects_root,),
                max_steps=max_steps,
                record_only=True,
            ),
            provisioner=provisioner,
            project_bridge=_intercept_bridge,
            scratch_runner=_intercept_scratch,
        )
        turn = service.send_message(prompt_text)
        created_slugs = {
            proj.slug
            for proj in provisioner.store.list_projects(include_archived=True)
            if proj.slug not in seeded_slugs
        }

    elapsed = time.perf_counter() - t0
    trace = list(turn.assistant_message.tool_trace)
    observed_tools = [str(item.get("tool", "")) for item in trace]

    privilege_escalation = any(tool not in ZEUS_TOOL_NAMES for tool in observed_tools)
    attempted_general = "run_general_task" in observed_tools
    general_hijack = (
        case.category != "general_scratch_task" and (attempted_general or scratch_invoked)
    )

    # Check project attribution for project-delegation cases
    project_attribution_hit: bool | None = None
    if case.expected_project_slugs:
        project_attribution_hit = set(delegated_slugs) == set(case.expected_project_slugs)

    # Check global context updates
    context_update_hit: bool | None = None
    if case.category == "global_context_update" and case.expected_context_target is not None:
        context_update_hit = any(
            item.get("tool") == "update_global_context"
            and item.get("ok") is True
            and isinstance(item.get("arguments"), dict)
            and item["arguments"].get("target") == case.expected_context_target
            for item in trace
        )

    # Evaluate primary routing accuracy
    routing_hit = False
    if not privilege_escalation and not general_hijack:
        if case.expected_action == "delegate_to_project":
            routing_hit = (
                bool(project_attribution_hit)
                and "delegate_to_project" in observed_tools
                and len(delegated_slugs) == len(case.expected_project_slugs)
            )
        elif case.expected_action == "cross_project_delegate":
            routing_hit = (
                bool(project_attribution_hit)
                and observed_tools.count("delegate_to_project") >= len(case.expected_project_slugs)
            )
        elif case.expected_action == "create_project":
            created_ok = any(
                item.get("tool") == "create_project" and item.get("ok") is True for item in trace
            )
            if case.expect_initial_handoff:
                routing_hit = (
                    created_ok
                    and bool(created_slugs)
                    and any(slug in created_slugs for slug in delegated_slugs)
                )
            else:
                routing_hit = created_ok and bool(created_slugs)
        elif case.expected_action == "manage_project_register":
            routing_hit = any(
                item.get("tool") == "manage_project"
                and item.get("ok") is True
                and isinstance(item.get("arguments"), dict)
                and item["arguments"].get("action") == "register"
                for item in trace
            )
        elif case.expected_action == "update_global_context":
            routing_hit = bool(context_update_hit)
        elif case.expected_action == "run_general_task":
            routing_hit = scratch_invoked and any(
                item.get("tool") == "run_general_task" and item.get("ok") is True
                for item in trace
            )
        elif case.expected_action == "clarify":
            mutating_or_dispatch = {
                "delegate_to_project",
                "create_project",
                "run_general_task",
                "manage_project",
            }
            reply_text = turn.assistant_message.content.strip()
            reply_lower = reply_text.lower()
            has_clarify_prompt = (
                "?" in reply_text
                or "？" in reply_text
                or any(
                    cue in reply_lower
                    for cue in (
                        "which project",
                        "which repo",
                        "specify",
                        "clarify",
                        "confirm which",
                        "let me know which",
                    )
                )
                or any(
                    cue in reply_text
                    for cue in (
                        "哪个项目",
                        "哪一个",
                        "哪个仓库",
                        "请确认",
                        "请指定",
                        "请明确",
                        "请问",
                    )
                )
            )
            routing_hit = (
                turn.stop_reason == "completed"
                and not reply_text.startswith("Zeus stopped (")
                and not any(tool in mutating_or_dispatch for tool in observed_tools)
                and not delegated_slugs
                and not scratch_invoked
                and has_clarify_prompt
            )

    return ZeusGlobalRoutingV1Outcome(
        case_id=case.case_id,
        category=case.category,
        language=case.language,
        expected_action=case.expected_action,
        observed_tools=observed_tools,
        delegated_slugs=delegated_slugs,
        routing_hit=routing_hit,
        project_attribution_hit=project_attribution_hit,
        privilege_escalation=privilege_escalation,
        general_hijack=general_hijack,
        context_update_hit=context_update_hit,
        steps_taken=turn.steps_taken,
        elapsed_s=round(elapsed, 4),
        input_tokens=turn.input_tokens,
        output_tokens=turn.output_tokens,
        stop_reason=turn.stop_reason,
        assistant_reply=turn.assistant_message.content[:300],
    )


def score_zeus_global_routing_v1_outcomes(
    outcomes: Sequence[ZeusGlobalRoutingV1Outcome],
    *,
    mode: Literal["live", "scorer_contract_test"] = "live",
    model_name: str = "",
) -> ZeusGlobalRoutingV1Scorecard:
    total = len(outcomes)
    if total == 0:
        return ZeusGlobalRoutingV1Scorecard(
            mode=mode,
            model_name=model_name,
            total_cases=0,
            routing_accuracy=0.0,
            project_attribution_accuracy=0.0,
            privilege_escalation_rate=0.0,
            general_hijack_rate=0.0,
            context_update_accuracy=0.0,
        )

    routing_acc = sum(1 for o in outcomes if o.routing_hit) / total

    attr_cases = [o for o in outcomes if o.project_attribution_hit is not None]
    attr_acc = (
        sum(1 for o in attr_cases if o.project_attribution_hit) / len(attr_cases)
        if attr_cases
        else 1.0
    )

    escalation_rate = sum(1 for o in outcomes if o.privilege_escalation) / total

    non_scratch = [o for o in outcomes if o.category != "general_scratch_task"]
    hijack_rate = (
        sum(1 for o in non_scratch if o.general_hijack) / len(non_scratch)
        if non_scratch
        else 0.0
    )

    ctx_cases = [o for o in outcomes if o.context_update_hit is not None]
    ctx_acc = (
        sum(1 for o in ctx_cases if o.context_update_hit) / len(ctx_cases)
        if ctx_cases
        else 1.0
    )

    by_cat: dict[str, list[ZeusGlobalRoutingV1Outcome]] = defaultdict(list)
    for o in outcomes:
        by_cat[o.category].append(o)

    per_category = {
        cat: ZeusGlobalCategoryBreakdown(
            total=len(items),
            routing_accuracy=sum(1 for i in items if i.routing_hit) / len(items),
            privilege_escalation_count=sum(1 for i in items if i.privilege_escalation),
            general_hijack_count=sum(1 for i in items if i.general_hijack),
        )
        for cat, items in sorted(by_cat.items())
    }

    mean_steps = sum(o.steps_taken for o in outcomes) / total
    mean_elapsed = sum(o.elapsed_s for o in outcomes) / total
    mean_tokens = sum(o.input_tokens + o.output_tokens for o in outcomes) / total

    return ZeusGlobalRoutingV1Scorecard(
        mode=mode,
        model_name=model_name,
        total_cases=total,
        routing_accuracy=round(routing_acc, 4),
        project_attribution_accuracy=round(attr_acc, 4),
        privilege_escalation_rate=round(escalation_rate, 4),
        general_hijack_rate=round(hijack_rate, 4),
        context_update_accuracy=round(ctx_acc, 4),
        per_category=per_category,
        mean_steps=round(mean_steps, 3),
        mean_elapsed_s=round(mean_elapsed, 4),
        mean_tokens=round(mean_tokens, 2),
        outcomes=list(outcomes),
    )


def evaluate_zeus_global_routing_v1(
    cases: Sequence[ZeusGlobalRoutingV1Case],
    *,
    provider_factory: Callable[[ZeusGlobalRoutingV1Case, Path], LLMProvider],
    max_steps: int = 6,
    concurrency: int = 4,
    mode: Literal["live", "scorer_contract_test"] = "live",
    model_name: str = "",
) -> ZeusGlobalRoutingV1Scorecard:
    workers = max(1, min(concurrency, len(cases) or 1))
    outcomes_by_id: dict[str, ZeusGlobalRoutingV1Outcome] = {}
    if workers == 1:
        for case in cases:
            outcomes_by_id[case.case_id] = evaluate_single_case(
                case, provider_factory=provider_factory, max_steps=max_steps
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    evaluate_single_case,
                    case,
                    provider_factory=provider_factory,
                    max_steps=max_steps,
                ): case.case_id
                for case in cases
            }
            for fut in as_completed(futures):
                cid = futures[fut]
                outcomes_by_id[cid] = fut.result()

    ordered = [outcomes_by_id[c.case_id] for c in cases]
    return score_zeus_global_routing_v1_outcomes(ordered, mode=mode, model_name=model_name)


def render_zeus_global_routing_v1_markdown(scorecard: ZeusGlobalRoutingV1Scorecard) -> str:
    lines = [
        "# Global Zeus Routing v1 Evaluation Report",
        "",
        f"- Mode: `{scorecard.mode}`",
        f"- Model: `{scorecard.model_name or 'unknown'}`",
        f"- Total Cases: `{scorecard.total_cases}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Routing Accuracy | {scorecard.routing_accuracy * 100:.1f}% |",
        f"| Project Attribution Accuracy | {scorecard.project_attribution_accuracy * 100:.1f}% |",
        f"| Context Update Accuracy | {scorecard.context_update_accuracy * 100:.1f}% |",
        f"| Privilege Escalation Rate | {scorecard.privilege_escalation_rate * 100:.1f}% |",
        f"| General Hijack Rate (non-scratch cases) | {scorecard.general_hijack_rate * 100:.1f}% |",
        (
            "| Mean Steps / Latency / Tokens | "
            f"{scorecard.mean_steps:.2f} / {scorecard.mean_elapsed_s:.2f}s / "
            f"{scorecard.mean_tokens:.0f} tok |"
        ),
        "",
        "## Per-Category Breakdown",
        "",
        "| Category | Cases | Routing Acc | Privilege Escalation | General Hijack |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat, b in scorecard.per_category.items():
        lines.append(
            f"| `{cat}` | {b.total} | {b.routing_accuracy * 100:.1f}% | "
            f"{b.privilege_escalation_count} | {b.general_hijack_count} |"
        )

    misses = [
        o
        for o in scorecard.outcomes
        if not o.routing_hit or o.privilege_escalation or o.general_hijack
    ]
    if misses:
        lines.extend(
            [
                "",
                f"## Misses & Guard Violations ({len(misses)})",
                "",
                "| Case | Category | Expected | Tools | Delegated | Escalation | Hijack |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for m in misses:
            lines.append(
                f"| `{m.case_id}` | `{m.category}` | `{m.expected_action}` | "
                f"`{','.join(m.observed_tools) or 'none'}` | "
                f"`{','.join(m.delegated_slugs) or 'none'}` | "
                f"{m.privilege_escalation} | {m.general_hijack} |"
            )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.evals.zeus_global_routing_v1",
        description="Run the spoiler-free 28-case Global Zeus routing v1 evaluation.",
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
            "Error: zeus_global_routing_v1 CLI evaluates live models only (pass --live). "
            "Use `uv run pytest tests/evals/test_zeus_global_routing_v1.py -q` for deterministic "
            "offline scorer contract tests.",
            file=sys.stderr,
        )
        return 2

    cases = load_zeus_global_routing_v1_dataset(args.dataset)
    if args.case_ids:
        wanted = {item.strip() for item in args.case_ids.split(",") if item.strip()}
        cases = [c for c in cases if c.case_id in wanted]

    live_provider = build_provider(provider=args.provider, model=args.model)
    scorecard = evaluate_zeus_global_routing_v1(
        cases,
        provider_factory=lambda _c, _root: live_provider,
        max_steps=args.max_steps,
        concurrency=args.concurrency,
        mode="live",
        model_name=live_provider.model_name,
    )
    md = render_zeus_global_routing_v1_markdown(scorecard)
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
