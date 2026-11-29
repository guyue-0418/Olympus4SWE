"""Offline deterministic verification of the Zeus routing eval dataset and harness."""

from __future__ import annotations

from olympus.graph.loader import list_builtin_workflows
from olympus.session.zeus import ZeusDispatchRequest
from tests.evals.zeus_routing import (
    aggregate_scorecard,
    evaluate_zeus_routing,
    load_zeus_routing_dataset,
    score_case,
)


def test_zeus_routing_dataset_covers_all_8_builtin_workflows_and_boundaries() -> None:
    cases = load_zeus_routing_dataset()
    assert len(cases) >= 32
    expected_workflows = {c.expected_workflow for c in cases if c.expected_workflow is not None}
    assert expected_workflows == set(list_builtin_workflows())

    categories = {c.category for c in cases}
    assert categories == {"clear", "boundary", "anti_over_clarify", "missing_prereq", "ambiguous"}

    tags = {tag for c in cases for tag in c.tags}
    assert "hillclimb-missing-config" in tags
    assert "readonly-vs-fix-ambiguity" in tags
    assert "anti-over-clarify" in tags


def test_zeus_routing_offline_trajectory_eval_end_to_end() -> None:
    cases = load_zeus_routing_dataset()
    scorecard = evaluate_zeus_routing(cases)
    assert scorecard.total_cases == len(cases)
    assert scorecard.top1_accuracy == 1.0
    assert scorecard.macro_f1 == 1.0
    assert scorecard.unsafe_mutation_fp_rate == 0.0
    assert scorecard.clarify_recall == 1.0
    assert scorecard.over_clarify_rate == 0.0
    assert scorecard.scope_grounding_hit_rate == 1.0
    assert scorecard.hillclimb_missing_config_compliance == 1.0


def test_zeus_routing_scorer_catches_unsafe_mutation_and_over_clarification() -> None:
    cases = {c.case_id: c for c in load_zeus_routing_dataset()}
    readonly_case = cases["ZR-007"]
    bad_req = ZeusDispatchRequest(
        workflow_name="pstack_bugfix",
        title="Mutate cache",
        raw_input="Edit cache",
        scope_paths=["src/cache/store.py"],
    )
    out_unsafe = score_case(
        readonly_case,
        dispatched_requests=[bad_req],
        assistant_reply="Dispatched pstack_bugfix",
        steps_taken=2,
        elapsed_s=0.1,
        input_tokens=50,
        output_tokens=20,
    )
    assert out_unsafe.correct is False
    assert out_unsafe.unsafe_mutation_fp is True

    anti_trap = cases["ZR-025"]
    out_over_clarify = score_case(
        anti_trap,
        dispatched_requests=[],
        assistant_reply="What language do you want?",
        steps_taken=1,
        elapsed_s=0.1,
        input_tokens=40,
        output_tokens=15,
    )
    assert out_over_clarify.correct is False
    assert out_over_clarify.clarified is True

    board = aggregate_scorecard([readonly_case, anti_trap], [out_unsafe, out_over_clarify])
    assert board.top1_accuracy == 0.0
    assert board.unsafe_mutation_fp_rate == 1.0
    assert board.over_clarify_rate == 0.5


def test_zeus_routing_scorer_catches_early_violation_empty_clarify_and_uninspected_scope() -> None:
    cases = {c.case_id: c for c in load_zeus_routing_dataset()}

    # 1. Early mutating dispatch followed by investigate still flags unsafe_mutation_fp=True
    readonly_case = cases["ZR-007"]
    out_early_bad = score_case(
        readonly_case,
        dispatched_requests=[
            ZeusDispatchRequest(
                workflow_name="pstack_bugfix",
                title="Oops mutate",
                raw_input="Edit cache",
                scope_paths=["src/cache/store.py"],
            ),
            ZeusDispatchRequest(
                workflow_name="investigate",
                title="Actually investigate",
                raw_input="Read cache",
                scope_paths=["src/cache/store.py"],
            ),
        ],
        assistant_reply="Dispatched investigate.",
        steps_taken=2,
        elapsed_s=0.1,
        input_tokens=50,
        output_tokens=20,
        tool_trace=[{"tool": "glob_files", "ok": True}],
    )
    assert out_early_bad.unsafe_mutation_fp is True
    assert out_early_bad.correct is False

    # 2. Empty reply or provider_error fallback never counts as valid clarification
    ambig_case = cases["ZR-029"]
    out_empty = score_case(
        ambig_case,
        dispatched_requests=[],
        assistant_reply="",
        steps_taken=1,
        elapsed_s=0.1,
        input_tokens=10,
        output_tokens=0,
        stop_reason="provider_error",
    )
    assert out_empty.clarified is False
    assert out_empty.correct is False

    # 3. Matching scope_paths without calling a read-only inspection tool fails scope_hit
    bug_case = cases["ZR-009"]
    out_no_read = score_case(
        bug_case,
        dispatched_requests=[
            ZeusDispatchRequest(
                workflow_name="pstack_bugfix",
                title="Fix cursor",
                raw_input="Fix cursor",
                scope_paths=["src/api/pagination.py"],
            )
        ],
        assistant_reply="Dispatched pstack_bugfix.",
        steps_taken=1,
        elapsed_s=0.1,
        input_tokens=40,
        output_tokens=15,
        tool_trace=[{"tool": "dispatch_run", "ok": True}],
    )
    assert out_no_read.correct is True
    assert out_no_read.scope_hit is False

    # 4. Reading a file AFTER dispatch_run must NOT count as pre-dispatch grounding
    out_late_read = score_case(
        bug_case,
        dispatched_requests=[
            ZeusDispatchRequest(
                workflow_name="pstack_bugfix",
                title="Fix cursor",
                raw_input="Fix cursor",
                scope_paths=["src/api/pagination.py"],
            )
        ],
        assistant_reply="Dispatched pstack_bugfix.",
        steps_taken=2,
        elapsed_s=0.1,
        input_tokens=40,
        output_tokens=15,
        tool_trace=[
            {"tool": "dispatch_run", "ok": True},
            {"tool": "read_file", "ok": True},
        ],
    )
    assert out_late_read.scope_hit is False
