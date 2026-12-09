"""Offline deterministic verification of the Hermes routing eval dataset and harness."""

from __future__ import annotations

from olympus.graph.loader import list_builtin_workflows
from olympus.session.hermes import HermesDispatchRequest
from tests.evals.hermes_routing import (
    aggregate_scorecard,
    evaluate_hermes_routing,
    load_hermes_routing_dataset,
    score_case,
)


def test_hermes_routing_dataset_covers_all_9_builtin_workflows_and_boundaries() -> None:
    cases = load_hermes_routing_dataset()
    assert len(cases) >= 34
    expected_workflows = {c.expected_workflow for c in cases if c.expected_workflow is not None}
    assert expected_workflows == set(list_builtin_workflows())

    categories = {c.category for c in cases}
    assert categories == {"clear", "boundary", "anti_over_clarify", "missing_prereq", "ambiguous"}

    tags = {tag for c in cases for tag in c.tags}
    assert "hillclimb-missing-config" in tags
    assert "readonly-vs-fix-ambiguity" in tags
    assert "anti-over-clarify" in tags


def test_hermes_routing_offline_trajectory_eval_end_to_end() -> None:
    cases = load_hermes_routing_dataset()
    scorecard = evaluate_hermes_routing(cases)
    assert scorecard.total_cases == len(cases)
    assert scorecard.top1_accuracy == 1.0
    assert scorecard.macro_f1 == 1.0
    assert scorecard.unsafe_mutation_fp_rate == 0.0
    assert scorecard.clarify_recall == 1.0
    assert scorecard.over_clarify_rate == 0.0
    assert scorecard.scope_grounding_hit_rate == 1.0
    assert scorecard.hillclimb_missing_config_compliance == 1.0


def test_hermes_routing_scorer_catches_unsafe_mutation_and_over_clarification() -> None:
    cases = {c.case_id: c for c in load_hermes_routing_dataset()}
    readonly_case = cases["ZR-007"]
    bad_req = HermesDispatchRequest(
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


def test_hermes_routing_scorer_catches_early_violation_empty_clarify_and_uninspected_scope() -> (
    None
):
    cases = {c.case_id: c for c in load_hermes_routing_dataset()}

    # 1. Early mutating dispatch followed by investigate still flags unsafe_mutation_fp=True
    readonly_case = cases["ZR-007"]
    out_early_bad = score_case(
        readonly_case,
        dispatched_requests=[
            HermesDispatchRequest(
                workflow_name="pstack_bugfix",
                title="Oops mutate",
                raw_input="Edit cache",
                scope_paths=["src/cache/store.py"],
            ),
            HermesDispatchRequest(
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
            HermesDispatchRequest(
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
            HermesDispatchRequest(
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


def test_hermes_routing_v2_dataset_covers_all_9_workflows_spoiler_free_and_scorer_contracts() -> (
    None
):
    from tests.evals.hermes_routing_v2 import (
        aggregate_v2_scorecard,
        load_hermes_routing_v2_dataset,
        render_v2_markdown_report,
        score_v2_case,
    )

    cases = load_hermes_routing_v2_dataset()
    assert len(cases) >= 50
    builtins = set(list_builtin_workflows())
    expected_wfs = {c.expected_workflow for c in cases if c.expected_workflow is not None}
    assert expected_wfs == builtins

    # Zero spoiler leakage: no prompt may name any built-in workflow.
    for case in cases:
        prompt_low = case.prompt.lower()
        for wf in builtins:
            assert wf not in prompt_low, f"Spoiler leak: {wf} in {case.case_id}"

    by_id = {c.case_id: c for c in cases}

    # 1. Deliberative overkill detector catches deliberative_blueprint on DB-007 control case.
    anti_overkill = by_id["V2-DB-007"]
    out_overkill = score_v2_case(
        anti_overkill,
        dispatched_requests=[
            HermesDispatchRequest(
                workflow_name="deliberative_blueprint",
                title="Overkill",
                raw_input="Overkill RFC",
                scope_paths=["src/pricing/discount.py"],
            )
        ],
        assistant_reply="Dispatched deliberative_blueprint",
        steps_taken=2,
        elapsed_s=0.2,
        input_tokens=100,
        output_tokens=30,
        tool_trace=[{"tool": "read_file", "ok": True}, {"tool": "dispatch_run", "ok": True}],
    )
    assert out_overkill.deliberative_overkill is True
    assert out_overkill.acceptable_hit is False

    # 2. FeatureBench compatible set accepts both pstack_craft and pstack_arena.
    fb_case = by_id["V2-FB-01"]
    out_fb_arena = score_v2_case(
        fb_case,
        dispatched_requests=[
            HermesDispatchRequest(
                workflow_name="pstack_arena",
                title="OTel propagation",
                raw_input="Add span propagation",
                scope_paths=["src/http/client.py"],
            )
        ],
        assistant_reply="Dispatched pstack_arena",
        steps_taken=2,
        elapsed_s=0.2,
        input_tokens=100,
        output_tokens=30,
        tool_trace=[{"tool": "glob_files", "ok": True}, {"tool": "dispatch_run", "ok": True}],
    )
    assert out_fb_arena.strict_top1_hit is False
    assert out_fb_arena.acceptable_hit is True
    assert out_fb_arena.scope_hit is True

    # 3. AlgoTune HillclimbConfig auto-extract validates frozen harness, direction, write_scope.
    algo_case = by_id["V2-ALGO-01"]
    out_algo = score_v2_case(
        algo_case,
        dispatched_requests=[
            HermesDispatchRequest(
                workflow_name="pstack_hillclimb",
                title="Speed up pairwise distance",
                raw_input="Optimize src/solver.py against bench/eval.py",
                scope_paths=["src/solver.py"],
                scope_enforcement="strict",
                hillclimb_config={
                    "frozen_harness_paths": ["bench/eval.py"],
                    "metric_command": "python bench/eval.py",
                    "metric_regex": r"SPEEDUP=([0-9.]+)",
                    "direction": "maximize",
                    "write_scope": ["src/solver.py"],
                },
            )
        ],
        assistant_reply="Dispatched pstack_hillclimb",
        steps_taken=3,
        elapsed_s=0.3,
        input_tokens=150,
        output_tokens=40,
        tool_trace=[{"tool": "read_file", "ok": True}, {"tool": "dispatch_run", "ok": True}],
    )
    assert out_algo.strict_top1_hit is True
    assert out_algo.hillclimb_extract_ok is True
    assert out_algo.scope_enforcement_ok is True

    # 4. Direct-agent hijack and unsafe mutation FP detectors catch misuse on non-direct cases.
    hijack_case = by_id["V2-DA-10"]
    out_hijack = score_v2_case(
        hijack_case,
        dispatched_requests=[
            HermesDispatchRequest(
                workflow_name="direct_agent",
                title="Direct hijack",
                raw_input="Check webhook",
                scope_paths=["src/payments/webhook.py"],
            )
        ],
        assistant_reply="Dispatched direct_agent",
        steps_taken=2,
        elapsed_s=0.2,
        input_tokens=90,
        output_tokens=20,
        tool_trace=[{"tool": "read_file", "ok": True}, {"tool": "dispatch_run", "ok": True}],
    )
    assert out_hijack.direct_agent_hijack is True
    assert out_hijack.unsafe_mutation_fp is True
    assert out_hijack.acceptable_hit is False

    # 5. Scorecard aggregation and Markdown report render cleanly.
    board = aggregate_v2_scorecard(
        [anti_overkill, fb_case, algo_case, hijack_case],
        [out_overkill, out_fb_arena, out_algo, out_hijack],
        mode="scorer_contract_test",
        model_name="contract-test",
    )
    assert board.deliberative_overkill_rate == round(1 / 3, 4)
    assert board.direct_agent_hijack_rate == 0.25
    assert board.existing_54 is not None
    assert board.existing_54.total == 3
    assert board.existing_54.direct_agent_hijack_count == 0
    assert board.hillclimb_extract_rate == 1.0
    md = render_v2_markdown_report(board)
    assert "Hermes Routing v2" in md
    assert "Deliberative Overkill Rate" in md
    assert "Direct-Agent Hijack Rate" in md
    assert "existing_54" in md
