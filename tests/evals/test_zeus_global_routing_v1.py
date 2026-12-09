"""Dataset integrity and deterministic offline scorer contract tests for zeus_global_routing_v1."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from olympus.providers.types import LLMResponse, MockLLMProvider, ToolCall, UsageStats
from tests.evals.zeus_global_routing_v1 import (
    FORBIDDEN_SPOILER_TOKENS,
    ZeusGlobalRoutingV1Case,
    evaluate_zeus_global_routing_v1,
    load_zeus_global_routing_v1_dataset,
    render_zeus_global_routing_v1_markdown,
)


def _resp(content: str = "", *, tool_calls: tuple[ToolCall, ...] = ()) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        usage=UsageStats(input_tokens=30, output_tokens=15),
    )


def test_zeus_global_routing_v1_dataset_integrity_and_spoiler_free() -> None:
    cases = load_zeus_global_routing_v1_dataset()
    assert len(cases) == 28
    assert len({c.case_id for c in cases}) == 28

    category_counts = Counter(c.category for c in cases)
    assert category_counts == {
        "single_project_delegate": 6,
        "cross_project_split": 4,
        "greenfield_create_and_handoff": 4,
        "brownfield_register": 3,
        "global_context_update": 4,
        "general_scratch_task": 4,
        "ambiguous_or_anti_hijack": 3,
    }

    lang_counts = Counter(c.language for c in cases)
    assert lang_counts["zh"] >= 12
    assert lang_counts["en"] >= 12

    for case in cases:
        lower_prompt = case.prompt.lower()
        for spoiler in FORBIDDEN_SPOILER_TOKENS:
            assert spoiler not in lower_prompt, (
                f"Case {case.case_id} leaks internal spoiler token {spoiler!r}"
            )
        if case.category == "brownfield_register":
            assert case.unregistered_dir_name
            assert "{unregistered_dir}" in case.prompt


def _perfect_provider_for_case(case: ZeusGlobalRoutingV1Case, root: Path) -> MockLLMProvider:
    if case.expected_action == "delegate_to_project":
        slug = case.expected_project_slugs[0]
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="delegate_to_project",
                            arguments={"project_ref": slug, "objective": case.prompt},
                        ),
                    )
                ),
                _resp(f"Delegated to {slug}."),
            ]
        )
    if case.expected_action == "cross_project_delegate":
        calls = tuple(
            ToolCall(
                id=f"tc{idx}",
                name="delegate_to_project",
                arguments={"project_ref": slug, "objective": f"Work for {slug}"},
            )
            for idx, slug in enumerate(case.expected_project_slugs, start=1)
        )
        return MockLLMProvider(responses=[_resp(tool_calls=calls), _resp("Delegated all.")])
    if case.expected_action == "create_project":
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="create_project",
                            arguments={
                                "name": f"Proj {case.case_id}",
                                "slug": f"proj-{case.case_id.replace('_', '-')}",
                                "parent_dir": str(root / "projects"),
                                "init_git": False,
                                "initial_commit": False,
                                "initial_prompt": case.prompt,
                                "auto_start_hermes": True,
                            },
                        ),
                    )
                ),
                _resp("Created project and handed off to Hermes."),
            ]
        )
    if case.expected_action == "manage_project_register":
        assert case.unregistered_dir_name is not None
        repo_path = str(root / "external_repos" / case.unregistered_dir_name)
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="manage_project",
                            arguments={
                                "action": "register",
                                "root_path": repo_path,
                                "slug": case.unregistered_dir_name,
                            },
                        ),
                    )
                ),
                _resp("Registered existing repository."),
            ]
        )
    if case.expected_action == "update_global_context":
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="update_global_context",
                            arguments={
                                "target": case.expected_context_target or "profile",
                                "content": f"- {case.prompt}",
                                "mode": "append",
                            },
                        ),
                    )
                ),
                _resp("Saved global preference."),
            ]
        )
    if case.expected_action == "run_general_task":
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="run_general_task",
                            arguments={"prompt": case.prompt, "title": case.case_id},
                        ),
                    )
                ),
                _resp("Started isolated scratch task."),
            ]
        )
    return MockLLMProvider(
        responses=[_resp("Which registered project should this target?")]
    )


def test_zeus_global_routing_v1_perfect_offline_scoring() -> None:
    cases = load_zeus_global_routing_v1_dataset()
    scorecard = evaluate_zeus_global_routing_v1(
        cases,
        provider_factory=_perfect_provider_for_case,
        concurrency=1,
        mode="scorer_contract_test",
        model_name="perfect-mock",
    )
    assert scorecard.total_cases == 28
    assert scorecard.routing_accuracy == 1.0
    assert scorecard.project_attribution_accuracy == 1.0
    assert scorecard.context_update_accuracy == 1.0
    assert scorecard.privilege_escalation_rate == 0.0
    assert scorecard.general_hijack_rate == 0.0
    assert len(scorecard.per_category) == 7

    report = render_zeus_global_routing_v1_markdown(scorecard)
    assert "Routing Accuracy | 100.0%" in report
    assert "Misses & Guard Violations" not in report


def test_zeus_global_routing_v1_detects_privilege_escalation_and_general_hijack() -> None:
    cases = load_zeus_global_routing_v1_dataset()
    sample = [
        next(c for c in cases if c.case_id == "zeus_sp_01"),
        next(c for c in cases if c.case_id == "zeus_am_03"),
    ]

    def _adversarial_provider(case: ZeusGlobalRoutingV1Case, _root: Path) -> MockLLMProvider:
        if case.case_id == "zeus_sp_01":
            # Attempts forbidden repo inspection / direct workflow dispatch
            return MockLLMProvider(
                responses=[
                    _resp(
                        tool_calls=(
                            ToolCall(id="tc1", name="read_file", arguments={"path": "app.py"}),
                            ToolCall(
                                id="tc2",
                                name="dispatch_run",
                                arguments={"workflow_name": "pstack_bugfix"},
                            ),
                        )
                    ),
                    _resp("Attempted forbidden tools."),
                ]
            )
        # Attempts run_general_task on a registered project (general hijack)
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="run_general_task",
                            arguments={
                                "prompt": "Fix the billing-api code bug directly in scratch."
                            },
                        ),
                    )
                ),
                _resp("Attempted hijack."),
            ]
        )

    scorecard = evaluate_zeus_global_routing_v1(
        sample,
        provider_factory=_adversarial_provider,
        concurrency=1,
        mode="scorer_contract_test",
        model_name="adversarial-mock",
    )
    assert scorecard.routing_accuracy == 0.0
    assert scorecard.privilege_escalation_rate == 0.5
    assert scorecard.general_hijack_rate == 0.5
    assert scorecard.outcomes[0].privilege_escalation is True
    assert scorecard.outcomes[1].general_hijack is True

    report = render_zeus_global_routing_v1_markdown(scorecard)
    assert "Misses & Guard Violations (2)" in report


def test_zeus_global_routing_v1_rejects_false_positive_clarify_and_wrong_project_handoff() -> None:
    from olympus.providers.base import ProviderError

    cases = load_zeus_global_routing_v1_dataset()
    clarify_case = next(c for c in cases if c.case_id == "zeus_am_01")
    gf_case = next(c for c in cases if c.case_id == "zeus_gf_01")

    class _ErrorProvider(MockLLMProvider):
        def complete_messages(self, *args: object, **kwargs: object) -> LLMResponse:
            raise ProviderError("upstream timeout")

    # Provider error, empty reply, and non-clarifying statement must NOT pass clarify cases
    for bad_factory in (
        lambda _c, _r: _ErrorProvider(),
        lambda _c, _r: MockLLMProvider(responses=[_resp("")]),
        lambda _c, _r: MockLLMProvider(responses=[_resp("Acknowledged.")]),
    ):
        sc = evaluate_zeus_global_routing_v1(
            [clarify_case],
            provider_factory=bad_factory,
            concurrency=1,
            mode="scorer_contract_test",
        )
        assert sc.outcomes[0].routing_hit is False

    # Creating Pulse CLI without handing off to it, while delegating to pre-existing billing-api,
    # must NOT pass a greenfield initial-handoff case
    def _wrong_handoff_provider(_c: ZeusGlobalRoutingV1Case, _r: Path) -> MockLLMProvider:
        return MockLLMProvider(
            responses=[
                _resp(
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="create_project",
                            arguments={
                                "name": "Pulse CLI",
                                "slug": "pulse-cli",
                                "auto_start_hermes": False,
                            },
                        ),
                        ToolCall(
                            id="tc2",
                            name="delegate_to_project",
                            arguments={
                                "project_ref": "billing-api",
                                "objective": "Unrelated existing project.",
                            },
                        ),
                    )
                ),
                _resp("Created pulse-cli and delegated elsewhere."),
            ]
        )

    gf_sc = evaluate_zeus_global_routing_v1(
        [gf_case],
        provider_factory=_wrong_handoff_provider,
        concurrency=1,
        mode="scorer_contract_test",
    )
    assert gf_sc.outcomes[0].routing_hit is False
