"""Strong-typed domain contracts for Stage 1 (Align), Stage 2 (Orchestrate), and audit state."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Any, ClassVar, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic.json_schema import SkipJsonSchema

from olympus.core.fingerprint import content_hash


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:12]}"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FingerprintedModel(StrictModel):
    """Base model whose content_hash stays consistent across validation and model_copy."""

    content_hash: str = ""

    def _hash_payload(self) -> dict[str, Any]:
        raise NotImplementedError

    def _refresh_hash(self) -> Self:
        object.__setattr__(self, "content_hash", content_hash(self._hash_payload()))
        return self

    @model_validator(mode="after")
    def _compute_hash_after_validate(self) -> Self:
        return self._refresh_hash()

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        return copied._refresh_hash()


class SpecStatus(StrEnum):
    DRAFT = "draft"
    AWAITING_HUMAN = "awaiting_human"
    CONFIRMED = "confirmed"
    SUPERSEDED = "superseded"


class CritiquePerspective(StrEnum):
    PRODUCT = "product"
    ENGINEERING = "engineering"
    QA = "qa"


class CritiqueSeverity(StrEnum):
    BLOCKING = "blocking"
    WARNING = "warning"


class DeliverableKind(StrEnum):
    WEB_APP = "web_app"
    REST_API = "rest_api"
    CLI = "cli"
    LIBRARY = "library"
    DESKTOP = "desktop"
    MULTI_SURFACE = "multi_surface"


class EarsPattern(StrEnum):
    UBIQUITOUS = "ubiquitous"
    EVENT_DRIVEN = "event_driven"
    STATE_DRIVEN = "state_driven"
    UNWANTED_BEHAVIOR = "unwanted_behavior"
    OPTIONAL_FEATURE = "optional_feature"


class AcceptanceCriterion(StrictModel):
    """One EARS-pattern acceptance criterion with a deterministic rendering."""

    id: str = Field(min_length=1)
    pattern: EarsPattern
    condition: str = ""
    outcome: str = Field(min_length=1)

    @model_validator(mode="after")
    def _require_condition_for_conditional_patterns(self) -> AcceptanceCriterion:
        if self.pattern != EarsPattern.UBIQUITOUS and not self.condition.strip():
            raise ValueError(f"EARS pattern '{self.pattern.value}' requires a non-empty condition")
        return self

    def to_ears_text(self) -> str:
        outcome = self.outcome.strip()
        condition = self.condition.strip()
        if self.pattern == EarsPattern.UBIQUITOUS:
            return f"THE SYSTEM SHALL {outcome}"
        if self.pattern == EarsPattern.EVENT_DRIVEN:
            return f"WHEN {condition} THE SYSTEM SHALL {outcome}"
        if self.pattern == EarsPattern.STATE_DRIVEN:
            return f"WHILE {condition} THE SYSTEM SHALL {outcome}"
        if self.pattern == EarsPattern.UNWANTED_BEHAVIOR:
            return f"IF {condition} THEN THE SYSTEM SHALL {outcome}"
        return f"WHERE {condition} THE SYSTEM SHALL {outcome}"


class RequirementItem(StrictModel):
    id: str
    description: str
    # Always a list[str] so existing scorers/projection keep iterating plain strings.
    acceptance_criteria: list[str] = Field(default_factory=list)
    source_ref: str | None = None
    actor: str | None = None
    ears_criteria: list[AcceptanceCriterion] = Field(default_factory=list)

    @model_validator(mode="after")
    def _materialize_ears_text(self) -> RequirementItem:
        if self.ears_criteria and not self.acceptance_criteria:
            self.acceptance_criteria = [c.to_ears_text() for c in self.ears_criteria]
        if not self.acceptance_criteria:
            raise ValueError(
                f"RequirementItem {self.id} requires at least one acceptance criterion "
                "(acceptance_criteria or ears_criteria)"
            )
        return self


class AmbiguityItem(StrictModel):
    id: str
    question: str
    impact: str
    options: list[str] = Field(default_factory=list)
    default_assumption: str | None = None
    blocking: bool = True
    answer: str | None = None


class CritiqueNote(StrictModel):
    id: str
    perspective: CritiquePerspective
    severity: CritiqueSeverity
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    resolved: bool = False
    resolution_note: str | None = None


def _is_none_val(value: object) -> bool:
    return value is None


ChallengeKind = Literal["fact_verification", "risk"]
DissentDisposition = Literal["adopt", "accept_risk", "defer_out_of_scope"]

_EVIDENCE_REF_RE = re.compile(r"^(?P<path>[^\s:]+):(?P<start>[1-9]\d*)(?:-(?P<end>[1-9]\d*))?$")
_NOTE_WORD_RE = re.compile(r"[a-z0-9_]{2,}|[\u3400-\u9fff]{2,}")
_SEVERITY_RANK = {CritiqueSeverity.WARNING: 1, CritiqueSeverity.BLOCKING: 2}


def _normalize_repo_item(raw: str) -> str:
    return re.sub(r"^(?:\./)+", "", raw.strip().replace("\\", "/")).strip("/")


def _check_evidence_refs(refs: Sequence[str]) -> None:
    for ref in refs:
        match = _EVIDENCE_REF_RE.match(ref.strip())
        if match is None:
            raise ValueError(f"evidence ref must be workspace-relative 'path:line', got {ref!r}")
        _normalize_repo_relative_path(match.group("path"), field_name="evidence_refs")
        if match.group("end") and int(match.group("end")) < int(match.group("start")):
            raise ValueError(f"evidence ref line range is inverted: {ref!r}")


class _RouteBase(StrictModel):
    option_id: str = Field(min_length=1)
    target_paths: list[str] = Field(min_length=1)
    key_seams: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    invalidated: bool = False
    invalidated_reason: str | None = None

    @model_validator(mode="after")
    def _check_route(self) -> Self:
        if any(not path.strip() for path in self.target_paths):
            raise ValueError(f"{self.option_id} has an empty target path")
        if self.invalidated and not (self.invalidated_reason or "").strip():
            raise ValueError(f"invalidated route {self.option_id} must state a reason")
        return self


class RepoContextBrief(StrictModel):
    summary: str = Field(min_length=1)
    relevant_paths: list[str] = Field(default_factory=list)
    key_seams: list[str] = Field(default_factory=list)
    existing_constraints: list[str] = Field(default_factory=list)


class RouteOption(_RouteBase):
    constraint_axis: Literal["minimal_diff", "clean_seam", "failure_first", "custom"]
    custom_constraint: str | None = None
    summary: str = Field(min_length=1)
    estimated_blast_radius: Literal["small", "medium", "large"] = "medium"
    revision_index: int = Field(default=0, ge=0)
    near_duplicate_warning: str | None = None


class ChallengeItem(StrictModel):
    challenge_id: str = Field(min_length=1)
    target_option_id: str = Field(min_length=1)
    kind: ChallengeKind
    severity: CritiqueSeverity = CritiqueSeverity.WARNING
    summary: str = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)
    affected_premise: str | None = None
    resolved: bool = False
    disposition: DissentDisposition | None = None
    resolution_note: str | None = None

    @property
    def fact_verified(self) -> bool:
        return self.kind == "fact_verification" and bool(self.evidence_refs)

    @model_validator(mode="after")
    def _validate_challenge_evidence(self) -> ChallengeItem:
        if self.kind == "fact_verification" and not self.evidence_refs:
            raise ValueError(f"ChallengeItem {self.challenge_id} requires evidence_refs")
        if self.kind == "risk" and not (self.affected_premise or "").strip():
            raise ValueError(f"ChallengeItem {self.challenge_id} requires affected_premise")
        _check_evidence_refs(self.evidence_refs)
        return self


class DivergencePoint(StrictModel):
    divergence_id: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    option_ids: list[str] = Field(min_length=2)
    statement: str = Field(min_length=1)

    @model_validator(mode="after")
    def _require_distinct_options(self) -> DivergencePoint:
        if len({oid.strip() for oid in self.option_ids if oid.strip()}) < 2:
            raise ValueError(f"DivergencePoint {self.divergence_id} requires >= 2 distinct options")
        return self


class DeliberationReview(StrictModel):
    challenges: list[ChallengeItem] = Field(default_factory=list)
    divergences: list[DivergencePoint] = Field(default_factory=list)


class ChallengeResponse(StrictModel):
    challenge_id: str = Field(min_length=1)
    decision: Literal["revised", "accepted_tradeoff"]
    diff_summary: str = ""
    claimed_tradeoff: str = ""

    @model_validator(mode="after")
    def _require_structured_answer(self) -> ChallengeResponse:
        if self.decision == "revised" and not self.diff_summary.strip():
            raise ValueError(f"response to {self.challenge_id} requires diff_summary")
        if self.decision == "accepted_tradeoff" and not self.claimed_tradeoff.strip():
            raise ValueError(f"response to {self.challenge_id} requires claimed_tradeoff")
        return self


class OptionRevision(_RouteBase):
    revision_index: int = Field(default=1, ge=1)
    summary: str = ""
    responses: list[ChallengeResponse] = Field(default_factory=list)


class DissentDispositionRecord(StrictModel):
    challenge_id: str = Field(min_length=1)
    disposition: DissentDisposition
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DirectionDecision(FingerprintedModel):
    decision_id: str = Field(default_factory=lambda: new_id("dec"))
    spec_hash: str = Field(min_length=1)
    selected_option_id: str = Field(min_length=1)
    absorbed_points: list[str] = Field(default_factory=list)
    instructions: str = ""
    dissent_dispositions: list[DissentDispositionRecord] = Field(default_factory=list)

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(exclude={"content_hash"}, mode="python")


class DeliberationChoice(StrictModel):
    choice_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    why_it_matters: str = ""
    recommended_default: str | None = None
    blocking: bool = True


class CodeConflictItem(StrictModel):
    conflict_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)
    blocking: bool = False

    @model_validator(mode="after")
    def _check_evidence(self) -> CodeConflictItem:
        _check_evidence_refs(self.evidence_refs)
        return self


class DeliberationSummary(StrictModel):
    stage: Literal["align_deliberation", "design_deliberation", "design_spec"]
    choices: list[DeliberationChoice] = Field(default_factory=list)
    code_conflicts: list[CodeConflictItem] = Field(default_factory=list)
    blocking_notes: list[CritiqueNote] = Field(default_factory=list)
    merged_notes: list[CritiqueNote] = Field(default_factory=list)
    suppressed_duplicates: int = Field(default=0, ge=0)

    @property
    def unresolved_blocking_ids(self) -> list[str]:
        note_ids = [note.id for note in self.blocking_notes if not note.resolved]
        conflict_ids = [
            conflict.conflict_id
            for conflict in self.code_conflicts
            if conflict.blocking and conflict.conflict_id not in note_ids
        ]
        return [*note_ids, *conflict_ids]

    @property
    def has_open_items(self) -> bool:
        return bool(
            self.choices
            or self.code_conflicts
            or any(not note.resolved for note in self.merged_notes)
        )


def _text_shingles(text: str) -> set[str]:
    shingles: set[str] = set()
    for token in _NOTE_WORD_RE.findall(" ".join(text.lower().split())):
        is_cjk = "\u3400" <= token[0] <= "\u9fff" and len(token) > 2
        if is_cjk:
            shingles.update(token[idx : idx + 2] for idx in range(len(token) - 1))
        else:
            shingles.add(token)
    return shingles


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def norm_alnum(text: str) -> str:
    """Normalize text to lowercase alphanumeric/space tokens for deterministic deduplication."""
    return " ".join("".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).split())


def merge_critique_notes(
    notes: Sequence[CritiqueNote], *, similarity_threshold: float = 0.65
) -> tuple[list[CritiqueNote], int]:
    merged: list[CritiqueNote] = []
    shingles: list[set[str]] = []
    suppressed = 0
    for note in notes:
        current_shingles = _text_shingles(note.summary)
        normalized = norm_alnum(note.summary)
        note_refs = set(note.evidence_refs)
        hit = next(
            (
                idx
                for idx, existing in enumerate(merged)
                if (normalized and normalized == norm_alnum(existing.summary))
                or (sim := _jaccard(current_shingles, shingles[idx])) >= similarity_threshold
                or (bool(note_refs & set(existing.evidence_refs)) and sim >= 0.35)
            ),
            None,
        )
        if hit is None:
            merged.append(note)
            shingles.append(current_shingles)
            continue
        suppressed += 1
        existing = merged[hit]
        merged_refs = list(dict.fromkeys([*existing.evidence_refs, *note.evidence_refs]))
        merged[hit] = existing.model_copy(
            update={
                "evidence_refs": merged_refs,
                "severity": max(
                    existing.severity, note.severity, key=lambda item: _SEVERITY_RANK[item]
                ),
            }
        )
        shingles[hit] |= current_shingles
    return merged, suppressed


def detect_near_duplicate_routes(
    options: Sequence[RouteOption], *, overlap_threshold: float = 0.75
) -> list[tuple[str, str]]:
    normed = [
        (
            opt.option_id,
            {path for raw in opt.target_paths if (path := _normalize_repo_item(raw))},
            {seam for raw in opt.key_seams if (seam := _normalize_repo_item(raw))},
        )
        for opt in options
    ]
    pairs: list[tuple[str, str]] = []
    for idx, (left_id, left_paths, left_seams) in enumerate(normed):
        for right_id, right_paths, right_seams in normed[idx + 1 :]:
            seam_sim = (
                1.0 if (not left_seams and not right_seams) else _jaccard(left_seams, right_seams)
            )
            path_sim = _jaccard(left_paths, right_paths)
            if left_id != right_id and min(path_sim, seam_sim) >= overlap_threshold:
                pairs.append((left_id, right_id))
    return pairs


def _route_structural_signature(
    route: _RouteBase,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    return (
        frozenset(p for raw in route.target_paths if (p := _normalize_repo_item(raw))),
        frozenset(s for raw in route.key_seams if (s := _normalize_repo_item(raw))),
        frozenset(a.strip() for a in route.assumptions if a.strip()),
    )


def validate_revision_answers(
    revision: OptionRevision,
    challenges: Sequence[ChallengeItem],
    *,
    previous: RouteOption | OptionRevision | None = None,
) -> list[str]:
    owned = {c.challenge_id for c in challenges if c.target_option_id == revision.option_id}
    answered = [resp.challenge_id for resp in revision.responses]
    missing_ids = () if revision.invalidated else sorted(owned - set(answered))
    errors = [
        f"{label}: {', '.join(ids)}"
        for label, ids in (
            ("unanswered challenges", missing_ids),
            ("duplicated responses", sorted({cid for cid in answered if answered.count(cid) > 1})),
            ("responses target unknown challenges", sorted(set(answered) - owned)),
        )
        if ids
    ]
    if (
        previous is not None
        and not revision.invalidated
        and any(resp.decision == "revised" for resp in revision.responses)
        and _route_structural_signature(previous) == _route_structural_signature(revision)
    ):
        errors.append("revision claims 'revised' without structural changes")
    return errors


def pending_blocking_challenge_ids(challenges: Sequence[ChallengeItem]) -> list[str]:
    return [
        challenge.challenge_id
        for challenge in challenges
        if (
            challenge.severity == CritiqueSeverity.BLOCKING
            and challenge.disposition is None
            and not challenge.resolved
        )
    ]


def unresolved_fact_challenge_ids(challenges: Sequence[ChallengeItem]) -> list[str]:
    return [
        challenge.challenge_id
        for challenge in challenges
        if (
            challenge.kind == "fact_verification"
            and challenge.disposition is None
            and not challenge.resolved
        )
    ]


class GoalSpec(FingerprintedModel):
    spec_id: str = Field(default_factory=lambda: new_id("spec"))
    version: int = Field(default=1, ge=1)
    goal: str = Field(min_length=1)
    requirements: list[RequirementItem] = Field(min_length=1)
    out_of_scope: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    agent_high_impact_assumptions: list[str] = Field(
        default_factory=list,
        description="Agent-added assumptions affecting scope or acceptance, quoted verbatim.",
    )
    open_ambiguities: list[AmbiguityItem] = Field(default_factory=list)
    minority_notes: list[CritiqueNote] = Field(default_factory=list)
    status: SpecStatus = SpecStatus.DRAFT
    deliverable_kind: DeliverableKind | None = None
    observable_surfaces: list[str] = Field(default_factory=list)
    actors: list[str] = Field(default_factory=list)
    test_seams: list[str] = Field(
        default_factory=list,
        description="Fewest, highest-level public seams (HTTP routes, CLI commands, public "
        "APIs) where behavior is verified.",
    )

    def _hash_payload(self) -> dict[str, Any]:
        """Drop empty optional fields so legacy approvals keep identical hashes."""
        payload = self.model_dump(exclude={"status", "content_hash"}, mode="python")
        if not self.agent_high_impact_assumptions:
            del payload["agent_high_impact_assumptions"]
        if not self.test_seams:
            del payload["test_seams"]
        return payload

    @model_validator(mode="after")
    def _validate_assumption_provenance(self) -> Self:
        if not set(self.agent_high_impact_assumptions).issubset(self.assumptions):
            raise ValueError("Agent assumption provenance must reference existing assumption text")
        return self

    def to_markdown(self) -> str:
        kind = self.deliverable_kind.value if self.deliverable_kind else "(unspecified)"
        lines = [
            f"# GoalSpec {self.spec_id} (v{self.version})",
            "",
            f"- Status: {self.status.value}",
            f"- Deliverable: {kind}",
            f"- Observable surfaces: {', '.join(self.observable_surfaces) or '(none)'}",
            f"- Actors: {', '.join(self.actors) or '(none)'}",
            "",
            "## Goal",
            "",
            self.goal,
            "",
        ]
        if self.test_seams:
            lines.extend(["## Test seams", ""])
            lines.extend(f"- {seam}" for seam in self.test_seams)
            lines.append("")
        lines.extend(["## Requirements", ""])
        for req in self.requirements:
            actor = f" [{req.actor}]" if req.actor else ""
            lines.append(f"### {req.id}{actor}")
            lines.append("")
            lines.append(req.description)
            lines.append("")
            for idx, criterion in enumerate(req.acceptance_criteria, start=1):
                lines.append(f"{idx}. {criterion}")
            lines.append("")
        lines.extend(["## Out of scope", ""])
        lines.extend(f"- {item}" for item in self.out_of_scope)
        if not self.out_of_scope:
            lines.append("- (none declared)")
        lines.extend(["", "## Constraints", ""])
        lines.extend(f"- {item}" for item in self.constraints)
        if not self.constraints:
            lines.append("- (none)")
        if self.assumptions:
            lines.extend(["", "## Assumptions", ""])
            lines.extend(f"- {item}" for item in self.assumptions)
        return "\n".join(lines).rstrip() + "\n"

    def unresolved_blockers(self) -> list[str]:
        blockers: list[str] = []
        for amb in self.open_ambiguities:
            if amb.blocking and not amb.answer:
                blockers.append(f"ambiguity:{amb.id}")
        for note in self.minority_notes:
            if note.severity == CritiqueSeverity.BLOCKING and not note.resolved:
                blockers.append(f"critique:{note.id}")
        return blockers


class GlobalInvariant(StrictModel):
    """Cross-cutting rule locked before parallel or sequential module implementation."""

    id: str = Field(min_length=1)
    category: Literal[
        "error_envelope",
        "id_format",
        "time_encoding",
        "concurrency",
        "naming_convention",
        "config",
        "validation",
        "security",
    ]
    rule: str = Field(min_length=1)
    enforcement_hint: str = ""
    applies_to: list[str] = Field(default_factory=list)


class SchemaField(StrictModel):
    """Typed parameter or payload field on a module interface seam."""

    name: str = Field(min_length=1)
    type_expr: str = Field(min_length=1)
    required: bool = True
    constraints: str = ""


class ExecutionStrategy(StrEnum):
    """Explicit concurrency vs. sequential-handoff verdict for Stage 2 execution."""

    SERIAL_HANDOFF = "serial_handoff"
    CONTRACT_FIRST_PARALLEL = "contract_first_parallel"


class DesignModule(StrictModel):
    """One white-box module boundary with an exclusive target path scope."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    responsibility: str = Field(min_length=1)
    requirement_refs: list[str] = Field(min_length=1)
    target_paths: list[str] = Field(min_length=1)


class DataEntity(StrictModel):
    name: str = Field(min_length=1)
    fields: list[str] = Field(min_length=1)
    owner_module_id: str = Field(min_length=1)
    notes: str = ""


class InterfaceContract(StrictModel):
    """A named seam between a provider module and its consumers."""

    id: str = Field(min_length=1)
    provider_module_id: str = Field(min_length=1)
    consumer_module_ids: list[str] = Field(default_factory=list)
    protocol: str = "http_or_fn"
    signature: str = Field(min_length=1)
    input_schema: list[SchemaField] = Field(default_factory=list)
    output_schema: list[SchemaField] = Field(default_factory=list)
    data_entity_refs: list[str] = Field(default_factory=list)
    error_cases: list[str] = Field(default_factory=list)


class DesignTradeoff(StrictModel):
    """A selected design decision and its concrete cost at an approval boundary."""

    impact: Literal["existing_system", "deployment", "rollback"]
    choice: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    cost: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DesignSpec(FingerprintedModel):
    """White-box design: invariants, contract seams, modules, data ownership, and strategy."""

    design_id: str = Field(default_factory=lambda: new_id("design"))
    version: int = Field(default=1, ge=1)
    spec_id: str | None = None
    spec_hash: str | None = None
    architecture_summary: str = Field(min_length=1)
    shared_invariants: list[GlobalInvariant] = Field(default_factory=list)
    shared_contract_paths: list[str] = Field(default_factory=list)
    modules: list[DesignModule] = Field(min_length=1)
    data_models: list[DataEntity] = Field(default_factory=list)
    interfaces: list[InterfaceContract] = Field(default_factory=list)
    execution_strategy: ExecutionStrategy | None = None
    strategy_rationale: str = ""
    risks_and_tradeoffs: list[str] = Field(default_factory=list)
    design_tradeoffs: list[DesignTradeoff] = Field(
        default_factory=list,
        description="Choices and costs affecting the existing system, deployment or rollback.",
    )
    selected_option_id: SkipJsonSchema[str | None] = Field(default=None, exclude_if=_is_none_val)
    decision_ref: SkipJsonSchema[str | None] = Field(default=None, exclude_if=_is_none_val)
    status: SpecStatus = SpecStatus.DRAFT

    def _hash_payload(self) -> dict[str, Any]:
        payload = self.model_dump(exclude={"status", "content_hash"}, mode="python")
        # Preserve exact v1 content_hash when v2-only fields are empty defaults.
        if not payload.get("shared_invariants"):
            payload.pop("shared_invariants", None)
        if not payload.get("shared_contract_paths"):
            payload.pop("shared_contract_paths", None)
        if payload.get("execution_strategy") is None:
            payload.pop("execution_strategy", None)
        elif isinstance(self.execution_strategy, ExecutionStrategy):
            payload["execution_strategy"] = self.execution_strategy.value
        if not payload.get("strategy_rationale"):
            payload.pop("strategy_rationale", None)
        if not self.design_tradeoffs:
            del payload["design_tradeoffs"]
        for opt_key in ("selected_option_id", "decision_ref"):
            if payload.get(opt_key) is None:
                payload.pop(opt_key, None)
        for iface in payload.get("interfaces", []):
            if not iface.get("input_schema"):
                iface.pop("input_schema", None)
            if not iface.get("output_schema"):
                iface.pop("output_schema", None)
            if not iface.get("data_entity_refs"):
                iface.pop("data_entity_refs", None)
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# DesignSpec {self.design_id} (v{self.version})",
            "",
            f"- Status: {self.status.value}",
            f"- Bound spec: {self.spec_id or '(none)'}",
            f"- Spec hash: {self.spec_hash or '(none)'}",
        ]
        for lbl, val in (
            ("Selected route", self.selected_option_id),
            ("Decision ref", self.decision_ref),
        ):
            if val:
                lines.append(f"- {lbl}: {val}")
        if self.execution_strategy is not None:
            lines.append(f"- Execution strategy: {self.execution_strategy.value}")
        if self.strategy_rationale:
            lines.append(f"- Strategy rationale: {self.strategy_rationale}")
        if self.shared_contract_paths:
            lines.append(
                f"- Shared contract paths (W0 write / W1 read-only): "
                f"{', '.join(self.shared_contract_paths)}"
            )
        lines.extend(
            [
                "",
                "## Architecture",
                "",
                self.architecture_summary,
                "",
            ]
        )
        if self.shared_invariants:
            lines.extend(["## Global invariants", ""])
            for inv in self.shared_invariants:
                scope = ", ".join(inv.applies_to) if inv.applies_to else "global"
                hint = f" — hint: {inv.enforcement_hint}" if inv.enforcement_hint else ""
                lines.append(f"- {inv.id} [{inv.category}] ({scope}): {inv.rule}{hint}")
            lines.append("")
        lines.extend(["## Modules", ""])
        for module in self.modules:
            lines.extend(
                [
                    f"### {module.id} — {module.name}",
                    "",
                    module.responsibility,
                    "",
                    f"- Requirements: {', '.join(module.requirement_refs)}",
                    f"- Target paths: {', '.join(module.target_paths)}",
                    "",
                ]
            )
        if self.data_models:
            lines.extend(["## Data models", ""])
            for entity in self.data_models:
                lines.append(
                    f"- {entity.name} (owner: {entity.owner_module_id}): "
                    f"{', '.join(entity.fields)}"
                )
            lines.append("")
        if self.interfaces:
            lines.extend(["## Interfaces", ""])
            for iface in self.interfaces:
                consumers = ", ".join(iface.consumer_module_ids) or "(external)"
                lines.append(
                    f"- {iface.id} [{iface.protocol}] {iface.signature} "
                    f"({iface.provider_module_id} -> {consumers})"
                )
                if iface.input_schema:
                    inputs = ", ".join(
                        f"{f.name}: {f.type_expr}{'?' if not f.required else ''}"
                        for f in iface.input_schema
                    )
                    lines.append(f"  - Input: {inputs}")
                if iface.output_schema:
                    outputs = ", ".join(
                        f"{f.name}: {f.type_expr}{'?' if not f.required else ''}"
                        for f in iface.output_schema
                    )
                    lines.append(f"  - Output: {outputs}")
                if iface.data_entity_refs:
                    lines.append(f"  - Data entities: {', '.join(iface.data_entity_refs)}")
                if iface.error_cases:
                    lines.append(f"  - Errors: {', '.join(iface.error_cases)}")
            lines.append("")
        if self.design_tradeoffs:
            lines.extend(["## Design tradeoffs", ""])
            lines.extend(
                f"- {item.impact.replace('_', ' ').capitalize()}: {item.choice} — cost: {item.cost}"
                for item in self.design_tradeoffs
            )
            lines.append("")
        if self.risks_and_tradeoffs:
            lines.extend(["## Risks and tradeoffs", ""])
            lines.extend(f"- {item}" for item in self.risks_and_tradeoffs)
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


class InputMaturity(StrEnum):
    RAW_INTENT = "raw_intent"
    GOAL_SPEC_READY = "goal_spec_ready"
    DESIGN_SPEC_READY = "design_spec_ready"


class TriageResult(StrictModel):
    maturity: InputMaturity
    reasons: list[str] = Field(default_factory=list)
    extracted_goal: GoalSpec | None = None
    extracted_design: DesignSpec | None = None


class TaskStatus(StrEnum):
    WAITING = "waiting"
    READY = "ready"
    RUNNING = "running"
    VERIFYING = "verifying"
    ACCEPTED = "accepted"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    STALE = "stale"


class CheckKind(StrEnum):
    COMMAND = "command"
    INDEPENDENT_REVIEW = "independent_review"
    HUMAN = "human"


class AcceptanceCheck(StrictModel):
    id: str
    kind: CheckKind
    description: str = Field(min_length=1)
    command: str | None = None
    passed: bool = False
    evidence_ref: str | None = None

    @model_validator(mode="after")
    def _validate_command_check(self) -> AcceptanceCheck:
        if self.kind == CheckKind.COMMAND and not self.command:
            raise ValueError("command check requires non-empty command")
        return self


class ReviewSeverity(StrEnum):
    IMPORTANT = "important"
    NIT = "nit"
    PRE_EXISTING = "pre_existing"


class ReviewAxis(StrEnum):
    SPEC = "spec"
    STANDARDS = "standards"


class ReviewFinding(StrictModel):
    id: str
    axis: ReviewAxis = ReviewAxis.SPEC
    severity: ReviewSeverity
    file_path: str
    line: int | None = Field(default=None, ge=1)
    requirement_ref: str | None = None
    repro_command: str | None = None
    verified: bool | None = None
    verification_output: str | None = None
    message: str = Field(min_length=1)
    suggestion: str | None = None


class ReviewVerdict(StrictModel):
    verdict_id: str = Field(default_factory=lambda: new_id("verdict"))
    task_id: str
    attempt: int = Field(ge=1)
    passed: bool
    summary: str = Field(min_length=1)
    findings: list[ReviewFinding] = Field(default_factory=list)
    dropped_unverified_count: int = Field(default=0, ge=0)
    checked_commit: str | None = None
    incremental_only: bool = False

    @model_validator(mode="after")
    def _enforce_important_blocker(self) -> ReviewVerdict:
        has_important = any(f.severity == ReviewSeverity.IMPORTANT for f in self.findings)
        if self.passed and has_important:
            raise ValueError("ReviewVerdict cannot pass while Important findings remain")
        return self


class TaskKind(StrEnum):
    CONTRACT = "contract"
    IMPLEMENT = "implement"
    TEST = "test"
    INTEGRATE = "integrate"


class TaskNode(StrictModel):
    task_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    requirement_refs: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    write_scope: list[str] = Field(min_length=1)
    read_scope: list[str] = Field(default_factory=list)
    acceptance_checks: list[AcceptanceCheck] = Field(min_length=1)
    max_cycles: int = Field(default=3, ge=1, le=5)
    status: TaskStatus = TaskStatus.WAITING
    attempt: int = Field(default=0, ge=0)
    review_cycle: int = Field(default=0, ge=0)
    in_place_recoveries: int = Field(default=0, ge=0)
    lease_generation: int = Field(default=0, ge=0)
    worktree_path: str | None = None
    commit_sha: str | None = None
    last_error: str | None = None
    accepted_risk_reason: str | None = None
    design_refs: list[str] = Field(default_factory=list)
    role: str = "engineer"
    kind: TaskKind = TaskKind.IMPLEMENT
    deliverables: list[str] = Field(default_factory=list)
    verified_repro_commands: list[str] = Field(default_factory=list)

    def definition(self) -> dict[str, Any]:
        """Return approval-bound task fields, excluding execution state."""
        return self.model_dump(
            include={
                "task_id", "title", "objective", "requirement_refs", "depends_on",
                "write_scope", "read_scope", "max_cycles", "design_refs", "role",
                "kind", "deliverables",
            },
            mode="python",
        ) | {
            "acceptance_checks": [
                check.model_dump(include={"id", "kind", "description", "command"}, mode="python")
                for check in self.acceptance_checks
            ]
        }


class DeliveryCheck(StrictModel):
    """Executable check for a 1-based criterion in the plan's bound GoalSpec."""

    requirement_id: str = Field(min_length=1)
    criterion_index: int = Field(ge=1)
    command: str = Field(pattern=r"\S")


class TaskPlan(FingerprintedModel):
    plan_id: str = Field(default_factory=lambda: new_id("plan"))
    spec_id: str | None = None
    spec_hash: str | None = None
    design_id: str | None = None
    design_hash: str | None = None
    version: int = Field(default=1, ge=1)
    tasks: list[TaskNode] = Field(min_length=1)
    delivery_checks: list[DeliveryCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_upstream_binding(self) -> TaskPlan:
        spec_bound = bool(self.spec_id and self.spec_hash)
        design_bound = bool(self.design_id and self.design_hash)
        if not (spec_bound or design_bound):
            raise ValueError(
                "TaskPlan must bind to an approved GoalSpec (spec_id+spec_hash) "
                "or an approved DesignSpec (design_id+design_hash)"
            )
        return self

    def _hash_payload(self) -> dict[str, Any]:
        # Hash structural plan definition (not mutable runtime execution counters)
        payload = {
            "plan_id": self.plan_id,
            "spec_id": self.spec_id,
            "spec_hash": self.spec_hash,
            "design_id": self.design_id,
            "design_hash": self.design_hash,
            "version": self.version,
            "tasks": [task.definition() for task in self.tasks],
        }
        if self.delivery_checks:
            payload["delivery_checks"] = [check.model_dump() for check in self.delivery_checks]
        return payload


class RunMode(StrEnum):
    SIMULATION = "simulation"
    EXECUTION = "execution"


class RunStatus(StrEnum):
    CREATED = "created"
    ALIGNING = "aligning"
    DESIGNING = "designing"
    PLANNING = "planning"
    AWAITING_HUMAN = "awaiting_human"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BudgetPolicy(StrictModel):
    max_llm_calls: int | None = Field(default=None, ge=1)
    max_total_tokens: int | None = Field(default=None, ge=1)
    max_concurrent_tasks: int = Field(default=3, ge=1)


class BudgetLedger(StrictModel):
    llm_calls_used: int = Field(default=0, ge=0)
    llm_calls_reserved: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    unknown_outcome_calls: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        # reasoning_tokens is a non-additive breakdown subset of output_tokens on
        # Pi/OpenAI-compatible usage, so it must never be added here.
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @property
    def cache_hit_rate(self) -> float:
        denominator = self.input_tokens + self.cache_read_tokens
        if denominator <= 0:
            return 0.0
        return round(self.cache_read_tokens / denominator, 4)

    def can_reserve(self, policy: BudgetPolicy) -> bool:
        calls_ok = (
            policy.max_llm_calls is None
            or self.llm_calls_used + self.llm_calls_reserved < policy.max_llm_calls
        )
        tokens_ok = (
            policy.max_total_tokens is None or self.total_tokens < policy.max_total_tokens
        )
        return calls_ok and tokens_ok

    def reserve(self, policy: BudgetPolicy) -> BudgetLedger:
        if not self.can_reserve(policy):
            raise ValueError("Budget exhausted: cannot reserve additional LLM call")
        return self.model_copy(update={"llm_calls_reserved": self.llm_calls_reserved + 1})

    def settle(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        *,
        unknown: bool = False,
    ) -> BudgetLedger:
        if self.llm_calls_reserved <= 0:
            raise ValueError("No reserved LLM call to settle")
        return self.model_copy(
            update={
                "llm_calls_reserved": self.llm_calls_reserved - 1,
                "llm_calls_used": self.llm_calls_used + 1,
                "input_tokens": self.input_tokens + max(0, input_tokens),
                "output_tokens": self.output_tokens + max(0, output_tokens),
                "cache_read_tokens": self.cache_read_tokens + max(0, cache_read_tokens),
                "cache_write_tokens": self.cache_write_tokens + max(0, cache_write_tokens),
                "reasoning_tokens": self.reasoning_tokens + max(0, reasoning_tokens),
                "unknown_outcome_calls": self.unknown_outcome_calls + (1 if unknown else 0),
            }
        )


class ApprovalTarget(StrEnum):
    GOAL_SPEC = "goal_spec"
    DESIGN_SPEC = "design_spec"
    TASK_PLAN = "task_plan"
    HIGH_RISK_ACTION = "high_risk_action"
    FINAL_ACCEPTANCE = "final_acceptance"
    RISK_ACCEPTANCE = "risk_acceptance"


class ApprovalDecision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    ACCEPT_RISK = "accept_risk"


class ApprovalRecord(StrictModel):
    approval_id: str = Field(default_factory=lambda: new_id("appr"))
    run_id: str
    target: ApprovalTarget
    target_id: str
    target_hash: str
    commit_sha: str | None = None
    approver: str = Field(min_length=1)
    decision: ApprovalDecision
    reason: str = ""
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_risk_reason(self) -> ApprovalRecord:
        if self.decision == ApprovalDecision.ACCEPT_RISK and not self.reason.strip():
            raise ValueError("ACCEPT_RISK requires an explicit non-empty reason")
        return self


class ProviderTimeoutRetry(StrictModel):
    event_type: ClassVar[str] = "task.provider_timeout_retry"

    retry_id: str
    task_id: str
    lease_generation: int = Field(ge=1)
    phase: Literal["started", "recovered", "failed"]


class RunEvent(StrictModel):
    event_seq: int = Field(ge=1)
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    run_id: str
    stage: str
    event_type: str
    actor: str
    payload: dict[str, Any] = Field(default_factory=dict)
    state_revision: int = Field(ge=0)
    created_at: datetime = Field(default_factory=utc_now)


class EvidenceFact(StrictModel):
    path: str = Field(min_length=1)
    line: int | None = Field(default=None, ge=1)
    observation: str = Field(min_length=1)


class EvidenceBrief(FingerprintedModel):
    brief_id: str = Field(default_factory=lambda: new_id("evid"))
    summary: str = Field(min_length=1)
    facts: list[EvidenceFact] = Field(default_factory=list)
    repro_command: str | None = Field(
        default=None,
        description=(
            "Optional direct read-only test/lint/typecheck runner command executed from repo root "
            "with shell=False (e.g. 'python -m unittest test_foo.py', 'pytest -q'). "
            "Never use 'cd', '&&', ';', '|', 'python -c', or absolute host paths."
        ),
    )
    repro_exit_code: int | None = None
    repro_excerpt: str = ""
    repro_verified: bool = False
    assumptions: list[str] = Field(
        default_factory=list,
        description=(
            "Non-blocking engineering defaults, tie-breakers, or environment observations; "
            "execution continues autonomously without pausing."
        ),
    )
    unresolved_questions: list[str] = Field(
        default_factory=list,
        description=(
            "ONLY genuinely unresolvable product/intent blockers or irreversible external actions "
            "that CANNOT proceed without human input. Any non-empty entry HALTS the workflow; "
            "keep [] for solvable engineering defaults, tie-breakers, or environment notes."
        ),
    )
    candidate_files: list[str] = Field(default_factory=list)

    def _hash_payload(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json", exclude={"content_hash", "brief_id"})
        if not payload.get("assumptions"):
            payload.pop("assumptions", None)
        return payload


class CandidateShape(StrictModel):
    name: str = Field(min_length=1)
    data_flow: str = Field(min_length=1)
    tradeoffs: str = Field(min_length=1)


class ArchitectSketch(FingerprintedModel):
    sketch_id: str = Field(default_factory=lambda: new_id("arch"))
    candidate_shapes: list[CandidateShape] = Field(min_length=2)
    chosen_shape: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    state_owners: dict[str, str] = Field(default_factory=dict)
    write_scope: list[str] = Field(min_length=1)
    forbidden_globs: list[str] = Field(default_factory=list)
    blast_radius: str = ""
    verification_plan: list[str] = Field(
        min_length=1,
        description=(
            "Direct read-only test/lint/typecheck runner commands executed inside the repo root "
            "with shell=False (e.g. 'python -m unittest test_foo.py', 'pytest -q', "
            "'ruff check .'). Never use 'cd', '&&', ';', '|', 'python -c', 'grep', or host paths."
        ),
    )

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "sketch_id"})

    @model_validator(mode="after")
    def _validate_sketch(self) -> ArchitectSketch:
        cleaned_scope = [item.strip() for item in self.write_scope if item.strip()]
        if not cleaned_scope:
            raise ValueError("ArchitectSketch.write_scope must contain at least one path")
        self.write_scope = cleaned_scope
        cleaned_plan = [item.strip() for item in self.verification_plan if item.strip()]
        if not cleaned_plan:
            raise ValueError(
                "ArchitectSketch.verification_plan must contain at least one executable check"
            )
        self.verification_plan = cleaned_plan
        shape_names = {shape.name.strip() for shape in self.candidate_shapes}
        if self.chosen_shape.strip() not in shape_names:
            raise ValueError(
                f"chosen_shape {self.chosen_shape!r} must match one of candidate_shapes "
                f"{sorted(shape_names)}"
            )
        return self


class InterrogateFinding(StrictModel):
    finding_id: str = Field(default_factory=lambda: new_id("find"))
    severity: Literal["important", "nit"] = "important"
    file_path: str = ""
    claim: str = Field(min_length=1)
    repro_command: str | None = None
    exit_code: int | None = None
    observed_output: str = ""
    proven: bool = False
    lane: Literal["interrogate", "correctness", "code_judo"] = "interrogate"


class InterrogateReport(FingerprintedModel):
    report_id: str = Field(default_factory=lambda: new_id("intr"))
    verdict: Literal["pass", "findings", "blocked"] = "pass"
    findings: list[InterrogateFinding] = Field(default_factory=list)
    unproven_notes: list[str] = Field(default_factory=list)
    summary: str = ""
    reviewer_driver: str = ""
    cold_start: bool = True

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "report_id"})

    def proven_blocking_findings(self) -> list[InterrogateFinding]:
        return [
            finding
            for finding in self.findings
            if finding.severity == "important" and finding.proven
        ]


class SurfaceCheckResult(StrictModel):
    surface: str = Field(min_length=1)
    command: str = ""
    status: Literal["pass", "fail", "inconclusive"]
    exit_code: int | None = None
    evidence: str = ""


class SurfaceVerificationReport(FingerprintedModel):
    verification_id: str = Field(default_factory=lambda: new_id("verf"))
    passed: bool
    checks: list[SurfaceCheckResult] = Field(default_factory=list)
    summary: str = ""

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "verification_id"})

    @model_validator(mode="after")
    def _enforce_inconclusive_never_passes(self) -> SurfaceVerificationReport:
        if self.passed:
            if not self.checks:
                raise ValueError("SurfaceVerificationReport cannot pass with zero checks")
            non_passing = [check.surface for check in self.checks if check.status != "pass"]
            if non_passing:
                raise ValueError(
                    "SurfaceVerificationReport cannot pass when checks are non-passing: "
                    + ", ".join(non_passing)
                )
        return self


class ArenaRubricCriterion(FingerprintedModel):
    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0.0, le=10.0)

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash"})

    @model_validator(mode="after")
    def _validate_criterion(self) -> ArenaRubricCriterion:
        cid = self.criterion_id.strip()
        desc = self.description.strip()
        if not cid:
            raise ValueError("ArenaRubricCriterion.criterion_id must be non-empty")
        if not desc:
            raise ValueError("ArenaRubricCriterion.description must be non-empty")
        if not math.isfinite(self.weight):
            raise ValueError("ArenaRubricCriterion.weight must be finite")
        self.criterion_id = cid
        self.description = desc
        return self._refresh_hash()


class ArenaRubric(FingerprintedModel):
    rubric_id: str = Field(default_factory=lambda: new_id("rubr"))
    criteria: list[ArenaRubricCriterion] = Field(min_length=3, max_length=6)
    write_scope: list[str] = Field(min_length=1)
    forbidden_globs: list[str] = Field(default_factory=list)
    verification_plan: list[str] = Field(min_length=1)
    summary: str = ""

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "rubric_id"})

    @model_validator(mode="after")
    def _validate_rubric(self) -> ArenaRubric:
        if not (3 <= len(self.criteria) <= 6):
            raise ValueError("ArenaRubric must define between 3 and 6 criteria")
        seen: set[str] = set()
        for item in self.criteria:
            if item.criterion_id in seen:
                raise ValueError(
                    f"ArenaRubric contains duplicate criterion_id {item.criterion_id!r}"
                )
            seen.add(item.criterion_id)
        cleaned_scope = [item.strip() for item in self.write_scope if item.strip()]
        if not cleaned_scope:
            raise ValueError("ArenaRubric.write_scope must contain at least one path")
        self.write_scope = cleaned_scope
        cleaned_plan = [item.strip() for item in self.verification_plan if item.strip()]
        if not cleaned_plan:
            raise ValueError(
                "ArenaRubric.verification_plan must contain at least one executable check"
            )
        self.verification_plan = cleaned_plan
        return self._refresh_hash()


class ArenaCandidateResult(FingerprintedModel):
    candidate_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    driver_spec: str = Field(min_length=1)
    strategy_hint: str = ""
    changed_paths: list[str] = Field(default_factory=list)
    diff_summary: str = ""
    diff_bytes: int = Field(default=0, ge=0)
    diff_gate_passed: bool = False
    diff_gate_error: str = ""
    verification_passed: bool = False
    verification_exit_code: int | None = None
    verification_excerpt: str = ""
    status: Literal["completed", "rejected", "failed", "cancelled"] = "completed"
    worktree_status: Literal["active", "cleaned", "cleanup_failed"] = "cleaned"
    error: str = ""

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash"})

    @model_validator(mode="after")
    def _validate_candidate(self) -> ArenaCandidateResult:
        cid = self.candidate_id.strip()
        role = self.role.strip()
        spec = self.driver_spec.strip()
        if not cid:
            raise ValueError("ArenaCandidateResult.candidate_id must be non-empty")
        if not role:
            raise ValueError("ArenaCandidateResult.role must be non-empty")
        if not spec:
            raise ValueError("ArenaCandidateResult.driver_spec must be non-empty")
        self.candidate_id = cid
        self.role = role
        self.driver_spec = spec
        return self._refresh_hash()


class ArenaGraftItem(StrictModel):
    source_candidate_id: str = Field(min_length=1)
    idea: str = Field(min_length=1)
    target_files: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graft_item(self) -> ArenaGraftItem:
        src = self.source_candidate_id.strip()
        idea = self.idea.strip()
        if not src:
            raise ValueError("ArenaGraftItem.source_candidate_id must be non-empty")
        if not idea:
            raise ValueError("ArenaGraftItem.idea must be non-empty")
        self.source_candidate_id = src
        self.idea = idea
        self.target_files = [path.strip() for path in self.target_files if path.strip()]
        return self


class ArenaVerdict(FingerprintedModel):
    verdict_id: str = Field(default_factory=lambda: new_id("verd"))
    winner_id: str = Field(min_length=1)
    scores: dict[str, dict[str, float]] = Field(min_length=2)
    graft_items: list[ArenaGraftItem] = Field(default_factory=list)
    convergence_mode: Literal["single_winner", "winner_plus_graft", "tie_broken"] = (
        "single_winner"
    )
    rationale: str = Field(min_length=1)
    judge_driver: str = ""
    cold_start: bool = True

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "verdict_id"})

    @model_validator(mode="after")
    def _validate_verdict(self) -> ArenaVerdict:
        winner = self.winner_id.strip()
        rationale = self.rationale.strip()
        if not winner:
            raise ValueError("ArenaVerdict.winner_id must be non-empty")
        if not rationale:
            raise ValueError("ArenaVerdict.rationale must be non-empty")
        normalized_scores: dict[str, dict[str, float]] = {}
        expected_criteria: set[str] | None = None
        for raw_cid, raw_map in self.scores.items():
            cid = raw_cid.strip()
            if not cid:
                raise ValueError("ArenaVerdict.scores keys must be non-empty candidate IDs")
            if cid in normalized_scores:
                raise ValueError(f"ArenaVerdict.scores has duplicate candidate ID {cid!r}")
            crit_map: dict[str, float] = {}
            for raw_crit, score in raw_map.items():
                crit = raw_crit.strip()
                if not crit:
                    raise ValueError(
                        f"ArenaVerdict.scores[{cid!r}] contains an empty criterion_id"
                    )
                if crit in crit_map:
                    raise ValueError(
                        f"ArenaVerdict.scores[{cid!r}] has duplicate criterion_id {crit!r} "
                        "after normalization"
                    )
                if not math.isfinite(score) or not (0.0 <= score <= 10.0):
                    raise ValueError(
                        f"ArenaVerdict score for {cid!r}.{crit!r} must be within [0, 10], "
                        f"got {score!r}"
                    )
                crit_map[crit] = float(score)
            if not (3 <= len(crit_map) <= 6):
                raise ValueError(
                    f"ArenaVerdict.scores[{cid!r}] must score 3 to 6 criteria, "
                    f"got {len(crit_map)}"
                )
            crit_keys = set(crit_map)
            if expected_criteria is None:
                expected_criteria = crit_keys
            elif crit_keys != expected_criteria:
                raise ValueError(
                    f"ArenaVerdict.scores[{cid!r}] criteria {sorted(crit_keys)} do not match "
                    f"expected criteria {sorted(expected_criteria)}"
                )
            normalized_scores[cid] = crit_map
        if winner not in normalized_scores:
            raise ValueError(
                f"ArenaVerdict.winner_id {winner!r} must match one of scored candidates "
                f"{sorted(normalized_scores)}"
            )
        for item in self.graft_items:
            if item.source_candidate_id not in normalized_scores:
                raise ValueError(
                    f"ArenaGraftItem.source_candidate_id {item.source_candidate_id!r} "
                    f"is not in scored candidates {sorted(normalized_scores)}"
                )
            if item.source_candidate_id == winner:
                raise ValueError(
                    f"ArenaGraftItem.source_candidate_id {item.source_candidate_id!r} "
                    "cannot reference the winner itself"
                )
        if self.convergence_mode == "winner_plus_graft" and not self.graft_items:
            raise ValueError(
                "ArenaVerdict with convergence_mode='winner_plus_graft' requires at least one "
                "graft_item"
            )
        if self.graft_items and self.convergence_mode == "single_winner":
            self.convergence_mode = "winner_plus_graft"
        self.winner_id = winner
        self.rationale = rationale
        self.scores = normalized_scores
        return self._refresh_hash()

    def validate_against(
        self,
        rubric: ArenaRubric,
        candidate_ids: Sequence[str],
        *,
        eligible_winner_ids: Sequence[str] | None = None,
        max_graft_items: int | None = None,
    ) -> None:
        """Deterministically verify verdict alignment with rubric criteria and candidates."""
        expected_candidates = {cid.strip() for cid in candidate_ids if cid.strip()}
        scored_candidates = set(self.scores)
        if scored_candidates != expected_candidates:
            raise ValueError(
                f"ArenaVerdict scored candidates {sorted(scored_candidates)} do not match "
                f"race candidates {sorted(expected_candidates)}"
            )
        expected_criteria = {item.criterion_id for item in rubric.criteria}
        for cid, crit_map in self.scores.items():
            if set(crit_map) != expected_criteria:
                raise ValueError(
                    f"ArenaVerdict criteria for {cid!r} {sorted(crit_map)} do not match "
                    f"rubric criteria {sorted(expected_criteria)}"
                )
        if eligible_winner_ids is not None:
            eligible = {cid.strip() for cid in eligible_winner_ids if cid.strip()}
            if self.winner_id not in eligible:
                raise ValueError(
                    f"ArenaVerdict.winner_id {self.winner_id!r} is not an eligible passing "
                    f"candidate {sorted(eligible)}"
                )
        if max_graft_items is not None and len(self.graft_items) > max_graft_items:
            raise ValueError(
                f"ArenaVerdict proposed {len(self.graft_items)} graft_items, exceeding "
                f"max_graft_items={max_graft_items}"
            )

    def weighted_totals(self, rubric: ArenaRubric) -> dict[str, float]:
        """Compute deterministic weighted totals for each scored candidate."""
        weights = {item.criterion_id: item.weight for item in rubric.criteria}
        totals: dict[str, float] = {}
        for cid, crit_map in self.scores.items():
            total = sum(crit_map.get(k, 0.0) * w for k, w in weights.items())
            totals[cid] = round(total, 4)
        return totals


def _normalize_repo_relative_path(raw: str, *, field_name: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned:
        raise ValueError(f"{field_name} entries must be non-empty relative paths")
    posix = PurePosixPath(cleaned)
    if posix.is_absolute() or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ValueError(f"{field_name} entry must be repo-relative, got {raw!r}")
    if ".." in posix.parts:
        raise ValueError(f"{field_name} entry must not traverse outside repo: {raw!r}")
    normalized = posix.as_posix()
    if normalized in ("", "."):
        raise ValueError(f"{field_name} entry must reference a concrete path: {raw!r}")
    return normalized


class HillclimbConfig(FingerprintedModel):
    config_id: str = Field(default_factory=lambda: new_id("hcfg"))
    frozen_harness_paths: list[str] = Field(min_length=1)
    metric_command: str = Field(min_length=1)
    metric_regex: str = Field(min_length=1)
    direction: Literal["minimize", "maximize"] = "minimize"
    target_value: float | None = None
    max_iterations: int = Field(default=5, ge=1, le=100)
    plateau_patience: int = Field(default=3, ge=1, le=50)
    write_scope: list[str] = Field(min_length=1)

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "config_id"})

    @model_validator(mode="after")
    def _validate_hillclimb_config(self) -> HillclimbConfig:
        frozen_norm = list(
            dict.fromkeys(
                _normalize_repo_relative_path(item, field_name="frozen_harness_paths")
                for item in self.frozen_harness_paths
            )
        )
        scope_norm = list(
            dict.fromkeys(
                _normalize_repo_relative_path(item, field_name="write_scope")
                for item in self.write_scope
            )
        )
        overlap = sorted(set(frozen_norm) & set(scope_norm))
        if overlap:
            raise ValueError(
                "HillclimbConfig.write_scope must not overlap frozen_harness_paths: "
                + ", ".join(overlap)
            )
        self.frozen_harness_paths = frozen_norm
        self.write_scope = scope_norm

        cmd = self.metric_command.strip()
        if not cmd:
            raise ValueError("HillclimbConfig.metric_command must be non-empty")
        self.metric_command = cmd

        try:
            re.compile(self.metric_regex)
        except re.error as exc:
            raise ValueError(f"HillclimbConfig.metric_regex is invalid: {exc}") from exc

        if self.target_value is not None and not math.isfinite(self.target_value):
            raise ValueError("HillclimbConfig.target_value must be finite")
        return self


class HillclimbIterationRow(FingerprintedModel):
    row_id: str = Field(default_factory=lambda: new_id("hrow"))
    iteration: int = Field(ge=1)
    hypothesis: str = Field(min_length=1)
    metric_before: float
    metric_after: float | None = None
    decision: Literal["keep", "revert", "rejected_tamper", "error"]
    commit_sha: str | None = None
    reason: str = ""
    elapsed_s: float = Field(default=0.0, ge=0.0)

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "row_id"})

    @model_validator(mode="after")
    def _validate_row(self) -> HillclimbIterationRow:
        hypothesis = self.hypothesis.strip()
        if not hypothesis:
            raise ValueError("HillclimbIterationRow.hypothesis must be non-empty")
        self.hypothesis = hypothesis

        if not math.isfinite(self.metric_before):
            raise ValueError("HillclimbIterationRow.metric_before must be finite")
        if self.metric_after is not None and not math.isfinite(self.metric_after):
            raise ValueError("HillclimbIterationRow.metric_after must be finite")
        if not math.isfinite(self.elapsed_s):
            raise ValueError("HillclimbIterationRow.elapsed_s must be finite")

        if self.commit_sha is not None:
            cleaned_sha = self.commit_sha.strip()
            self.commit_sha = cleaned_sha or None

        if self.decision == "keep":
            if self.metric_after is None:
                raise ValueError("HillclimbIterationRow with decision='keep' requires metric_after")
            if not self.commit_sha:
                raise ValueError("HillclimbIterationRow with decision='keep' requires commit_sha")
        elif self.commit_sha is not None:
            raise ValueError(
                f"HillclimbIterationRow with decision={self.decision!r} must not keep a commit_sha"
            )
        return self


class HillclimbReport(FingerprintedModel):
    report_id: str = Field(default_factory=lambda: new_id("hrep"))
    baseline_metric: float
    best_metric: float
    kept_iterations: int = Field(ge=0)
    reverted_iterations: int = Field(ge=0)
    stopped_reason: Literal["target_reached", "plateau", "max_iterations", "error", "blocked"]
    rows: list[HillclimbIterationRow] = Field(default_factory=list)

    def _hash_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"content_hash", "report_id"})

    @model_validator(mode="after")
    def _validate_report(self) -> HillclimbReport:
        if not math.isfinite(self.baseline_metric):
            raise ValueError("HillclimbReport.baseline_metric must be finite")
        if not math.isfinite(self.best_metric):
            raise ValueError("HillclimbReport.best_metric must be finite")
        kept = sum(1 for row in self.rows if row.decision == "keep")
        reverted = sum(1 for row in self.rows if row.decision != "keep")
        if self.kept_iterations != kept:
            raise ValueError(
                f"HillclimbReport.kept_iterations ({self.kept_iterations}) must match "
                f"rows keep count ({kept})"
            )
        if self.reverted_iterations != reverted:
            raise ValueError(
                f"HillclimbReport.reverted_iterations ({self.reverted_iterations}) must match "
                f"rows non-keep count ({reverted})"
            )
        prev_iter = 0
        for row in self.rows:
            if row.iteration <= prev_iter:
                raise ValueError(
                    "HillclimbReport.rows iteration numbers must be strictly increasing"
                )
            prev_iter = row.iteration
        return self


HermesDispatchMode = Literal["autonomous", "collaborative"]


class HermesDispatchedRun(StrictModel):
    """Structured run card emitted when Hermes dispatches a downstream workflow."""

    run_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    workflow_name: str = Field(min_length=1)
    workflow_family: str = "sdlc"
    dispatch_mode: HermesDispatchMode = "autonomous"
    status: str = "created"
    scope_paths: list[str] = Field(default_factory=list)
    rationale: str = ""


class HermesMessage(StrictModel):
    """One persisted turn in a workspace-scoped Hermes conversation."""

    message_id: str = Field(default_factory=lambda: new_id("hmsg"))
    thread_id: str = Field(min_length=1)
    seq: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str
    dispatched_runs: list[HermesDispatchedRun] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class HermesThread(StrictModel):
    """Pinned workspace-scoped Hermes Project Chief-of-Staff conversation header."""

    thread_id: str = Field(default_factory=lambda: new_id("hermes"))
    workspace_id: str | None = None
    workspace_root: str | None = None
    title: str = "Hermes"
    pinned: bool = True
    generation: int = Field(default=0, ge=0)
    message_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class HermesTurnResult(StrictModel):
    """Complete result returned by one Hermes conversational turn."""

    thread: HermesThread
    user_message: HermesMessage
    assistant_message: HermesMessage
    dispatched_runs: list[HermesDispatchedRun] = Field(default_factory=list)
    steps_taken: int = Field(default=0, ge=0)
    stop_reason: str = "completed"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


WorkspaceModeName = Literal["brownfield", "greenfield", "spec_only"]
ProjectStatus = Literal["active", "archived", "missing"]
DelegationKind = Literal["project_hermes", "general_scratch"]
DelegationStatus = Literal[
    "dispatched",
    "running",
    "awaiting_human",
    "paused",
    "completed",
    "failed",
    "cancelled",
]


class ProjectRecord(StrictModel):
    """Registered Olympus project metadata stored in the global registry."""

    project_id: str = Field(default_factory=lambda: new_id("proj"), min_length=1)
    slug: str = Field(min_length=1)
    name: str = Field(min_length=1)
    root_path: str = Field(min_length=1)
    state_dir: str = Field(min_length=1)
    context_path: str = Field(min_length=1)
    status: ProjectStatus = "active"
    is_git_repo: bool = False
    default_branch: str | None = None
    default_workspace_mode: WorkspaceModeName = "brownfield"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ProjectRunCounts(StrictModel):
    """Aggregated run counts projected read-only from a project's RunStore."""

    total: int = Field(default=0, ge=0)
    running: int = Field(default=0, ge=0)
    awaiting_human: int = Field(default=0, ge=0)
    paused: int = Field(default=0, ge=0)
    completed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    cancelled: int = Field(default=0, ge=0)


class ProjectStatusDigest(StrictModel):
    """Read-only status digest for a registered project."""

    project: ProjectRecord
    root_exists: bool
    state_db_exists: bool
    state_db_error: str | None = None
    summary_markdown: str = ""
    counts: ProjectRunCounts = Field(default_factory=ProjectRunCounts)
    recent_runs: list[dict[str, Any]] = Field(default_factory=list)
    attention_runs: list[dict[str, Any]] = Field(default_factory=list)


class DelegationRecord(StrictModel):
    """Durable record of a global Zeus delegation to a project Hermes or scratch run."""

    delegation_id: str = Field(default_factory=lambda: new_id("del"), min_length=1)
    zeus_thread_id: str = Field(min_length=1)
    zeus_message_id: str | None = None
    project_id: str | None = None
    kind: DelegationKind = "project_hermes"
    objective: str = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    target_hermes_thread_id: str | None = None
    dispatched_run_ids: list[str] = Field(default_factory=list)
    status: DelegationStatus = "dispatched"
    summary: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ZeusThread(StrictModel):
    """Global Chief-of-Staff (Zeus) conversation thread header."""

    thread_id: str = Field(default_factory=lambda: new_id("zeus"), min_length=1)
    title: str = "Zeus"
    pinned: bool = True
    generation: int = Field(default=0, ge=0)
    message_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ZeusMessage(StrictModel):
    """One persisted turn in a global Zeus conversation thread."""

    message_id: str = Field(default_factory=lambda: new_id("zmsg"), min_length=1)
    thread_id: str = Field(min_length=1)
    seq: int = Field(ge=1)
    role: Literal["user", "assistant"]
    content: str
    delegations: list[DelegationRecord] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class ZeusTurnResult(StrictModel):
    """Complete result returned by one global Zeus conversational turn."""

    thread: ZeusThread
    user_message: ZeusMessage
    assistant_message: ZeusMessage
    delegations: list[DelegationRecord] = Field(default_factory=list)
    steps_taken: int = Field(default=0, ge=0)
    stop_reason: str = "completed"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class ProjectProvisionResult(StrictModel):
    """Outcome summary for project creation or registration."""

    project: ProjectRecord
    created_directory: bool = False
    initialized_git: bool = False
    created_initial_commit: bool = False
    created_context_file: bool = False
    already_registered: bool = False
