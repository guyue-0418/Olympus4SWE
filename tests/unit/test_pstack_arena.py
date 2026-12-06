"""Offline contract, concurrency, judging, grafting, cleanup, and E2E tests
for Issue #191 Part A (``pstack_arena`` multi-worktree race + Rubric Judge + graft).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from olympus.core.contracts import (
    ArenaCandidateResult,
    ArenaGraftItem,
    ArenaRubric,
    ArenaRubricCriterion,
    ArenaVerdict,
    EvidenceBrief,
    EvidenceFact,
    RunMode,
)
from olympus.core.store import RunStore
from olympus.graph import (
    WorkflowRuntime,
    build_graph,
    describe_workflow,
    list_builtin_workflows,
    load_workflow,
    run_graph,
)
from olympus.harness.driver import (
    ActiveTurnHandle,
    DriverEvent,
    DriverRegistry,
    DriverTurnRequest,
    ExecutionDriversConfig,
    TurnOutcome,
)
from olympus.providers.base import MockLLMProvider
from olympus.providers.types import LLMResponse
from olympus.stages.arena import ArenaStage
from olympus.stages.craft import CraftPause, _probe_bwrap, load_skill_pack
from olympus.web.schemas import WorkflowSummary


@pytest.fixture(autouse=True)
def _ci_bwrap_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local Linux tests running under real bwrap; fail loudly when CI requires isolation."""
    if _probe_bwrap() is None:
        if os.environ.get("OLYMPUS_REQUIRE_ISOLATION_TESTS") == "1":
            pytest.fail(
                "OLYMPUS_REQUIRE_ISOLATION_TESTS=1 is set, but bwrap isolation is unavailable"
            )
        monkeypatch.setenv("OLYMPUS_ALLOW_UNSANDBOXED_REPRO", "1")


class _ScriptedDriver:
    """Thread-safe deterministic AgentDriver executing scripted filesystem/JSON actions."""

    def __init__(
        self,
        name: str,
        handler: Callable[[DriverTurnRequest], str],
    ) -> None:
        self.name = name
        self._handler = handler
        self._lock = threading.Lock()
        self.requests: list[DriverTurnRequest] = []

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome:
        del on_event, on_handle
        with self._lock:
            self.requests.append(request)
        content = self._handler(request)
        return TurnOutcome(
            completed=True,
            stop_reason="completed",
            final_content=content,
            steps_taken=1,
            driver_name=self.name,
        )


def _init_demo_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "calc.py").write_text(
        "def compute(x: int, y: int) -> int:\n    return x - y\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Demo Repo\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "import unittest\n"
        "import calc\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self) -> None:\n"
        "        self.assertEqual(calc.compute(2, 3), 5)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def _git_worktree_paths(repo: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    paths: list[Path] = []
    for line in proc.stdout.splitlines():
        if line.startswith("worktree "):
            paths.append(Path(line.removeprefix("worktree ").strip()).resolve())
    return paths


def _sample_rubric() -> ArenaRubric:
    return ArenaRubric(
        criteria=[
            ArenaRubricCriterion(
                criterion_id="correctness",
                description="Passes unit tests and edge cases.",
                weight=2.0,
            ),
            ArenaRubricCriterion(
                criterion_id="simplicity",
                description="Minimal, clear code without unnecessary wrappers.",
                weight=1.5,
            ),
            ArenaRubricCriterion(
                criterion_id="clarity",
                description="Readable function signature and error handling.",
                weight=1.0,
            ),
        ],
        write_scope=["calc.py"],
        forbidden_globs=["README.md"],
        verification_plan=[f"{sys.executable} -m unittest test_calc.py"],
        summary="Compare candidate implementations of calc.compute.",
    )


def _sample_evidence() -> EvidenceBrief:
    return EvidenceBrief(
        summary="calc.compute currently subtracts instead of adding.",
        facts=[EvidenceFact(path="calc.py", line=2, observation="returns x - y")],
        candidate_files=["calc.py", "test_calc.py"],
    )


# ---------------------------------------------------------------------- 1. Contract validation


def test_arena_contracts_validation_and_fingerprints() -> None:
    rubric = _sample_rubric()
    assert rubric.content_hash.startswith("sha256:")
    assert len(rubric.criteria) == 3
    assert all(c.content_hash.startswith("sha256:") for c in rubric.criteria)

    # Fewer than 3 criteria rejected.
    with pytest.raises(ValidationError):
        ArenaRubric(
            criteria=rubric.criteria[:2],
            write_scope=["calc.py"],
            verification_plan=["pytest"],
        )

    # More than 6 criteria rejected.
    with pytest.raises(ValidationError):
        ArenaRubric(
            criteria=[
                ArenaRubricCriterion(criterion_id=f"c{i}", description=f"criterion {i}")
                for i in range(7)
            ],
            write_scope=["calc.py"],
            verification_plan=["pytest"],
        )

    # Duplicate criterion_id rejected.
    with pytest.raises(ValidationError):
        ArenaRubric(
            criteria=[
                ArenaRubricCriterion(criterion_id="dup", description="one"),
                ArenaRubricCriterion(criterion_id="dup", description="two"),
                ArenaRubricCriterion(criterion_id="other", description="three"),
            ],
            write_scope=["calc.py"],
            verification_plan=["pytest"],
        )

    cand = ArenaCandidateResult(
        candidate_id="cand_1",
        role="arena_runner_1",
        driver_spec="native",
        diff_summary="1 file changed",
        diff_gate_passed=True,
        verification_passed=True,
        verification_exit_code=0,
        status="completed",
        worktree_status="cleaned",
    )
    assert cand.content_hash.startswith("sha256:")

    # Valid verdict with graft item auto-aligns convergence_mode to winner_plus_graft.
    verdict = ArenaVerdict(
        winner_id="cand_1",
        scores={
            "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 8.0},
            "cand_2": {"correctness": 8.0, "simplicity": 7.5, "clarity": 9.5},
        },
        graft_items=[
            ArenaGraftItem(
                source_candidate_id="cand_2",
                idea="Keep explicit integer type validation from cand_2.",
                target_files=["calc.py"],
            )
        ],
        convergence_mode="single_winner",
        rationale="cand_1 is cleaner and passes cleanly; graft cand_2's validation.",
    )
    assert verdict.convergence_mode == "winner_plus_graft"
    assert verdict.content_hash.startswith("sha256:")
    totals = verdict.weighted_totals(rubric)
    assert totals["cand_1"] > totals["cand_2"]
    verdict.validate_against(rubric, ["cand_1", "cand_2"], eligible_winner_ids=["cand_1"])

    # winner_id must match a scored candidate.
    with pytest.raises(ValidationError):
        ArenaVerdict(
            winner_id="cand_99",
            scores={
                "cand_1": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.0},
                "cand_2": {"correctness": 7.0, "simplicity": 7.0, "clarity": 7.0},
            },
            rationale="invalid winner",
        )

    # Graft source cannot reference winner itself.
    with pytest.raises(ValidationError):
        ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.0},
                "cand_2": {"correctness": 7.0, "simplicity": 7.0, "clarity": 7.0},
            },
            graft_items=[ArenaGraftItem(source_candidate_id="cand_1", idea="self graft")],
            rationale="bad self graft",
        )

    # winner_plus_graft without graft_items rejected.
    with pytest.raises(ValidationError):
        ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.0},
                "cand_2": {"correctness": 7.0, "simplicity": 7.0, "clarity": 7.0},
            },
            convergence_mode="winner_plus_graft",
            rationale="missing graft items",
        )

    # validate_against rejects ineligible (DiffGate-failed) winner.
    with pytest.raises(ValueError, match="not an eligible"):
        verdict.validate_against(rubric, ["cand_1", "cand_2"], eligible_winner_ids=["cand_2"])


# ---------------------------------------------------------------------- 2. Manifest & skill


def test_pstack_arena_manifest_and_skill_pack() -> None:
    assert "pstack_arena" in list_builtin_workflows()
    definition = load_workflow("pstack_arena")
    summary = WorkflowSummary.model_validate(describe_workflow(definition))
    assert summary.family == "pstack"
    assert summary.autonomy == "autonomous_hard_stops"
    assert summary.stop_after == "verify"
    assert summary.applicable_scenarios
    assert summary.anti_patterns
    by_name = {node.name: node for node in summary.graph.nodes}
    assert list(by_name) == ["explore", "arena_race", "hygiene", "verify_surface"]
    assert by_name["explore"].god == "prometheus"
    assert by_name["arena_race"].god == "athena"
    assert by_name["hygiene"].god == "hephaestus"
    assert by_name["verify_surface"].god == "argus"
    skill_text = load_skill_pack(["pstack/arena"])
    assert "Rubric" in skill_text or "rubric" in skill_text


# ---------------------------------------------------------------------- 3. Concurrent race + judge


def test_arena_race_runs_concurrent_worktrees_judges_and_cleans_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena concurrent race",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"
    artifacts_root = tmp_path / "artifacts"

    # Barrier proves cand_1 and cand_2 execute concurrently in distinct isolated worktrees.
    barrier = threading.Barrier(2, timeout=10.0)
    seen_workspaces: dict[str, Path] = {}
    ws_lock = threading.Lock()

    def run_cand_1(req: DriverTurnRequest) -> str:
        barrier.wait()
        with ws_lock:
            seen_workspaces["cand_1"] = req.workspace_path.resolve()
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "cand_1 implemented minimal sum"

    def run_cand_2(req: DriverTurnRequest) -> str:
        barrier.wait()
        with ws_lock:
            seen_workspaces["cand_2"] = req.workspace_path.resolve()
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n"
            "    total = x + y\n"
            "    return total\n",
            encoding="utf-8",
        )
        return "cand_2 implemented verbose sum"

    def run_judge(req: DriverTurnRequest) -> str:
        assert "Candidate cand_1" in req.user_prompt
        assert "Candidate cand_2" in req.user_prompt
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 7.5, "clarity": 8.0},
            },
            convergence_mode="single_winner",
            rationale="cand_1 is minimal and passes all checks.",
        ).model_dump_json()

    d1 = _ScriptedDriver("runner1", run_cand_1)
    d2 = _ScriptedDriver("runner2", run_cand_2)
    judge = _ScriptedDriver("judge", run_judge)

    registry = DriverRegistry({"runner1": d1, "runner2": d2, "judge": judge})

    drivers_cfg = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="auto",
        reviewer_driver="judge",
        role_drivers={
            "arena_runner_1": "runner1@model-a",
            "arena_runner_2": "runner2@model-b",
            "arena_judge": "judge@model-j",
        },
    )
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )

    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute to add x and y.",
        state={
            "evidence_brief": _sample_evidence().model_dump(mode="json"),
            "arena_rubric": _sample_rubric().model_dump(mode="json"),
        },
    )

    assert out["route"] == "pass"
    assert out["arena_verdict"]["winner_id"] == "cand_1"
    assert out["arena_verdict"]["judge_driver"] == "judge@model-j"
    assert out["arena_verdict"]["cold_start"] is True
    assert seen_workspaces["cand_1"] != seen_workspaces["cand_2"]

    # Winning diff checked out into run's craft sandbox.
    craft_ws = sandbox_root / f"{run_id}-craft"
    assert (craft_ws / "calc.py").read_text(encoding="utf-8") == (
        "def compute(x: int, y: int) -> int:\n    return x + y\n"
    )

    # All temporary candidate worktrees cleaned up on disk and in git worktree list.
    assert not seen_workspaces["cand_1"].exists()
    assert not seen_workspaces["cand_2"].exists()
    wt_paths = _git_worktree_paths(repo)
    assert all("arena-cand_" not in str(p) for p in wt_paths)
    assert all(cand["worktree_status"] == "cleaned" for cand in out["arena_candidates"])

    # Auditable SQLite events & arena artifacts persisted.
    event_types = [ev.event_type for ev in store.list_events(run_id)]
    assert "arena.started" in event_types
    assert event_types.count("arena.candidate_completed") == 2
    assert "arena.judged" in event_types
    assert "arena.grafted" in event_types
    arena_dir = artifacts_root / run_id / "arena"
    assert (arena_dir / "rubric.json").is_file()
    assert (arena_dir / "cand_1.patch").is_file()
    assert (arena_dir / "cand_2.patch").is_file()
    assert (arena_dir / "verdict.json").is_file()
    assert (arena_dir / "summary.json").is_file()


# ---------------------------------------------------------------------- 4. Graft + DiffGate


def test_arena_race_grafts_non_winner_idea_and_enforces_diff_gate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    sandbox_root = tmp_path / "sandboxes"
    artifacts_root = tmp_path / "artifacts"

    # Case A: clean graft onto winner passes DiffGate.
    run_ok = store.create_run(
        title="Arena graft ok", mode=RunMode.EXECUTION, workflow_name="pstack_arena"
    )

    def build_graft_case(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:cand_1":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x + y\n",
                encoding="utf-8",
            )
            return "cand_1 done"
        if req.actor == "hephaestus:cand_2":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n"
                "    if not isinstance(x, int) or not isinstance(y, int):\n"
                "        raise TypeError('ints required')\n"
                "    return x + y\n",
                encoding="utf-8",
            )
            return "cand_2 done"
        if req.actor == "hephaestus:arena_graft":
            assert "Source candidate cand_2 diff" in req.user_prompt
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n"
                "    if not isinstance(x, int) or not isinstance(y, int):\n"
                "        raise TypeError('ints required')\n"
                "    return x + y\n",
                encoding="utf-8",
            )
            return "graft applied"
        raise AssertionError(f"Unexpected actor: {req.actor}")

    def judge_graft_case(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.0, "simplicity": 9.5, "clarity": 8.5},
                "cand_2": {"correctness": 9.5, "simplicity": 7.5, "clarity": 8.0},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Transplant integer TypeError guard onto cand_1.",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 has cleaner baseline; transplant cand_2's TypeError check.",
        ).model_dump_json()

    reg = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", build_graft_case),
            "judge": _ScriptedDriver("judge", judge_graft_case),
        }
    )
    cfg = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="worker",
        reviewer_driver="judge",
    )
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=cfg,
        driver_registry=reg,
    )
    out = stage.arena_race(
        run_id=run_ok,
        raw_input="Fix calc.compute with type validation.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert out["arena_verdict"]["convergence_mode"] == "winner_plus_graft"
    craft_calc = (sandbox_root / f"{run_ok}-craft" / "calc.py").read_text(encoding="utf-8")
    assert "raise TypeError('ints required')" in craft_calc
    assert (artifacts_root / run_ok / "arena" / "grafted.patch").is_file()
    graft_events = [
        ev for ev in store.list_events(run_ok) if ev.event_type == "arena.grafted"
    ]
    assert len(graft_events) == 1
    assert graft_events[0].payload["skipped"] is False

    # Case B: graft mutating outside write_scope is blocked by DiffGate & worktrees still cleaned.
    run_bad = store.create_run(
        title="Arena graft violation", mode=RunMode.EXECUTION, workflow_name="pstack_arena"
    )

    def build_bad_graft(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "README.md").write_text("unauthorized edit\n", encoding="utf-8")
            return "bad graft"
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "cand ok"

    reg_bad = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", build_bad_graft),
            "judge": _ScriptedDriver("judge", judge_graft_case),
        }
    )
    stage_bad = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=cfg,
        driver_registry=reg_bad,
    )
    with pytest.raises(CraftPause, match="Diff Gate rejected"):
        stage_bad.arena_race(
            run_id=run_bad,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert all("arena-cand_" not in str(p) for p in _git_worktree_paths(repo))
    assert not (sandbox_root / f"{run_bad}-arena-cand_1").exists()
    assert not (sandbox_root / f"{run_bad}-arena-cand_2").exists()


# ---------------------------------------------------------------------- 5. Failure cleanup


def test_arena_race_guarantees_worktree_cleanup_on_injected_failure(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena injected failure",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"
    created_paths: list[Path] = []
    lock = threading.Lock()

    def build_worker(req: DriverTurnRequest) -> str:
        with lock:
            created_paths.append(req.workspace_path.resolve())
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "built"

    def exploding_judge(req: DriverTurnRequest) -> str:
        del req
        raise RuntimeError("injected judge crash")

    reg = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", build_worker),
            "judge": _ScriptedDriver("judge", exploding_judge),
        }
    )
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=reg,
    )

    with pytest.raises(RuntimeError, match="injected judge crash"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )

    assert len(created_paths) == 2
    for path in created_paths:
        assert not path.exists(), f"Leaked candidate worktree on failure: {path}"
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_race_rejects_judge_picking_diff_gate_rejected_candidate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena ineligible winner",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"

    def build_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        if req.actor == "hephaestus:cand_2":
            (req.workspace_path / "README.md").write_text("out of scope\n", encoding="utf-8")
        return "done"

    def biased_judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_2",
            scores={
                "cand_1": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.0},
                "cand_2": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
            },
            rationale="Attempting to select rejected candidate.",
        ).model_dump_json()

    reg = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", build_worker),
            "judge": _ScriptedDriver("judge", biased_judge),
        }
    )
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=reg,
    )

    with pytest.raises(CraftPause, match="failed deterministic validation"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert _git_worktree_paths(repo) == [repo.resolve()]


# ---------------------------------------------------------------------- 6. End-to-end graph


def test_pstack_arena_end_to_end_graph_verify_and_promote(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="E2E pstack_arena run",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"
    artifacts_root = tmp_path / "artifacts"

    # Structured stage turns via MockLLMProvider:
    # 1. explore (EvidenceBrief)
    # 2. arena rubric synthesis (ArenaRubric)
    provider = MockLLMProvider(
        [
            LLMResponse(content=_sample_evidence().model_dump_json()),
            LLMResponse(content=_sample_rubric().model_dump_json()),
        ]
    )

    def worker_handler(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:cand_1":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    # slop comment\n    return x + y\n",
                encoding="utf-8",
            )
            return "cand_1 ok"
        if req.actor == "hephaestus:cand_2":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n"
                "    return int(x) + int(y)\n",
                encoding="utf-8",
            )
            return "cand_2 ok"
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n"
                "    # slop comment\n"
                "    return int(x) + int(y)\n",
                encoding="utf-8",
            )
            return "graft ok"
        if req.actor == "hephaestus:hygiene":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n",
                encoding="utf-8",
            )
            return "hygiene ok"
        raise AssertionError(f"Unexpected worker actor: {req.actor}")

    def judge_handler(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 8.5},
                "cand_2": {"correctness": 9.5, "simplicity": 8.0, "clarity": 9.0},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Coerce inputs with int() as in cand_2.",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins overall; graft cand_2's int() coercion.",
        ).model_dump_json()

    registry = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", worker_handler),
            "judge": _ScriptedDriver("judge", judge_handler),
        }
    )

    runtime = WorkflowRuntime(
        store=store,
        workspace_root=repo,
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        provider=provider,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=registry,
        apply_to_workspace=True,
    )
    graph = build_graph(load_workflow("pstack_arena"))
    final_state = run_graph(
        graph,
        {
            "run_id": run_id,
            "raw_input": "Fix calc.compute so it returns the integer sum of x and y.",
            "_runtime": runtime,
        },
    )

    assert final_state["route"] == "pass"
    assert final_state["arena_verdict"]["winner_id"] == "cand_1"
    assert final_state["surface_verification"]["passed"] is True
    assert final_state["applied_paths"] == ["calc.py"]

    # Host workspace promoted cleanly and passes unittest.
    assert (repo / "calc.py").read_text(encoding="utf-8") == (
        "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n"
    )
    verify_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_calc.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr

    # Zero temporary worktrees (neither arena candidates nor craft sandbox) remain.
    assert _git_worktree_paths(repo) == [repo.resolve()]
    assert not (sandbox_root / f"{run_id}-arena-cand_1").exists()
    assert not (sandbox_root / f"{run_id}-arena-cand_2").exists()
    assert not (sandbox_root / f"{run_id}-craft").exists()
    summary_data = json.loads(
        (artifacts_root / run_id / "arena" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary_data["verdict"]["winner_id"] == "cand_1"


def test_arena_normalizes_absolute_write_scope_under_workspace_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena abs scope normalization",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def build_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "done"

    def judge_worker(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.5, "clarity": 8.5},
            },
            rationale="cand_1 passes cleanly.",
        ).model_dump_json()

    abs_rubric = _sample_rubric().model_copy(
        update={"write_scope": [str((repo / "calc.py").resolve())]}
    )
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", build_worker),
                "judge": _ScriptedDriver("judge", judge_worker),
            }
        ),
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": abs_rubric.model_dump(mode="json")},
    )
    assert out["arena_rubric"]["write_scope"] == ["calc.py"]
    assert all(c["diff_gate_passed"] for c in out["arena_candidates"])
    assert all("arena-cand_" not in str(p) for p in _git_worktree_paths(repo))


def test_arena_verification_plan_sanitizer_preserves_fail_closed(tmp_path: Path) -> None:
    from olympus.stages.arena import _filter_allowed_verification_plan

    valid_cmd = f"{sys.executable} -m unittest test_calc.py"
    mixed = [valid_cmd, "git status --porcelain", f"{sys.executable} -c 'print(1)'"]
    assert _filter_allowed_verification_plan(mixed, workspace_root=tmp_path) == [valid_cmd]

    # When zero valid commands exist, fail closed by preserving originals for rejection.
    all_disallowed = ["git status --porcelain", f"{sys.executable} -c 'print(1)'"]
    assert (
        _filter_allowed_verification_plan(all_disallowed, workspace_root=tmp_path)
        == all_disallowed
    )


# ---------------------------------------------------------------------- 7. Codex review hardening


def test_arena_verification_failure_and_cancellation_cannot_win(tmp_path: Path) -> None:
    """Finding 1: failed verification and cancelled turns are never eligible winners."""
    from olympus.harness.parsing import TurnCancelledError

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    sandbox_root = tmp_path / "sandboxes"

    # Case A: cand_1 passes verification, cand_2 passes DiffGate but fails unittest (exit=1).
    # Judge attempting to pick cand_2 must be deterministically rejected.
    run_a = store.create_run(
        title="Arena verify fail winner rejected",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker_a(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:cand_1":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x + y\n",
                encoding="utf-8",
            )
        else:
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x * y\n",
                encoding="utf-8",
            )
        return "done"

    def judge_picks_failing_cand_2(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_2",
            scores={
                "cand_1": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.0},
                "cand_2": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
            },
            rationale="Improperly picking failing cand_2.",
        ).model_dump_json()

    stage_a = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker_a),
                "judge": _ScriptedDriver("judge", judge_picks_failing_cand_2),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed deterministic validation"):
        stage_a.arena_race(
            run_id=run_a,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert _git_worktree_paths(repo) == [repo.resolve()]

    # Case B: both candidates fail verification -> pauses without invoking judge.
    run_b = store.create_run(
        title="Arena all fail verification",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    judge_called = False

    def should_not_run_judge(req: DriverTurnRequest) -> str:
        nonlocal judge_called
        judge_called = True
        del req
        raise AssertionError("Judge must not be invoked when zero candidates pass verification")

    def worker_all_fail(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x * y\n",
            encoding="utf-8",
        )
        return "broken"

    stage_b = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker_all_fail),
                "judge": _ScriptedDriver("judge", should_not_run_judge),
            }
        ),
    )
    with pytest.raises(CraftPause, match="No eligible arena candidates passed DiffGate and verif"):
        stage_b.arena_race(
            run_id=run_b,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert judge_called is False
    assert _git_worktree_paths(repo) == [repo.resolve()]

    # Case C: cancelled candidate (via TurnOutcome stop_reason='cancelled' OR TurnCancelledError)
    # is marked status='cancelled', never 'completed', and cannot win.
    run_c = store.create_run(
        title="Arena cancelled candidate",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    class _CancellingDriver:
        name = "cancelling"

        def run_turn(
            self,
            request: DriverTurnRequest,
            *,
            on_event: DriverEvent | None = None,
            on_handle: Callable[[ActiveTurnHandle], None] | None = None,
        ) -> TurnOutcome:
            del on_event, on_handle
            if request.actor == "hephaestus:cand_1":
                (request.workspace_path / "calc.py").write_text(
                    "def compute(x: int, y: int) -> int:\n    return x + y\n",
                    encoding="utf-8",
                )
                return TurnOutcome(
                    completed=True,
                    stop_reason="completed",
                    final_content="ok",
                    steps_taken=1,
                    driver_name=self.name,
                )
            if request.actor == "hephaestus:cand_2":
                # Even if a partial edit happened before cancel, status MUST be cancelled.
                (request.workspace_path / "calc.py").write_text(
                    "def compute(x: int, y: int) -> int:\n    return x + y\n",
                    encoding="utf-8",
                )
                return TurnOutcome(
                    completed=False,
                    stop_reason="cancelled",
                    final_content="",
                    steps_taken=1,
                    driver_name=self.name,
                )
            raise TurnCancelledError("cancelled")

    def judge_picks_cand_1(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 0.0, "simplicity": 0.0, "clarity": 0.0},
                "cand_3": {"correctness": 0.0, "simplicity": 0.0, "clarity": 0.0},
            },
            rationale="Only cand_1 completed and verified cleanly.",
        ).model_dump_json()

    stage_c = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="cancelling",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "cancelling": _CancellingDriver(),
                "judge": _ScriptedDriver("judge", judge_picks_cand_1),
            }
        ),
    )
    out_c = stage_c.arena_race(
        run_id=run_c,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        num_candidates=3,
    )
    by_id = {c["candidate_id"]: c for c in out_c["arena_candidates"]}
    assert by_id["cand_1"]["status"] == "completed"
    assert by_id["cand_2"]["status"] == "cancelled"
    assert by_id["cand_2"]["verification_passed"] is False
    assert by_id["cand_3"]["status"] == "cancelled"
    assert by_id["cand_3"]["verification_passed"] is False


def test_arena_graft_failure_preserves_winner_craft_sandbox(tmp_path: Path) -> None:
    """Finding 2: graft exception, DiffGate violation, or verification failure never corrupts
    the winning candidate's craft sandbox.
    """
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    sandbox_root = tmp_path / "sandboxes"
    winner_code = "def compute(x: int, y: int) -> int:\n    return x + y\n"

    def judge_with_graft(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.5},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Add helper check from cand_2.",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins; attempt graft from cand_2.",
        ).model_dump_json()

    # Sub-case 1: graft breaks calc.py and fails verification -> craft sandbox stays pristine.
    run_verif_fail = store.create_run(
        title="Arena graft verification rollback",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker_graft_breaks_tests(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x - y - 999\n",
                encoding="utf-8",
            )
            return "regressed graft"
        (req.workspace_path / "calc.py").write_text(winner_code, encoding="utf-8")
        return "ok"

    stage_1 = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker_graft_breaks_tests),
                "judge": _ScriptedDriver("judge", judge_with_graft),
            }
        ),
    )
    out_1 = stage_1.arena_race(
        run_id=run_verif_fail,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert out_1["route"] == "pass"
    assert (sandbox_root / f"{run_verif_fail}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == winner_code
    assert not (sandbox_root / f"{run_verif_fail}-arena-graft").exists()
    graft_ev_1 = [
        ev for ev in store.list_events(run_verif_fail) if ev.event_type == "arena.grafted"
    ][-1]
    assert graft_ev_1.payload["fallback_to_winner"] is True
    assert "Arena graft failed verification" in graft_ev_1.payload["graft_error"]

    # Sub-case 2: graft raises mid-edit -> gracefully falls back to pristine winner craft sandbox.
    run_exc = store.create_run(
        title="Arena graft exception rollback",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker_graft_explodes(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text("CORRUPT HALF-WRITE\n", encoding="utf-8")
            raise RuntimeError("graft crashed mid-edit")
        (req.workspace_path / "calc.py").write_text(winner_code, encoding="utf-8")
        return "ok"

    stage_2 = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker_graft_explodes),
                "judge": _ScriptedDriver("judge", judge_with_graft),
            }
        ),
    )
    out_2 = stage_2.arena_race(
        run_id=run_exc,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert out_2["route"] == "pass"
    assert (sandbox_root / f"{run_exc}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == winner_code
    assert not (sandbox_root / f"{run_exc}-arena-graft").exists()
    graft_ev_2 = [
        ev for ev in store.list_events(run_exc) if ev.event_type == "arena.grafted"
    ][-1]
    assert graft_ev_2.payload["fallback_to_winner"] is True
    assert "graft crashed mid-edit" in graft_ev_2.payload["graft_error"]

    # Sub-case 3: explicit cancellation during graft still fails closed with CraftPause.
    from olympus.harness.parsing import TurnCancelledError

    run_cancel = store.create_run(
        title="Arena graft cancelled",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker_graft_cancelled(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            raise TurnCancelledError("user aborted graft")
        (req.workspace_path / "calc.py").write_text(winner_code, encoding="utf-8")
        return "ok"

    stage_3 = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker_graft_cancelled),
                "judge": _ScriptedDriver("judge", judge_with_graft),
            }
        ),
    )
    with pytest.raises(CraftPause, match="Arena graft turn cancelled"):
        stage_3.arena_race(
            run_id=run_cancel,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert (sandbox_root / f"{run_cancel}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == winner_code
    assert not (sandbox_root / f"{run_cancel}-arena-graft").exists()


def test_arena_strict_cleanup_on_partial_create_and_removal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 3: partial create cleans up immediately; failed removal is never reported cleaned."""
    from olympus.harness import worktree as wt_mod
    from olympus.stages import arena as arena_mod

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    sandbox_root = tmp_path / "sandboxes"

    # Sub-case A: cand_2 creation leaves a partial directory and raises -> both cleaned up.
    run_partial = store.create_run(
        title="Arena partial create failure",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    real_create = arena_mod.create_sandbox
    call_count = 0

    def flaky_create(repo_root: Path | str, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            partial_dir = Path(kwargs["sandbox_root"]) / kwargs["label"]
            partial_dir.mkdir(parents=True, exist_ok=True)
            (partial_dir / "partial.tmp").write_text("leaked", encoding="utf-8")
            raise RuntimeError("injected create_sandbox crash on cand_2")
        return real_create(repo_root, **kwargs)

    monkeypatch.setattr(arena_mod, "create_sandbox", flaky_create)
    stage_a = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
    )
    with pytest.raises(RuntimeError, match="injected create_sandbox crash on cand_2"):
        stage_a.arena_race(
            run_id=run_partial,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert not (sandbox_root / f"{run_partial}-arena-cand_1").exists()
    assert not (sandbox_root / f"{run_partial}-arena-cand_2").exists()
    assert _git_worktree_paths(repo) == [repo.resolve()]
    monkeypatch.setattr(arena_mod, "create_sandbox", real_create)

    # Sub-case B: strict remove_sandbox fails on cand_2 -> NOT reported cleaned & raises CraftPause.
    run_fail_rm = store.create_run(
        title="Arena cleanup failure reported honestly",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    real_remove = arena_mod.remove_sandbox

    def failing_remove(handle: Any, *, strict: bool = False) -> None:
        if handle.workspace_path.name.endswith("cand_2"):
            raise RuntimeError(f"locked directory: {handle.workspace_path}")
        real_remove(handle, strict=strict)

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def ok_judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="cand_1 wins.",
        ).model_dump_json()

    monkeypatch.setattr(arena_mod, "remove_sandbox", failing_remove)
    stage_b = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", ok_judge),
            }
        ),
    )
    with pytest.raises(CraftPause, match="Failed to clean up temporary arena worktree"):
        stage_b.arena_race(
            run_id=run_fail_rm,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    monkeypatch.setattr(arena_mod, "remove_sandbox", real_remove)
    # Verify honest worktree_status persisted and cleanup_failed event recorded.
    persisted = json.loads(
        (tmp_path / "artifacts" / run_fail_rm / "arena" / "candidates.json").read_text(
            encoding="utf-8"
        )
    )
    by_id = {item["candidate_id"]: item for item in persisted}
    assert by_id["cand_1"]["worktree_status"] == "cleaned"
    assert by_id["cand_2"]["worktree_status"] == "cleanup_failed"
    assert any(ev.event_type == "arena.cleanup_failed" for ev in store.list_events(run_fail_rm))
    # Clean up the simulated locked cand_2 directory now.
    real_remove(
        wt_mod.SandboxHandle(repo, sandbox_root / f"{run_fail_rm}-arena-cand_2", None, True),
        strict=True,
    )

    # Sub-case C: worktree.remove_sandbox(strict=True) itself raises if directory persists.
    stuck_dir = tmp_path / "stuck_sandbox"
    stuck_dir.mkdir()
    monkeypatch.setattr(wt_mod.shutil, "rmtree", lambda *_a, **_kw: None)
    with pytest.raises(RuntimeError, match="directory still exists"):
        wt_mod.remove_sandbox(wt_mod.SandboxHandle(repo, stuck_dir, None, False), strict=True)


def test_pooled_provider_concurrent_429_does_not_skip_healthy_endpoint() -> None:
    """Finding 4: concurrent 429 on endpoint A advances once to B and never skips to C."""
    from concurrent.futures import ThreadPoolExecutor

    from olympus.providers.auth import CredentialPool, EndpointTarget, PooledProvider
    from olympus.providers.types import ChatMessage, HttpStatusError

    endpoints = [
        EndpointTarget(base_url="https://ep-a.test", api_key="key-a"),
        EndpointTarget(base_url="https://ep-b.test", api_key="key-b"),
        EndpointTarget(base_url="https://ep-c.test", api_key="key-c"),
    ]
    pool = CredentialPool(endpoints)
    barrier = threading.Barrier(2, timeout=5.0)
    calls: list[str] = []
    calls_lock = threading.Lock()

    class _Concurrent429Dialect:
        wire_api = "openai-completions"

        def send(self, endpoint: EndpointTarget, **_kwargs: Any) -> LLMResponse:
            with calls_lock:
                calls.append(endpoint.base_url)
            if endpoint.base_url == "https://ep-a.test":
                barrier.wait()
                raise HttpStatusError(
                    status_code=429,
                    url=endpoint.base_url,
                    body_preview="rate limited",
                )
            if endpoint.base_url == "https://ep-b.test":
                return LLMResponse(content="served-by-b")
            raise AssertionError(f"Endpoint C must never be hit; got {endpoint.base_url}")

    provider = PooledProvider(
        model_name="test-model",
        dialect=_Concurrent429Dialect(),  # type: ignore[arg-type]
        pool=pool,
    )
    msg = [ChatMessage(role="user", content="hello")]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(provider.complete, messages=msg) for _ in range(2)]
        results = [f.result() for f in futures]

    assert [r.content for r in results] == ["served-by-b", "served-by-b"]
    assert pool.active_index == 1
    assert "https://ep-c.test" not in calls
    assert calls.count("https://ep-b.test") == 2


def test_arena_locks_base_ref_uniformly_and_rejects_explicit_ref_in_non_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 5: base_ref (including HEAD) locks to one SHA across all sandboxes; non-git
    explicit base_ref fails closed.
    """
    from olympus.stages import arena as arena_mod

    # Sub-case A: non-git directory with explicit base_ref must fail closed.
    nongit = tmp_path / "nongit"
    nongit.mkdir()
    (nongit / "calc.py").write_text("def compute(x, y): return x - y\n", encoding="utf-8")
    store = RunStore(tmp_path / "olympus.db")
    run_ng = store.create_run(
        title="Arena non-git explicit base_ref",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    stage_ng = ArenaStage(
        store=store,
        workspace_root=nongit,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
    )
    with pytest.raises(CraftPause, match="not a git repository"):
        stage_ng.arena_race(
            run_id=run_ng,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
            base_ref="main",
        )

    # Sub-case B: HEAD advances mid-creation -> cand_1, cand_2, and craft all stay pinned
    # to the single initial locked SHA.
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    initial_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    real_create = arena_mod.create_sandbox
    recorded_base_commits: list[str | None] = []
    moved_head = False

    def moving_head_create(repo_root: Path | str, **kwargs: Any) -> Any:
        nonlocal moved_head
        handle = real_create(repo_root, **kwargs)
        recorded_base_commits.append(handle.base_commit)
        if not moved_head:
            moved_head = True
            (repo / "README.md").write_text("# Moved HEAD\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(
                ["git", "commit", "-m", "advance HEAD mid-race"],
                cwd=repo,
                check=True,
                capture_output=True,
            )
        return handle

    monkeypatch.setattr(arena_mod, "create_sandbox", moving_head_create)
    run_locked = store.create_run(
        title="Arena locked base_ref SHA",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def ok_judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="cand_1 wins.",
        ).model_dump_json()

    stage_locked = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", ok_judge),
            }
        ),
    )
    stage_locked.arena_race(
        run_id=run_locked,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert len(recorded_base_commits) == 3  # cand_1, cand_2, craft
    assert all(sha == initial_sha for sha in recorded_base_commits)


def test_arena_verdict_rejects_duplicate_stripped_criteria_and_excess_grafts(
    tmp_path: Path,
) -> None:
    """Finding 6: duplicate normalized criterion keys raise ValidationError; excess graft_items
    are rejected deterministically before persisting verdict.
    """
    # Duplicate criterion key after .strip() must raise ValidationError (never overwrite).
    with pytest.raises(ValidationError, match="duplicate criterion_id"):
        ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {
                    "correctness": 9.0,
                    "correctness ": 2.0,
                    "simplicity": 8.0,
                    "clarity": 8.0,
                },
                "cand_2": {"correctness": 8.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="duplicate criterion key after stripping",
        )

    # Excess graft_items (> max_graft_items) rejected in judge validation before persistence.
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena excess graft_items rejected",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def judge_too_many_grafts(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.5},
            },
            graft_items=[
                ArenaGraftItem(source_candidate_id="cand_2", idea="graft 1"),
                ArenaGraftItem(source_candidate_id="cand_2", idea="graft 2"),
                ArenaGraftItem(source_candidate_id="cand_2", idea="graft 3"),
            ],
            convergence_mode="winner_plus_graft",
            rationale="Too many grafts.",
        ).model_dump_json()

    artifacts_root = tmp_path / "artifacts"
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", judge_too_many_grafts),
            }
        ),
    )
    with pytest.raises(CraftPause, match="exceeding max_graft_items=2"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
            max_graft_items=2,
        )
    assert not (artifacts_root / run_id / "arena" / "verdict.json").exists()
    assert not any(ev.event_type == "arena.judged" for ev in store.list_events(run_id))
    assert _git_worktree_paths(repo) == [repo.resolve()]


# ---------------------------------------------------------------------- 8. Round-2 edge fixes


def test_arena_graft_patch_write_failure_and_dir_mode_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 #1: grafted.patch write failure leaves craft untouched; directory mode restored."""
    import os
    import stat

    from olympus.harness.worktree import SandboxHandle, snapshot_sandbox_state
    from olympus.stages import arena as arena_mod

    # Sub-case A: grafted.patch write fails -> craft sandbox keeps pristine winner code.
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena grafted.patch write failure",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"
    artifacts_root = tmp_path / "artifacts"
    winner_code = "def compute(x: int, y: int) -> int:\n    return x + y\n"
    graft_code = "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n"

    # Pre-create grafted.patch as a directory so write_text raises IsADirectoryError (OSError).
    (artifacts_root / run_id / "arena" / "grafted.patch").mkdir(parents=True, exist_ok=True)

    def worker(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text(graft_code, encoding="utf-8")
            return "grafted"
        (req.workspace_path / "calc.py").write_text(winner_code, encoding="utf-8")
        return "built"

    def judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 9.5},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Coerce inputs with int().",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins with int() graft.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge),
            }
        ),
    )
    with pytest.raises(CraftPause, match="Failed to persist grafted.patch"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert (sandbox_root / f"{run_id}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == winner_code
    assert not (sandbox_root / f"{run_id}-arena-graft").exists()

    # Sub-case B: _mirror_sandbox_changes deletes a file inside a 0o700 dir, then hits OSError
    # on a later copy -> removed 0o700 dir and deleted file are restored with exact mode 0o700.
    base_dir = tmp_path / "base_ws"
    src_dir = tmp_path / "src_ws"
    dst_dir = tmp_path / "dst_ws"
    for d in (base_dir, src_dir, dst_dir):
        d.mkdir()
        (d / "keep.py").write_text("v0\n", encoding="utf-8")
    base_handle = SandboxHandle(base_dir, base_dir, None, False)
    base_baseline = snapshot_sandbox_state(base_handle)

    secret_dir = dst_dir / "private_dir"
    secret_dir.mkdir(mode=0o700)
    os.chmod(secret_dir, 0o700)
    old_file = secret_dir / "old.py"
    old_file.write_text("winner-only\n", encoding="utf-8")
    os.chmod(old_file, 0o600)

    # Source removes private_dir/old.py and updates keep.py; inject OSError on copy2(keep.py).
    (src_dir / "keep.py").write_text("v1-graft\n", encoding="utf-8")

    def boom_copy2(_src: Any, _dst: Any) -> None:
        raise OSError("disk full during mirror")

    monkeypatch.setattr(arena_mod.shutil, "copy2", boom_copy2)
    with pytest.raises(CraftPause, match="rolled back"):
        arena_mod._mirror_sandbox_changes(
            source_handle=SandboxHandle(base_dir, src_dir, None, False),
            target_handle=SandboxHandle(base_dir, dst_dir, None, False),
            base_baseline=base_baseline,
            allowed_write_scope=["private_dir/old.py", "keep.py"],
            forbidden_globs=[],
            node_name="arena_race",
        )
    assert secret_dir.is_dir()
    assert stat.S_IMODE(secret_dir.stat().st_mode) == 0o700
    assert old_file.read_text(encoding="utf-8") == "winner-only\n"
    assert stat.S_IMODE(old_file.stat().st_mode) == 0o600
    assert (dst_dir / "keep.py").read_text(encoding="utf-8") == "v0\n"


def test_strict_remove_sandbox_fails_when_git_worktree_list_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 #2: non-zero exit from git worktree list --porcelain must fail strict cleanup."""
    from olympus.harness import worktree as wt_mod

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    handle = wt_mod.create_sandbox(
        repo,
        label="strict-verify-test",
        reuse=False,
        sandbox_root=tmp_path / "sandboxes",
    )
    real_run_git = wt_mod._run_git

    def failing_list_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("worktree", "list"):
            return subprocess.CompletedProcess(
                ["git", *args],
                returncode=128,
                stdout="",
                stderr="fatal: unable to read worktree registry",
            )
        return real_run_git(cwd, *args)

    monkeypatch.setattr(wt_mod, "_run_git", failing_list_git)
    with pytest.raises(RuntimeError, match="git worktree list --porcelain failed \\(exit=128\\)"):
        wt_mod.remove_sandbox(handle, strict=True)

    # Also verify locked worktree is cleaned cleanly via double --force.
    monkeypatch.setattr(wt_mod, "_run_git", real_run_git)
    locked_handle = wt_mod.create_sandbox(
        repo,
        label="locked-wt-test",
        reuse=False,
        sandbox_root=tmp_path / "sandboxes",
    )
    subprocess.run(
        ["git", "worktree", "lock", str(locked_handle.workspace_path)],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    wt_mod.remove_sandbox(locked_handle, strict=True)
    assert not locked_handle.workspace_path.exists()
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_craft_sandbox_init_failure_cleans_up_craft_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 #3: failure during -craft sandbox init immediately cleans up -craft worktree."""
    from olympus.stages import arena as arena_mod

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena craft init failure cleanup",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"

    real_save_baseline = arena_mod.save_sandbox_baseline

    def fail_on_craft_baseline(handle: Any, baseline: Any) -> None:
        if handle.workspace_path.name.endswith("-craft"):
            raise OSError("injected craft baseline save failure")
        real_save_baseline(handle, baseline)

    monkeypatch.setattr(arena_mod, "save_sandbox_baseline", fail_on_craft_baseline)

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def ok_judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="cand_1 wins.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", ok_judge),
            }
        ),
    )
    with pytest.raises(OSError, match="injected craft baseline save failure"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert not (sandbox_root / f"{run_id}-craft").exists()
    assert not (sandbox_root / f"{run_id}-arena-cand_1").exists()
    assert not (sandbox_root / f"{run_id}-arena-cand_2").exists()
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_unborn_head_git_repo_locks_single_frozen_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 #4: unborn-HEAD git repo snapshots one immutable baseline before candidate
    allocation so a concurrent initial commit never skews baselines across candidates/craft.
    """
    from olympus.stages import arena as arena_mod

    repo = tmp_path / "unborn_repo"
    repo.mkdir()
    initial_readme = "# Initial Unborn Baseline\n"
    (repo / "calc.py").write_text(
        "def compute(x: int, y: int) -> int:\n    return x - y\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(initial_readme, encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "import unittest\n"
        "import calc\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self) -> None:\n"
        "        self.assertEqual(calc.compute(2, 3), 5)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    # Intentionally NO git commit yet -> HEAD is unborn.

    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena unborn HEAD frozen baseline",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sandbox_root = tmp_path / "sandboxes"

    real_create = arena_mod.create_sandbox
    created_readmes: list[str] = []
    committed_first = False

    def create_with_concurrent_first_commit(repo_root: Path | str, **kwargs: Any) -> Any:
        nonlocal committed_first
        handle = real_create(repo_root, **kwargs)
        created_readmes.append((handle.workspace_path / "README.md").read_text(encoding="utf-8"))
        if not committed_first:
            committed_first = True
            # Mutate host repo and create its very first commit right after cand_1 is spawned.
            (repo / "README.md").write_text("# Mutated After First Commit\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(
                ["git", "commit", "-m", "initial commit mid-race"],
                cwd=repo,
                check=True,
                capture_output=True,
            )
        return handle

    monkeypatch.setattr(arena_mod, "create_sandbox", create_with_concurrent_first_commit)

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def ok_judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="cand_1 wins cleanly.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", ok_judge),
            }
        ),
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert out["route"] == "pass"
    # cand_1, cand_2, and -craft ALL saw the exact initial unborn baseline README.
    assert len(created_readmes) == 3
    assert all(content == initial_readme for content in created_readmes)
    # Temporary frozen baseline snapshot dir and candidate dirs are cleaned up.
    assert not (sandbox_root / f"{run_id}-arena-base").exists()
    assert not (sandbox_root / f"{run_id}-arena-cand_1").exists()
    assert not (sandbox_root / f"{run_id}-arena-cand_2").exists()
    assert (sandbox_root / f"{run_id}-craft" / "README.md").read_text(
        encoding="utf-8"
    ) == initial_readme


# ---------------------------------------------------------------------- 9. Round-3 counterexamples


def test_mirror_rollback_preserves_preexisting_empty_and_replaced_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-3 #1: rollback removes only newly created dirs and never deletes preexisting
    empty directories or directories emptied and reused during mirroring.
    """
    import os
    import stat

    from olympus.harness.worktree import SandboxHandle, snapshot_sandbox_state
    from olympus.stages import arena as arena_mod

    base_dir = tmp_path / "base_ws"
    src_dir = tmp_path / "src_ws"
    dst_dir = tmp_path / "dst_ws"
    for d in (base_dir, src_dir, dst_dir):
        d.mkdir()
        (d / "fail.py").write_text("v0\n", encoding="utf-8")
    base_baseline = snapshot_sandbox_state(SandboxHandle(base_dir, base_dir, None, False))

    # Preexisting empty 0o700 directory in dst_dir that graft writes a new file into.
    preexisting_empty = dst_dir / "preexisting_empty"
    preexisting_empty.mkdir(mode=0o700)
    os.chmod(preexisting_empty, 0o700)

    # Preexisting 0o700 dir with old.py that graft replaces with new.py.
    replaced_dir = dst_dir / "replaced_dir"
    replaced_dir.mkdir(mode=0o700)
    os.chmod(replaced_dir, 0o700)
    (replaced_dir / "old.py").write_text("old\n", encoding="utf-8")

    # Source writes into preexisting_empty, brand_new_dir, replaces replaced_dir/old.py -> new.py,
    # and modifies fail.py (which triggers OSError).
    (src_dir / "preexisting_empty").mkdir()
    (src_dir / "preexisting_empty" / "added.py").write_text("added\n", encoding="utf-8")
    (src_dir / "brand_new_dir").mkdir()
    (src_dir / "brand_new_dir" / "fresh.py").write_text("fresh\n", encoding="utf-8")
    (src_dir / "replaced_dir").mkdir()
    (src_dir / "replaced_dir" / "new.py").write_text("new\n", encoding="utf-8")
    (src_dir / "fail.py").write_text("v1\n", encoding="utf-8")

    real_copy2 = arena_mod.shutil.copy2

    def fail_on_fail_py(src: Path, dst: Path) -> Any:
        if Path(src).name == "fail.py":
            raise OSError("injected failure on fail.py")
        return real_copy2(src, dst)

    monkeypatch.setattr(arena_mod.shutil, "copy2", fail_on_fail_py)
    with pytest.raises(CraftPause, match="rolled back"):
        arena_mod._mirror_sandbox_changes(
            source_handle=SandboxHandle(base_dir, src_dir, None, False),
            target_handle=SandboxHandle(base_dir, dst_dir, None, False),
            base_baseline=base_baseline,
            allowed_write_scope=[
                "preexisting_empty/added.py",
                "brand_new_dir/fresh.py",
                "replaced_dir/old.py",
                "replaced_dir/new.py",
                "fail.py",
            ],
            forbidden_globs=[],
            node_name="arena_race",
        )

    # Preexisting empty 0o700 dir MUST still exist with mode 0o700 and added.py removed.
    assert preexisting_empty.is_dir()
    assert stat.S_IMODE(preexisting_empty.stat().st_mode) == 0o700
    assert not (preexisting_empty / "added.py").exists()

    # Preexisting replaced_dir MUST still exist with mode 0o700 and old.py restored (new.py gone).
    assert replaced_dir.is_dir()
    assert stat.S_IMODE(replaced_dir.stat().st_mode) == 0o700
    assert (replaced_dir / "old.py").read_text(encoding="utf-8") == "old\n"
    assert not (replaced_dir / "new.py").exists()

    # Truly newly created brand_new_dir MUST be cleaned up.
    assert not (dst_dir / "brand_new_dir").exists()
    assert (dst_dir / "fail.py").read_text(encoding="utf-8") == "v0\n"


def test_strict_remove_sandbox_fails_when_git_repo_probe_exits_128(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-3 #2: if git rev-parse probe returns 128 on a git worktree handle,
    remove_sandbox(strict=True) must raise RuntimeError instead of skipping cleanup.
    """
    from olympus.harness import worktree as wt_mod

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    handle = wt_mod.create_sandbox(
        repo,
        label="probe-128-test",
        reuse=False,
        sandbox_root=tmp_path / "sandboxes",
    )
    real_run_git = wt_mod._run_git

    def probe_exits_128(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("rev-parse", "--is-inside-work-tree"):
            return subprocess.CompletedProcess(
                ["git", *args],
                returncode=128,
                stdout="",
                stderr="fatal: dubious ownership in repository",
            )
        return real_run_git(cwd, *args)

    monkeypatch.setattr(wt_mod, "_run_git", probe_exits_128)
    with pytest.raises(
        RuntimeError, match="git rev-parse --is-inside-work-tree failed \\(exit=128\\)"
    ):
        wt_mod.remove_sandbox(handle, strict=True)

    # Restore git and clean up the worktree properly afterwards.
    monkeypatch.setattr(wt_mod, "_run_git", real_run_git)
    wt_mod.remove_sandbox(handle, strict=True)
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_create_sandbox_cleans_up_on_base_exception_after_git_worktree_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-3 #3: BaseException (e.g. KeyboardInterrupt) after git worktree add before
    return must immediately clean up the directory and git worktree registration.
    """
    from olympus.harness import worktree as wt_mod

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    sandbox_root = tmp_path / "sandboxes"
    real_handle_cls = wt_mod.SandboxHandle

    def interrupted_handle(*args: Any, **kwargs: Any) -> Any:
        # Simulate KeyboardInterrupt right after git worktree add succeeded.
        if kwargs.get("is_git_worktree") is True:
            raise KeyboardInterrupt("simulated interrupt after git worktree add")
        return real_handle_cls(*args, **kwargs)

    monkeypatch.setattr(wt_mod, "SandboxHandle", interrupted_handle)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        wt_mod.create_sandbox(
            repo,
            label="interrupt-after-add",
            reuse=False,
            sandbox_root=sandbox_root,
        )

    assert not (sandbox_root / "interrupt-after-add").exists()
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_unborn_head_default_sandbox_root_none_locks_baseline_across_candidates_and_graft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-3 #4: with default sandbox_root=None inside an unborn-HEAD git repo, a mid-race
    first commit must NOT leak into cand_2, graft, or -craft sandboxes.
    """
    from olympus.stages import arena as arena_mod

    repo = tmp_path / "unborn_default_repo"
    repo.mkdir()
    initial_readme = "# Frozen Default-Sandbox Unborn Baseline\n"
    (repo / "calc.py").write_text(
        "def compute(x: int, y: int) -> int:\n    return x - y\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(initial_readme, encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "import unittest\n"
        "import calc\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self) -> None:\n"
        "        self.assertEqual(calc.compute(2, 3), 5)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena unborn HEAD sandbox_root=None",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    real_create = arena_mod.create_sandbox
    seen_readmes: list[tuple[str, str]] = []
    committed_first = False

    def intercept_create(repo_root: Path | str, **kwargs: Any) -> Any:
        nonlocal committed_first
        handle = real_create(repo_root, **kwargs)
        seen_readmes.append(
            (kwargs["label"], (handle.workspace_path / "README.md").read_text(encoding="utf-8"))
        )
        if not committed_first:
            committed_first = True
            # Mutate host repo and create its very first commit right after cand_1 is created!
            (repo / "README.md").write_text("# Host First Commit Mid-Race\n", encoding="utf-8")
            subprocess.run(
                ["git", "add", "calc.py", "README.md", "test_calc.py"],
                cwd=repo,
                check=True,
            )
            subprocess.run(
                ["git", "commit", "-m", "initial commit mid-race"],
                cwd=repo,
                check=True,
                capture_output=True,
            )
        return handle

    monkeypatch.setattr(arena_mod, "create_sandbox", intercept_create)

    def worker(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n",
                encoding="utf-8",
            )
            return "grafted"
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 9.5},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Coerce with int().",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins with int() graft.",
        ).model_dump_json()

    # sandbox_root is intentionally omitted (None -> repo/.olympus/sandboxes).
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=None,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge),
            }
        ),
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert out["route"] == "pass"
    # cand_1, cand_2, -craft, and -arena-graft ALL saw the exact frozen initial unborn README!
    assert len(seen_readmes) == 4
    assert all(text == initial_readme for _label, text in seen_readmes), seen_readmes

    default_sandboxes = repo / ".olympus" / "sandboxes"
    assert not (default_sandboxes / f"{run_id}-arena-base").exists()
    assert not (default_sandboxes / f"{run_id}-arena-cand_1").exists()
    assert not (default_sandboxes / f"{run_id}-arena-cand_2").exists()
    assert not (default_sandboxes / f"{run_id}-arena-graft").exists()
    assert (default_sandboxes / f"{run_id}-craft" / "README.md").read_text(
        encoding="utf-8"
    ) == initial_readme
    assert _git_worktree_paths(repo) == [repo.resolve()]


# ---------------------------------------------------------------------- 10. Round-4 edge fixes


def test_unborn_head_default_sandbox_preserves_graft_through_hygiene_pass(
    tmp_path: Path,
) -> None:
    """Round-4 P1: unborn-HEAD git repo with sandbox_root=None runs arena_race (with graft)
    followed by CraftStage.hygiene_pass; hygiene reuses -craft and sees grafted code intact.
    """
    from olympus.stages.craft import CraftStage

    repo = tmp_path / "unborn_hygiene_repo"
    repo.mkdir()
    (repo / "calc.py").write_text(
        "def compute(x: int, y: int) -> int:\n    return x - y\n",
        encoding="utf-8",
    )
    (repo / "test_calc.py").write_text(
        "import unittest\n"
        "import calc\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_add(self) -> None:\n"
        "        self.assertEqual(calc.compute(2, 3), 5)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    # Intentionally unborn HEAD (no commits).

    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena unborn HEAD -> hygiene retention",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    artifacts_root = tmp_path / "artifacts"
    grafted_code = (
        "def compute(x: int, y: int) -> int:\n"
        "    # grafted helper comment\n"
        "    return int(x) + int(y)\n"
    )
    hygiene_seen_code: list[str] = []

    def worker(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text(grafted_code, encoding="utf-8")
            return "grafted"
        if req.actor == "hephaestus:hygiene":
            hygiene_seen_code.append((req.workspace_path / "calc.py").read_text(encoding="utf-8"))
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n",
                encoding="utf-8",
            )
            return "hygiene ok"
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 8.0, "clarity": 9.5},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Coerce inputs with int().",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins with int() graft.",
        ).model_dump_json()

    drivers_cfg = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="worker",
        reviewer_driver="judge",
    )
    registry = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", worker),
            "judge": _ScriptedDriver("judge", judge),
        }
    )
    arena_stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=None,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    arena_out = arena_stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert arena_out["route"] == "pass"

    craft_stage = CraftStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=None,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    hygiene_out = craft_stage.hygiene_pass(run_id=run_id, state=arena_out)
    assert hygiene_out["route"] == "clean"
    assert hygiene_seen_code == [grafted_code]
    assert (repo / ".olympus" / "sandboxes" / f"{run_id}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n"


def test_mirror_nested_mkdir_enospc_rolls_back_created_parent_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-4 P2: ENOSPC during nested mkdir rolls back already-created shallow parent dirs."""
    import errno

    from olympus.harness.worktree import SandboxHandle, snapshot_sandbox_state
    from olympus.stages import arena as arena_mod

    base_dir = tmp_path / "base_ws"
    src_dir = tmp_path / "src_ws"
    dst_dir = tmp_path / "dst_ws"
    for d in (base_dir, src_dir, dst_dir):
        d.mkdir()
        (d / "keep.py").write_text("v0\n", encoding="utf-8")
    base_baseline = snapshot_sandbox_state(SandboxHandle(base_dir, base_dir, None, False))

    (src_dir / "brand_new" / "deep_child").mkdir(parents=True)
    (src_dir / "brand_new" / "deep_child" / "mod.py").write_text("x = 1\n", encoding="utf-8")

    real_mkdir = Path.mkdir

    def enospc_on_deep_child(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name == "deep_child" and self.parent.name == "brand_new":
            raise OSError(errno.ENOSPC, "No space left on device")
        real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", enospc_on_deep_child)
    with pytest.raises(CraftPause, match="rolled back"):
        arena_mod._mirror_sandbox_changes(
            source_handle=SandboxHandle(base_dir, src_dir, None, False),
            target_handle=SandboxHandle(base_dir, dst_dir, None, False),
            base_baseline=base_baseline,
            allowed_write_scope=["brand_new/deep_child/mod.py"],
            forbidden_globs=[],
            node_name="arena_race",
        )

    assert not (dst_dir / "brand_new").exists()
    assert (dst_dir / "keep.py").read_text(encoding="utf-8") == "v0\n"


# ---------------------------------------------------------------------- 9. Architecture alignment


def test_arena_blind_judge_strips_author_identity_and_withholds_rubric_from_candidates(
    tmp_path: Path,
) -> None:
    """Blind judging withholds model/role/strategy from judge and rubric weights from candidates."""
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena blind judging",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    candidate_prompts: list[tuple[str, str]] = []
    judge_prompts: list[tuple[str, str]] = []
    lock = threading.Lock()

    def build_worker(req: DriverTurnRequest) -> str:
        with lock:
            candidate_prompts.append((req.system_prompt, req.user_prompt))
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "done"

    def blind_judge(req: DriverTurnRequest) -> str:
        judge_prompts.append((req.system_prompt, req.user_prompt))
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
            },
            convergence_mode="single_winner",
            rationale="Both converged on the exact same minimal diff.",
        ).model_dump_json()

    drivers_cfg = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="auto",
        reviewer_driver="judge",
        role_drivers={
            "arena_runner_1": "runner1@secret-model-alpha",
            "arena_runner_2": "runner2@secret-model-beta",
            "arena_judge": "judge@blind-judge-model",
        },
    )
    registry = DriverRegistry(
        {
            "runner1": _ScriptedDriver("runner1", build_worker),
            "runner2": _ScriptedDriver("runner2", build_worker),
            "judge": _ScriptedDriver("judge", blind_judge),
        }
    )
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute to add x and y.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        constraints=["Keep public signature compute(x: int, y: int) -> int unchanged."],
    )
    assert out["route"] == "pass"
    assert len(candidate_prompts) == 2
    for sys_p, usr_p in candidate_prompts:
        # Candidates get explicit worktree boundary & forwarded constraints, NOT private rubric.
        assert f"NEVER modify files under the host checkout `{repo.resolve()}`" in sys_p
        assert "Keep public signature compute(x: int, y: int) -> int unchanged." in usr_p
        assert "ArenaRubric" not in usr_p
        assert "Minimal diff with no bloat" not in usr_p

    assert len(judge_prompts) == 1
    judge_sys, judge_usr = judge_prompts[0]
    assert "Blind Arena Judge" in judge_sys
    # Author, model, role, and strategy hints must never leak into the judge dossier.
    for leaked in (
        "secret-model-alpha",
        "secret-model-beta",
        "arena_runner_1",
        "arena_runner_2",
        "driver=",
        "role=",
        "strategy=",
        "Minimal surgical solution",
        "Clean structural decomposition",
    ):
        assert leaked not in judge_usr
    # Identical eligible diffs signal should be surfaced to prevent hallucinated grafts.
    assert "converged on an identical diff" in judge_usr
    judged_events = [ev for ev in store.list_events(run_id) if ev.event_type == "arena.judged"]
    assert len(judged_events) == 1
    assert set(judged_events[0].payload["presentation_order"]) == {"cand_1", "cand_2"}
    assert judged_events[0].payload["identical_eligible_diffs"] is True


def test_arena_uncapped_max_steps_and_strict_scope_false_end_to_end(tmp_path: Path) -> None:
    """strict_scope=False allows new helper files across promote/graft/hygiene/verify while
    still enforcing forbidden_globs, and max_steps=None/0 leaves turns uncapped.
    """
    from olympus.stages.arena import _normalize_max_steps

    definition = load_workflow("pstack_arena")
    arena_node = next(n for n in definition.nodes if n.name == "arena_race")
    assert arena_node.params.get("strict_scope") is False
    assert arena_node.params.get("max_steps") == -1
    assert _normalize_max_steps(arena_node.params.get("max_steps")) is None

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena strict_scope=False uncapped",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    seen_max_steps: list[int | None] = []

    def worker(req: DriverTurnRequest) -> str:
        seen_max_steps.append(req.max_steps)
        if req.actor == "hephaestus:cand_1":
            # Creates helper.py outside rubric.write_scope=['calc.py'] under strict_scope=False.
            (req.workspace_path / "helper.py").write_text(
                "def add(a: int, b: int) -> int:\n    return a + b\n",
                encoding="utf-8",
            )
            (req.workspace_path / "calc.py").write_text(
                "from helper import add\n\n"
                "def compute(x: int, y: int) -> int:\n    return add(x, y)\n",
                encoding="utf-8",
            )
            return "cand_1 modular"
        if req.actor == "hephaestus:cand_2":
            # Touches forbidden glob secrets/* -> must be rejected even with strict_scope=False.
            (req.workspace_path / "secrets").mkdir(exist_ok=True)
            (req.workspace_path / "secrets" / "key.txt").write_text("nope\n", encoding="utf-8")
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n",
                encoding="utf-8",
            )
            return "cand_2 forbidden"
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "helper_ext.py").write_text(
                "def coerce(v: int) -> int:\n    return int(v)\n",
                encoding="utf-8",
            )
            (req.workspace_path / "helper.py").write_text(
                "from helper_ext import coerce\n\n"
                "def add(a: int, b: int) -> int:\n    return coerce(a) + coerce(b)\n",
                encoding="utf-8",
            )
            return "grafted helper_ext"
        if req.actor == "hephaestus:hygiene":
            return "clean"
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        seen_max_steps.append(req.max_steps)
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.5},
                "cand_2": {"correctness": 2.0, "simplicity": 2.0, "clarity": 2.0},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Coerce inputs with int().",
                    target_files=["helper.py", "helper_ext.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 is clean; cand_2 violated forbidden_globs.",
        ).model_dump_json()

    rubric = _sample_rubric().model_copy(update={"forbidden_globs": ["secrets/*"]})
    drivers_cfg = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="worker",
        reviewer_driver="judge",
    )
    registry = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", worker),
            "judge": _ScriptedDriver("judge", judge),
        }
    )
    sandbox_root = tmp_path / "sandboxes"
    artifacts_root = tmp_path / "artifacts"
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Modularize and fix calc.compute.",
        state={"arena_rubric": rubric.model_dump(mode="json")},
        strict_scope=False,
        max_steps=0,
    )
    assert out["route"] == "pass"
    assert seen_max_steps and all(step is None for step in seen_max_steps)
    by_cid = {c["candidate_id"]: c for c in out["arena_candidates"]}
    assert by_cid["cand_1"]["status"] == "completed"
    assert by_cid["cand_2"]["status"] == "rejected"
    assert set(out["craft_changed_paths"]) == {"calc.py", "helper.py", "helper_ext.py"}
    assert set(out["architect_sketch"]["write_scope"]) >= {"calc.py", "helper.py", "helper_ext.py"}

    # Downstream hygiene_pass and verify_surface promote all modular + grafted files cleanly.
    from olympus.stages.craft import CraftStage

    craft = CraftStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    hygiene_out = craft.hygiene_pass(run_id=run_id, state=out)
    assert hygiene_out["route"] == "clean"
    verify_out = craft.verify_surface(
        run_id=run_id,
        state={**out, **hygiene_out},
        apply_to_workspace=True,
    )
    assert verify_out["route"] == "pass"
    assert (repo / "helper.py").is_file()
    assert (repo / "helper_ext.py").is_file()
    assert not (repo / "secrets").exists()


def test_arena_zero_diff_candidate_cannot_win_or_be_graft_source(tmp_path: Path) -> None:
    """No-op zero-diff candidates cannot win when base tests pass, nor supply grafts."""
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    # Make base tests already pass (typical refactoring scenario).
    (repo / "calc.py").write_text(
        "def compute(x: int, y: int) -> int:\n    return x + y\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "calc.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "already green base"], cwd=repo, check=True, capture_output=True
    )

    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena zero-diff dropout",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:cand_1":
            return "did nothing"
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n",
            encoding="utf-8",
        )
        return "cand_2 refactored"

    def judge_picks_noop(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 10.0, "clarity": 10.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.5, "clarity": 9.0},
            },
            rationale="Improperly picking zero-diff cand_1.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge_picks_noop),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed deterministic validation"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Refactor calc.compute to coerce ints.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )

    # Also ensure grafting from empty-diff cand_1 is rejected.
    run_id_2 = store.create_run(
        title="Arena empty-diff graft rejected",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def judge_grafts_empty(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_2",
            scores={
                "cand_1": {"correctness": 0.0, "simplicity": 0.0, "clarity": 0.0},
                "cand_2": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.5},
            },
            graft_items=[
                ArenaGraftItem(source_candidate_id="cand_1", idea="Nothing to graft"),
            ],
            convergence_mode="winner_plus_graft",
            rationale="Attempt graft from zero-diff candidate.",
        ).model_dump_json()

    stage_2 = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge_grafts_empty),
            }
        ),
    )
    with pytest.raises(CraftPause, match="has an empty diff and cannot be grafted"):
        stage_2.arena_race(
            run_id=run_id_2,
            raw_input="Refactor calc.compute to coerce ints.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_post_verification_diff_gate_rejects_mutating_verification(tmp_path: Path) -> None:
    """Verification commands mutating out-of-scope or forbidden files are caught post-verify."""
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena post-verify DiffGate",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "fixed"

    def mutating_runner(command: str, *, cwd: Path, timeout_s: int = 60) -> tuple[int | None, str]:
        del command, timeout_s
        if "cand_2" in cwd.name:
            (cwd / "README.md").write_text("mutated during verify\n", encoding="utf-8")
        return 0, "OK"

    def judge(req: DriverTurnRequest) -> str:
        assert "diff_gate_error=" in req.user_prompt
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 0.0, "simplicity": 0.0, "clarity": 0.0},
            },
            rationale="cand_2 violated DiffGate during verification.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge),
            }
        ),
        command_runner=mutating_runner,
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        strict_scope=True,
    )
    assert out["route"] == "pass"
    by_cid = {c["candidate_id"]: c for c in out["arena_candidates"]}
    assert by_cid["cand_1"]["status"] == "completed"
    assert by_cid["cand_2"]["status"] == "rejected"
    assert by_cid["cand_2"]["diff_gate_passed"] is False


def test_arena_abort_cancels_active_sibling_handles_and_cleans_worktrees(tmp_path: Path) -> None:
    """Fatal CraftPause in one candidate immediately cancels active sibling turn handles."""
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena sibling cancellation",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    cand2_started = threading.Event()
    cand2_cancelled = threading.Event()
    cancel_reasons: list[str] = []

    class _CancellableHandle:
        @property
        def supports_steer(self) -> bool:
            return False

        def steer(self, guidance: str, *, source: str) -> bool:
            del guidance, source
            return False

        def cancel(self, *, reason: str) -> None:
            cancel_reasons.append(reason)
            cand2_cancelled.set()

    class _BlockingRaceDriver:
        name = "race"

        def run_turn(
            self,
            request: DriverTurnRequest,
            *,
            on_event: Any = None,
            on_handle: Any = None,
        ) -> TurnOutcome:
            del on_event
            if request.actor == "hephaestus:cand_2":
                if on_handle is not None:
                    on_handle(_CancellableHandle())
                cand2_started.set()
                assert cand2_cancelled.wait(timeout=5.0), "sibling handle was never cancelled"
                return TurnOutcome(
                    completed=False,
                    stop_reason="cancelled",
                    final_content="",
                    steps_taken=0,
                    driver_name="race",
                )
            assert cand2_started.wait(timeout=5.0)
            raise CraftPause(
                "arena_race",
                "simulated fatal sandbox isolation error",
                route="blocked",
                pause_kind="blocked",
            )

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="auto",
            reviewer_driver="race",
            role_drivers={"arena_runner": "race@shared-runner"},
        ),
        driver_registry=DriverRegistry({"race": _BlockingRaceDriver()}),
    )

    with pytest.raises(CraftPause, match="simulated fatal sandbox isolation error"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )

    assert cand2_cancelled.is_set()
    assert cancel_reasons and "arena_race_aborted:CraftPause" in cancel_reasons[0]
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_rubric_and_judge_structured_validation_retry_recovers(tmp_path: Path) -> None:
    """Rubric and Judge each get 1 structured validation retry before failing closed."""
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena structured validation retry",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    rubric_calls = 0

    def flaky_architect(req: DriverTurnRequest) -> str:
        nonlocal rubric_calls
        rubric_calls += 1
        if rubric_calls == 1:
            return _sample_rubric().model_copy(
                update={"verification_plan": ["git status --porcelain"]}
            ).model_dump_json()
        assert "[RUBRIC VERIFICATION PLAN INVALID]" in req.user_prompt
        return _sample_rubric().model_dump_json()

    def worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "fixed"

    judge_calls = 0

    def flaky_judge(req: DriverTurnRequest) -> str:
        nonlocal judge_calls
        judge_calls += 1
        if judge_calls == 1:
            return ArenaVerdict(
                winner_id="cand_1",
                scores={
                    "cand_1": {"wrong_id": 10.0, "simplicity": 9.0, "clarity": 9.0},
                    "cand_2": {"wrong_id": 9.0, "simplicity": 8.0, "clarity": 8.5},
                },
                rationale="Typo in criterion_id on first attempt.",
            ).model_dump_json()
        assert "[ARENA VERDICT INVALID]" in req.user_prompt
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.5},
            },
            rationale="Fixed criterion_id on retry.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={
                "architect": "arch",
                "arena_runner": "worker",
                "arena_judge": "judge",
            },
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", flaky_architect),
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", flaky_judge),
            }
        ),
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc.compute.",
        state={},
    )
    assert out["route"] == "pass"
    assert rubric_calls == 2
    assert judge_calls == 2
    assert out["arena_verdict"]["winner_id"] == "cand_1"


def test_arena_structured_shared_retry_budget_and_blind_judge_tool_lockdown(
    tmp_path: Path,
) -> None:
    """Codex R1 F1+F2: schema+validation share 1 retry budget (CraftPause on exhaustion),
    judge enforces disable_tools=True on every attempt, and cand_*.json stays absent during judge.
    """
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    artifacts_root = tmp_path / "artifacts"

    # Sub-case 1: Rubric parse failure exhausts shared retry budget at 2 calls -> CraftPause.
    run_rubric = store.create_run(
        title="Arena rubric parse exhaustion",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    rubric_calls = 0

    def bad_rubric(req: DriverTurnRequest) -> str:
        nonlocal rubric_calls
        del req
        rubric_calls += 1
        return "not valid json {"

    stage_rubric = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="arch",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", bad_rubric),
                "worker": _ScriptedDriver("worker", lambda _r: "ok"),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed structured JSON parsing"):
        stage_rubric.arena_race(run_id=run_rubric, raw_input="Fix calc.", state={})
    assert rubric_calls == 2

    # Sub-case 1b: Rubric semantic exhaustion raises CraftPause before any candidate runs.
    run_rubric_sem = store.create_run(
        title="Arena rubric semantic exhaustion",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sem_rubric_calls = 0
    worker_calls = 0

    def disallowed_rubric(req: DriverTurnRequest) -> str:
        nonlocal sem_rubric_calls
        del req
        sem_rubric_calls += 1
        return _sample_rubric().model_copy(
            update={"verification_plan": ["git status --porcelain"]}
        ).model_dump_json()

    def should_not_run_worker(req: DriverTurnRequest) -> str:
        nonlocal worker_calls
        del req
        worker_calls += 1
        raise AssertionError("Candidates must not launch when rubric validation fails closed")

    stage_rubric_sem = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="arch",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", disallowed_rubric),
                "worker": _ScriptedDriver("worker", should_not_run_worker),
            }
        ),
    )
    with pytest.raises(CraftPause, match="ArenaRubric failed deterministic validation"):
        stage_rubric_sem.arena_race(run_id=run_rubric_sem, raw_input="Fix calc.", state={})
    assert sem_rubric_calls == 2
    assert worker_calls == 0

    # Sub-case 2: Judge fails schema on attempt 1, fails validation on attempt 2 -> stops at 2
    # calls with CraftPause; disable_tools=True on both turns; cand_*.json absent during judge.
    run_judge = store.create_run(
        title="Arena judge shared retry and lockdown",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    judge_disable_tools: list[bool] = []
    cand_json_seen_during_judge: list[bool] = []

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def bad_then_invalid_judge(req: DriverTurnRequest) -> str:
        judge_disable_tools.append(req.disable_tools)
        arena_dir = artifacts_root / run_judge / "arena"
        cand_json_seen_during_judge.append(
            (arena_dir / "cand_1.json").exists() or (arena_dir / "cand_2.json").exists()
        )
        if len(judge_disable_tools) == 1:
            return "{malformed json"
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"wrong_crit": 10.0, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"wrong_crit": 9.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="Invalid criterion ID on retry.",
        ).model_dump_json()

    stage_judge = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", bad_then_invalid_judge),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed deterministic validation"):
        stage_judge.arena_race(
            run_id=run_judge,
            raw_input="Fix calc.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert len(judge_disable_tools) == 2
    assert judge_disable_tools == [True, True]
    assert cand_json_seen_during_judge == [False, False]
    # Persisted for forensics after blind judge exits.
    assert (artifacts_root / run_judge / "arena" / "cand_1.json").is_file()
    assert (artifacts_root / run_judge / "arena" / "cand_2.json").is_file()

    # Sub-case 3: Rerunning the same run_id clears stale cand_*.json before the new blind judge.
    rerun_cand_json_seen: list[bool] = []

    def rerun_judge(req: DriverTurnRequest) -> str:
        assert req.disable_tools is True
        arena_dir = artifacts_root / run_judge / "arena"
        rerun_cand_json_seen.append(
            (arena_dir / "cand_1.json").exists()
            or (arena_dir / "cand_2.json").exists()
            or (arena_dir / "candidates.json").exists()
        )
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
            },
            rationale="cand_1 wins on rerun.",
        ).model_dump_json()

    stage_rerun = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", rerun_judge),
            }
        ),
    )
    rerun_out = stage_rerun.arena_race(
        run_id=run_judge,
        raw_input="Fix calc.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert rerun_out["route"] == "pass"
    assert rerun_cand_json_seen == [False]
    assert all("arena-cand_" not in str(p) for p in _git_worktree_paths(repo))


def test_arena_strict_scope_false_promotes_literal_bracket_paths(tmp_path: Path) -> None:
    """Codex R1 F3: literal paths containing glob metacharacters like [slug] promote cleanly."""
    from olympus.stages.craft import CraftStage
    from olympus.tools.aci import WorkspacePolicy

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena literal bracket path promotion",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        if req.actor == "hephaestus:cand_1":
            route = req.workspace_path / "app" / "[slug]" / "page.tsx"
            route.parent.mkdir(parents=True, exist_ok=True)
            route.write_text("export default function Page() { return null; }\n", encoding="utf-8")
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        assert req.disable_tools is True
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 10.0, "simplicity": 9.5, "clarity": 9.5},
                "cand_2": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.0},
            },
            rationale="cand_1 adds dynamic route cleanly.",
        ).model_dump_json()

    drivers_cfg = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="worker",
        reviewer_driver="judge",
    )
    registry = DriverRegistry(
        {
            "worker": _ScriptedDriver("worker", worker),
            "judge": _ScriptedDriver("judge", judge),
        }
    )
    sandbox_root = tmp_path / "sandboxes"
    artifacts_root = tmp_path / "artifacts"
    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input="Fix calc and add dynamic route.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out["route"] == "pass"
    policy = WorkspacePolicy(allowed_write_scope=out["architect_sketch"]["write_scope"])
    assert policy.allows_relative_path("app/[slug]/page.tsx")
    assert not policy.allows_relative_path("app/s/page.tsx")

    craft = CraftStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=artifacts_root,
        sandbox_root=sandbox_root,
        execution_drivers=drivers_cfg,
        driver_registry=registry,
    )
    verify_out = craft.verify_surface(run_id=run_id, state=out, apply_to_workspace=True)
    assert verify_out["route"] == "pass"
    assert (repo / "app" / "[slug]" / "page.tsx").is_file()


def test_arena_interrupt_during_pool_submit_cancels_first_candidate_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex R1 F4: KeyboardInterrupt on second pool.submit cancels already-running cand_1."""
    from concurrent.futures import ThreadPoolExecutor

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena mid-submit interrupt",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    cand1_started = threading.Event()
    cand1_cancelled = threading.Event()
    cancel_reasons: list[str] = []

    class _Handle:
        @property
        def supports_steer(self) -> bool:
            return False

        def steer(self, guidance: str, *, source: str) -> bool:
            del guidance, source
            return False

        def cancel(self, *, reason: str) -> None:
            cancel_reasons.append(reason)
            cand1_cancelled.set()

    class _WaitDriver:
        name = "waiter"

        def run_turn(
            self,
            request: DriverTurnRequest,
            *,
            on_event: Any = None,
            on_handle: Any = None,
        ) -> TurnOutcome:
            del request, on_event
            if on_handle is not None:
                on_handle(_Handle())
            cand1_started.set()
            assert cand1_cancelled.wait(timeout=5.0), "cand_1 handle was not cancelled on submit"
            return TurnOutcome(
                completed=False,
                stop_reason="cancelled",
                final_content="",
                steps_taken=0,
                driver_name="waiter",
            )

    real_submit = ThreadPoolExecutor.submit
    submit_count = 0

    def interrupting_submit(
        self: ThreadPoolExecutor, fn: Any, /, *args: Any, **kwargs: Any
    ) -> Any:
        nonlocal submit_count
        submit_count += 1
        if submit_count == 2:
            assert cand1_started.wait(timeout=5.0)
            raise KeyboardInterrupt("injected mid-submit interrupt")
        return real_submit(self, fn, *args, **kwargs)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", interrupting_submit)

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="waiter",
            reviewer_driver="waiter",
        ),
        driver_registry=DriverRegistry({"waiter": _WaitDriver()}),
    )
    with pytest.raises(KeyboardInterrupt, match="injected mid-submit interrupt"):
        stage.arena_race(
            run_id=run_id,
            raw_input="Fix calc.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )

    assert cand1_cancelled.is_set()
    assert cancel_reasons and "KeyboardInterrupt" in cancel_reasons[0]
    assert _git_worktree_paths(repo) == [repo.resolve()]


def test_arena_remaps_host_workspace_paths_in_candidate_and_graft_prompts(
    tmp_path: Path,
) -> None:
    """Issue #293: literal host workspace paths in prompts must remap to isolated worktrees."""
    from olympus.stages.arena import _remap_host_workspace_paths

    host_root = tmp_path / "testbed"
    cand_root = tmp_path / "sandboxes" / "run-cand_1"
    sample = (
        f"Workspace: `{host_root}`\n"
        f"Path: `{host_root}/pkg/mod.py`\n"
        f"Unrelated sibling: `{host_root}_extra/other.py`\n"
        f"Nested suffix: `/prefix{host_root}/ignored.py`\n"
    )
    remapped = _remap_host_workspace_paths(sample, host_root, cand_root)
    assert f"Workspace: `{cand_root}`" in remapped
    assert f"Path: `{cand_root}/pkg/mod.py`" in remapped
    assert f"`{host_root}_extra/other.py`" in remapped
    assert f"`/prefix{host_root}/ignored.py`" in remapped

    nested_cand = host_root / ".olympus" / "sandboxes" / "cand_1"
    nested_sample = f"Already: `{nested_cand}/pkg/a.py`; Host: `{host_root}/pkg/b.py`"
    nested_remapped = _remap_host_workspace_paths(nested_sample, host_root, nested_cand)
    assert nested_remapped == f"Already: `{nested_cand}/pkg/a.py`; Host: `{nested_cand}/pkg/b.py`"

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena prompt host-path remap",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    captured_prompts: dict[str, str] = {}

    def worker(req: DriverTurnRequest) -> str:
        captured_prompts[req.actor] = req.user_prompt
        if req.actor == "hephaestus:cand_1":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x + y\n",
                encoding="utf-8",
            )
        elif req.actor in ("hephaestus:cand_2", "hephaestus:arena_graft"):
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return int(x) + int(y)\n",
                encoding="utf-8",
            )
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 9.5, "simplicity": 8.5, "clarity": 9.0},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea=f"Coerce operands with int() in {repo}/calc.py.",
                    target_files=[f"{repo}/calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins with int() graft from cand_2.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge),
            }
        ),
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input=f"Implement `{repo}/calc.py` inside `{repo}`.",
        constraints=[f"Keep `{repo}/test_calc.py` green."],
        state={
            "evidence_brief": _sample_evidence()
            .model_copy(update={"summary": f"Bug in {repo}/calc.py"})
            .model_dump(mode="json"),
            "arena_rubric": _sample_rubric().model_dump(mode="json"),
        },
    )
    assert out["route"] == "pass"
    for actor in ("hephaestus:cand_1", "hephaestus:cand_2", "hephaestus:arena_graft"):
        prompt = captured_prompts[actor]
        assert f"{repo}/calc.py" not in prompt
        assert f"{repo}/test_calc.py" not in prompt
        assert "calc.py" in prompt


def test_arena_rubric_normalizes_host_paths_rejects_missing_tests_and_bounds_steps(
    tmp_path: Path,
) -> None:
    """Issue #293: rubric normalizes host paths in verification_plan, validates existing test
    targets, and bounds exploration when EvidenceBrief is present.
    """
    from olympus.stages.arena import _normalize_verification_command

    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    assert (
        _normalize_verification_command(
            f"pytest -q {repo}/test_calc.py::TestCalc",
            repo,
        )
        == "pytest -q test_calc.py::TestCalc"
    )
    assert (
        _normalize_verification_command(
            f"pytest --rootdir={repo} {repo}/test_calc.py",
            repo,
        )
        == "pytest --rootdir=. test_calc.py"
    )

    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Arena rubric normalization and missing test retry",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    rubric_requests: list[DriverTurnRequest] = []

    def architect(req: DriverTurnRequest) -> str:
        rubric_requests.append(req)
        if len(rubric_requests) == 1:
            # First attempt uses host path AND a non-existent test file outside write_scope.
            return _sample_rubric().model_copy(
                update={
                    "verification_plan": [
                        f"{sys.executable} -m unittest {repo}/test_does_not_exist.py"
                    ]
                }
            ).model_dump_json()
        # Retry switches to the existing host-prefixed test file, which normalizes cleanly.
        return _sample_rubric().model_copy(
            update={"verification_plan": [f"{sys.executable} -m unittest {repo}/test_calc.py"]}
        ).model_dump_json()

    def worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.5, "clarity": 8.5},
            },
            convergence_mode="single_winner",
            rationale="cand_1 wins cleanly.",
        ).model_dump_json()

    stage = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", architect),
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge),
            }
        ),
    )
    out = stage.arena_race(
        run_id=run_id,
        raw_input=f"Fix {repo}/calc.py.",
        state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
    )
    assert out["route"] == "pass"
    assert len(rubric_requests) == 2
    assert rubric_requests[0].disable_tools is True
    assert rubric_requests[0].max_steps == 2
    assert "Existing repository test files (sample):" in rubric_requests[0].user_prompt
    assert "test_calc.py" in rubric_requests[0].user_prompt
    assert "test_does_not_exist.py" in rubric_requests[1].user_prompt
    assert out["arena_rubric"]["verification_plan"] == [
        f"{sys.executable} -m unittest test_calc.py"
    ]


def test_pstack_arena_graph_propagates_uncapped_max_steps_to_candidates(
    tmp_path: Path,
) -> None:
    """Issue #293: build_graph(load_workflow('pstack_arena')) must pass max_steps=None to
    candidates and graft even when WorkflowRuntime.max_steps is 16, while bounding explore.
    """
    repo = tmp_path / "repo"
    _init_demo_repo(repo)
    store = RunStore(tmp_path / "olympus.db")
    run_id = store.create_run(
        title="Graph uncapped arena steps",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    seen_steps: dict[str, int | None] = {}

    def explorer(req: DriverTurnRequest) -> str:
        seen_steps[req.actor] = req.max_steps
        return _sample_evidence().model_dump_json()

    def architect(req: DriverTurnRequest) -> str:
        seen_steps[req.actor] = req.max_steps
        return _sample_rubric().model_dump_json()

    def worker(req: DriverTurnRequest) -> str:
        seen_steps[req.actor] = req.max_steps
        if req.actor in ("hephaestus:cand_1", "hephaestus:cand_2"):
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x + y\n",
                encoding="utf-8",
            )
        return "ok"

    def judge(req: DriverTurnRequest) -> str:
        seen_steps[req.actor] = req.max_steps
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.5, "clarity": 8.5},
            },
            convergence_mode="single_winner",
            rationale="cand_1 wins.",
        ).model_dump_json()

    runtime = WorkflowRuntime(
        store=store,
        workspace_root=repo,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        provider=MockLLMProvider([]),
        max_steps=16,
        apply_to_workspace=True,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"explorer": "explorer", "architect": "architect"},
        ),
        driver_registry=DriverRegistry(
            {
                "explorer": _ScriptedDriver("explorer", explorer),
                "architect": _ScriptedDriver("architect", architect),
                "worker": _ScriptedDriver("worker", worker),
                "judge": _ScriptedDriver("judge", judge),
            }
        ),
    )
    final_state = run_graph(
        build_graph(load_workflow("pstack_arena")),
        {"run_id": run_id, "raw_input": "Fix calc.compute.", "_runtime": runtime},
    )
    assert final_state["route"] == "pass"
    assert seen_steps["prometheus:explore"] == 4
    assert seen_steps["athena:arena_rubric"] == 2
    assert seen_steps["hephaestus:cand_1"] is None
    assert seen_steps["hephaestus:cand_2"] is None
    assert seen_steps["athena:arena_judge"] is None


def test_arena_codex_r1_fixes_pytest_s_graft_staging_and_oserror_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex R1 P1 regressions:
    1) `pytest -s missing.py` flags missing target (only `unittest discover` treats `-s` as value);
    2) optional graft staging RuntimeError falls back cleanly to verified winner;
    3) OSError (e.g. PermissionError writing graft trace) fails closed with CraftPause.
    """
    from olympus.stages.arena import _missing_verification_targets

    repo = tmp_path / "repo"
    _init_demo_repo(repo)

    assert _missing_verification_targets(
        ["pytest", "-s", "test_does_not_exist.py"],
        workspace_root=repo,
        write_scope=["calc.py"],
    ) == ["test_does_not_exist.py"]
    assert (
        _missing_verification_targets(
            ["python", "-m", "unittest", "discover", "-s", "missing_dir.py"],
            workspace_root=repo,
            write_scope=["calc.py"],
        )
        == []
    )

    store = RunStore(tmp_path / "olympus.db")
    sandbox_root = tmp_path / "sandboxes"
    winner_code = "def compute(x: int, y: int) -> int:\n    return x + y\n"

    def judge_with_graft(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.5, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.0, "clarity": 8.5},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Add int() coercion.",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="cand_1 wins with optional graft.",
        ).model_dump_json()

    # Case A: optional graft worktree creation raises RuntimeError -> graceful fallback to winner.
    run_stage_err = store.create_run(
        title="Arena graft worktree create RuntimeError fallback",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(winner_code, encoding="utf-8")
        return "ok"

    stage_a = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", ok_worker),
                "judge": _ScriptedDriver("judge", judge_with_graft),
            }
        ),
    )
    orig_create = stage_a._create_arena_sandbox

    def fail_on_graft_create(
        *, label: str, resolved_base_sha: str | None, sandbox_source_root: Path
    ) -> Any:
        if label.endswith("-arena-graft"):
            raise RuntimeError("injected graft worktree creation failure")
        return orig_create(
            label=label,
            resolved_base_sha=resolved_base_sha,
            sandbox_source_root=sandbox_source_root,
        )

    monkeypatch.setattr(stage_a, "_create_arena_sandbox", fail_on_graft_create)
    out_a = stage_a.arena_race(
        run_id=run_stage_err,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
    )
    assert out_a["route"] == "pass"
    assert (sandbox_root / f"{run_stage_err}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == winner_code
    ev_a = [ev for ev in store.list_events(run_stage_err) if ev.event_type == "arena.grafted"][-1]
    assert ev_a.payload["fallback_to_winner"] is True
    assert "injected graft worktree creation failure" in ev_a.payload["graft_error"]

    # Case B: PermissionError (OSError) during graft turn fails closed with CraftPause.
    run_io_err = store.create_run(
        title="Arena graft trace PermissionError fail-closed",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )

    def perm_error_worker(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            raise PermissionError("cannot write graft.jsonl")
        (req.workspace_path / "calc.py").write_text(winner_code, encoding="utf-8")
        return "ok"

    stage_b = ArenaStage(
        store=store,
        workspace_root=repo,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", perm_error_worker),
                "judge": _ScriptedDriver("judge", judge_with_graft),
            }
        ),
    )
    with pytest.raises(CraftPause, match="Arena graft persistence failed"):
        stage_b.arena_race(
            run_id=run_io_err,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        )
    assert (sandbox_root / f"{run_io_err}-craft" / "calc.py").read_text(
        encoding="utf-8"
    ) == winner_code
    assert not (sandbox_root / f"{run_io_err}-arena-graft").exists()


def test_arena_parse_model_json_recovers_object_after_stray_array() -> None:
    """Issue #297: stray JSON array tokens in prose must not break ArenaRubric parse,
    while top-level arrays wrapping objects are rejected and $schema meta-keys stay stripped.
    """
    from pydantic import ValidationError

    from olympus.stages.arena import _parse_arena_model_json

    rubric_payload = _sample_rubric().model_dump(mode="json")
    rubric_with_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$comment": "generated rubric",
        **rubric_payload,
    }
    rubric_json = json.dumps(rubric_with_schema)
    # Force extract_json_payload to pick the longer stray array first so recovery runs.
    long_stray_array = json.dumps(list(range(250)))
    mixed_output = (
        f"Checking stray list {long_stray_array} before emitting rubric.\n\n{rubric_json}\n"
    )
    parsed = _parse_arena_model_json(mixed_output, ArenaRubric)
    assert [c.criterion_id for c in parsed.criteria] == ["correctness", "simplicity", "clarity"]

    # Top-level JSON array wrapping a valid object must be rejected (no descending into [...]).
    wrapped_array = json.dumps([rubric_payload])
    with pytest.raises(ValidationError):
        _parse_arena_model_json(wrapped_array, ArenaRubric)

    with pytest.raises(ValidationError):
        _parse_arena_model_json("Only a stray list [-1] with no rubric object.", ArenaRubric)


def test_arena_degraded_verification_non_blocking_blind_judge_graft_and_promote(
    tmp_path: Path,
) -> None:
    """Issue #297: under strict_scope=False, when all candidates pass DiffGate with real diffs
    but none exits 0 on rubric.verification_plan, Blind Judge still runs and verify_surface
    promotes the best candidate; graft can upgrade to verified or fall back on fatal crash;
    strict_scope=True remains fail-closed.
    """
    # Sub-case A: full graph E2E with both candidates failing rubric verification -> Blind Judge
    # selects cand_1 and verify_surface(require_commands=False) promotes cand_1 to workspace.
    repo_a = tmp_path / "repo_a"
    _init_demo_repo(repo_a)
    store = RunStore(tmp_path / "olympus.db")
    run_a = store.create_run(
        title="Arena degraded verification graph promote",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    judge_prompts: list[str] = []

    def worker_both_fail_verif(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:cand_1":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x + y + 1\n",
                encoding="utf-8",
            )
        elif req.actor == "hephaestus:cand_2":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return x - y\n",
                encoding="utf-8",
            )
        return "ok"

    def judge_degraded(req: DriverTurnRequest) -> str:
        judge_prompts.append(req.user_prompt)
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 7.5, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 3.0, "simplicity": 8.0, "clarity": 8.0},
            },
            convergence_mode="single_winner",
            rationale="cand_1 is closest to spec under degraded verification.",
        ).model_dump_json()

    artifacts_a = tmp_path / "artifacts_a"
    runtime_a = WorkflowRuntime(
        store=store,
        workspace_root=repo_a,
        artifacts_root=artifacts_a,
        sandbox_root=tmp_path / "sandboxes_a",
        provider=MockLLMProvider([]),
        apply_to_workspace=True,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"explorer": "explorer", "architect": "architect"},
        ),
        driver_registry=DriverRegistry(
            {
                "explorer": _ScriptedDriver(
                    "explorer", lambda _r: _sample_evidence().model_dump_json()
                ),
                "architect": _ScriptedDriver(
                    "architect", lambda _r: _sample_rubric().model_dump_json()
                ),
                "worker": _ScriptedDriver("worker", worker_both_fail_verif),
                "judge": _ScriptedDriver("judge", judge_degraded),
            }
        ),
    )
    final_a = run_graph(
        build_graph(load_workflow("pstack_arena")),
        {"run_id": run_a, "raw_input": "Fix calc.compute.", "_runtime": runtime_a},
    )
    assert final_a["route"] == "pass"
    assert final_a["arena_verdict"]["winner_id"] == "cand_1"
    assert final_a["architect_sketch"] is None
    assert final_a["applied_paths"] == ["calc.py"]
    assert "return x + y + 1" in (repo_a / "calc.py").read_text(encoding="utf-8")
    assert judge_prompts and "rubric verification_plan degraded" in judge_prompts[0]
    summary_a = json.loads((artifacts_a / run_a / "arena" / "summary.json").read_text("utf-8"))
    assert summary_a["verification_degraded"] is True

    # Sub-case B: degraded graft causing fatal syntax/collection crash (exit=2) falls back to
    # winner, while degraded graft fixing verification (exit=0) clears verification_degraded.
    for mode in ("fatal_crash", "fixes_tests"):
        repo_m = tmp_path / f"repo_{mode}"
        _init_demo_repo(repo_m)
        run_m = store.create_run(
            title=f"Arena degraded graft {mode}",
            mode=RunMode.EXECUTION,
            workflow_name="pstack_arena",
        )

        def _make_worker(m: str) -> Any:
            def _w(req: DriverTurnRequest) -> str:
                if req.actor == "hephaestus:arena_graft":
                    if m == "fatal_crash":
                        (req.workspace_path / "calc.py").write_text(
                            "def compute(x: int, y: int) -> int:\n    return (\n",
                            encoding="utf-8",
                        )
                    else:
                        (req.workspace_path / "calc.py").write_text(
                            "def compute(x: int, y: int) -> int:\n    return x + y\n",
                            encoding="utf-8",
                        )
                    return "grafted"
                (req.workspace_path / "calc.py").write_text(
                    "def compute(x: int, y: int) -> int:\n    return x + y + 1\n",
                    encoding="utf-8",
                )
                return "cand"

            return _w

        def _fake_cmd(cmd: str, cwd: Path, timeout_s: int) -> tuple[int, str]:
            del timeout_s
            text = (cwd / "calc.py").read_text(encoding="utf-8")
            # Multi-command verification: cmd1 exits 4 (usage error) for degraded code while
            # cmd2 moves from assertion exit=1 (winner) to fatal syntax exit=2 (broken graft),
            # verifying per-command comparison isn't masked by cmd1's exit=4 (Codex R2 P1).
            if "test_calc.py" in cmd and "check_second" not in cmd:
                if "return x + y\n" in text:
                    return 0, "Ran 1 test OK"
                return 4, "pytest usage error on cmd1"
            if "return (" in text:
                return 2, "ERROR collecting test_calc.py\nSyntaxError: '(' was never closed"
            if "return x + y\n" in text:
                return 0, "Ran 1 test OK"
            return 1, "AssertionError: second check failed"

        def _judge_graft(req: DriverTurnRequest) -> str:
            del req
            return ArenaVerdict(
                winner_id="cand_1",
                scores={
                    "cand_1": {"correctness": 7.5, "simplicity": 9.0, "clarity": 9.0},
                    "cand_2": {"correctness": 7.0, "simplicity": 8.0, "clarity": 8.5},
                },
                graft_items=[
                    ArenaGraftItem(
                        source_candidate_id="cand_2",
                        idea="Remove off-by-one +1.",
                        target_files=["calc.py"],
                    )
                ],
                convergence_mode="winner_plus_graft",
                rationale="Graft fix from cand_2.",
            ).model_dump_json()

        sb_m = tmp_path / f"sandboxes_{mode}"
        art_m = tmp_path / f"artifacts_{mode}"
        stage_m = ArenaStage(
            store=store,
            workspace_root=repo_m,
            provider=MockLLMProvider([]),
            artifacts_root=art_m,
            sandbox_root=sb_m,
            execution_drivers=ExecutionDriversConfig.resolve(
                stage_driver="auto",
                worker_driver="worker",
                reviewer_driver="judge",
            ),
            driver_registry=DriverRegistry(
                {
                    "worker": _ScriptedDriver("worker", _make_worker(mode)),
                    "judge": _ScriptedDriver("judge", _judge_graft),
                }
            ),
            command_runner=_fake_cmd,
        )
        multi_cmd_rubric = _sample_rubric().model_copy(
            update={
                "verification_plan": [
                    "python -m unittest test_calc.py",
                    "python -m unittest test_calc.py -k check_second",
                ]
            }
        )
        out_m = stage_m.arena_race(
            run_id=run_m,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": multi_cmd_rubric.model_dump(mode="json")},
            strict_scope=False,
        )
        assert out_m["route"] == "pass"
        summary_m = json.loads((art_m / run_m / "arena" / "summary.json").read_text("utf-8"))
        craft_code = (sb_m / f"{run_m}-craft" / "calc.py").read_text(encoding="utf-8")
        if mode == "fatal_crash":
            assert summary_m["verification_degraded"] is True
            assert out_m["architect_sketch"] is None
            assert "return x + y + 1" in craft_code
        else:
            assert summary_m["verification_degraded"] is False
            assert out_m["architect_sketch"] is not None
            assert "return x + y\n" in craft_code

    # Sub-case B2: real `python -m unittest` returns exit=1 for both AssertionError and SyntaxError;
    # degraded graft introducing a SyntaxError must still be rejected and winner preserved.
    repo_ut = tmp_path / "repo_real_unittest_syntax"
    _init_demo_repo(repo_ut)
    run_ut = store.create_run(
        title="Arena degraded graft real unittest syntax fallback",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    sb_ut = tmp_path / "sandboxes_real_unittest"
    art_ut = tmp_path / "artifacts_real_unittest"

    def _worker_real_unittest(req: DriverTurnRequest) -> str:
        if req.actor == "hephaestus:arena_graft":
            (req.workspace_path / "calc.py").write_text(
                "def compute(x: int, y: int) -> int:\n    return (\n",
                encoding="utf-8",
            )
            return "broken syntax graft"
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y + 1\n",
            encoding="utf-8",
        )
        return "cand"

    def _judge_real_unittest(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 7.5, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 7.0, "simplicity": 8.0, "clarity": 8.5},
            },
            graft_items=[
                ArenaGraftItem(
                    source_candidate_id="cand_2",
                    idea="Remove off-by-one +1.",
                    target_files=["calc.py"],
                )
            ],
            convergence_mode="winner_plus_graft",
            rationale="Graft fix from cand_2.",
        ).model_dump_json()

    stage_ut = ArenaStage(
        store=store,
        workspace_root=repo_ut,
        provider=MockLLMProvider([]),
        artifacts_root=art_ut,
        sandbox_root=sb_ut,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", _worker_real_unittest),
                "judge": _ScriptedDriver("judge", _judge_real_unittest),
            }
        ),
    )
    out_ut = stage_ut.arena_race(
        run_id=run_ut,
        raw_input="Fix calc.compute.",
        state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out_ut["route"] == "pass"
    assert out_ut["architect_sketch"] is None
    assert "return x + y + 1" in (sb_ut / f"{run_ut}-craft" / "calc.py").read_text(encoding="utf-8")

    # Sub-case C: strict_scope=True still fails closed when zero candidates pass verification.
    repo_strict = tmp_path / "repo_strict"
    _init_demo_repo(repo_strict)
    run_strict = store.create_run(
        title="Arena strict verification fail-closed",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    stage_strict = ArenaStage(
        store=store,
        workspace_root=repo_strict,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "artifacts_strict",
        sandbox_root=tmp_path / "sandboxes_strict",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
        ),
        driver_registry=DriverRegistry(
            {
                "worker": _ScriptedDriver("worker", worker_both_fail_verif),
                "judge": _ScriptedDriver("judge", judge_degraded),
            }
        ),
    )
    with pytest.raises(CraftPause, match="No eligible arena candidates passed DiffGate"):
        stage_strict.arena_race(
            run_id=run_strict,
            raw_input="Fix calc.compute.",
            state={"arena_rubric": _sample_rubric().model_dump(mode="json")},
            strict_scope=True,
        )


def test_arena_bare_criteria_array_retry_and_fallback_recovery(tmp_path: Path) -> None:
    """Issue #299: bare ArenaRubricCriterion arrays trigger explicit retry correction and
    deterministically recover on retry exhaustion without weakening fail-closed behavior
    for unrelated JSON.
    """
    from olympus.stages.arena import (
        _extract_bare_rubric_criteria,
        _recover_rubric_from_raw,
    )

    bare_criteria_payload = [
        {"criterion_id": "correctness", "description": "Matches spec contract", "weight": 3.0},
        {"criterion_id": "simplicity", "description": "Minimal focused diff", "weight": 2.0},
        {"criterion_id": "clarity", "description": "Readable and maintainable", "weight": 1.0},
    ]
    extracted = _extract_bare_rubric_criteria(
        f"Draft criteria:\n```json\n{json.dumps(bare_criteria_payload)}\n```"
    )
    assert extracted is not None
    assert [c.criterion_id for c in extracted] == ["correctness", "simplicity", "clarity"]

    # Wrapped full ArenaRubric object and invalid arrays must NOT match bare criteria.
    assert (
        _extract_bare_rubric_criteria(json.dumps([_sample_rubric().model_dump(mode="json")]))
        is None
    )
    assert _extract_bare_rubric_criteria("[1, 2, 3]") is None
    assert _extract_bare_rubric_criteria(json.dumps(bare_criteria_payload[:2])) is None

    # Deduplication + cap at 6 criteria.
    seven_items = [
        {"criterion_id": f"c{idx}", "description": f"Criterion {idx}", "weight": 1.0}
        for idx in range(1, 8)
    ] + [{"criterion_id": "c1", "description": "Duplicate c1", "weight": 1.0}]
    deduped = _extract_bare_rubric_criteria(json.dumps(seven_items))
    assert deduped is not None
    assert [c.criterion_id for c in deduped] == ["c1", "c2", "c3", "c4", "c5", "c6"]

    # Partial dict missing write_scope / verification_plan recovers with defaults.
    partial_recovered = _recover_rubric_from_raw(
        json.dumps({"criteria": bare_criteria_payload, "summary": "partial rubric"}),
        write_scope=["calc.py"],
        verification_plan=[f"{sys.executable} -m unittest test_calc.py"],
    )
    assert partial_recovered is not None
    partial_rubric, used_fallback_plan = partial_recovered
    assert used_fallback_plan is True
    assert partial_rubric.write_scope == ["calc.py"]
    assert partial_rubric.verification_plan == [f"{sys.executable} -m unittest test_calc.py"]

    def _worker_fix(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def _judge_pick(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.5, "clarity": 8.5},
            },
            convergence_mode="single_winner",
            rationale="cand_1 wins cleanly.",
        ).model_dump_json()

    store = RunStore(tmp_path / "olympus.db")

    # Sub-case A: bare criteria array on attempt 1 -> retry prompt explicitly instructs wrapping
    # under "criteria" + "write_scope" + "verification_plan" -> attempt 2 returns full rubric.
    repo_a = tmp_path / "repo_a"
    _init_demo_repo(repo_a)
    run_a = store.create_run(
        title="Arena bare criteria retry success",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    rubric_reqs_a: list[DriverTurnRequest] = []

    def _arch_retry_fix(req: DriverTurnRequest) -> str:
        rubric_reqs_a.append(req)
        if len(rubric_reqs_a) == 1:
            return json.dumps(bare_criteria_payload)
        return _sample_rubric().model_dump_json()

    stage_a = ArenaStage(
        store=store,
        workspace_root=repo_a,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_a",
        sandbox_root=tmp_path / "sb_a",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", _arch_retry_fix),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    out_a = stage_a.arena_race(
        run_id=run_a,
        raw_input="Fix calc.compute.",
        state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out_a["route"] == "pass"
    assert len(rubric_reqs_a) == 2
    assert "bare JSON array" in rubric_reqs_a[1].user_prompt
    assert '"write_scope"' in rubric_reqs_a[1].user_prompt

    # Sub-case B: bare criteria array on attempt 1 AND garbled output on attempt 2 -> recovers
    # valid criteria from attempt 1 with repo-grounded write_scope and existing test command.
    repo_b = tmp_path / "repo_b"
    _init_demo_repo(repo_b)
    run_b = store.create_run(
        title="Arena bare criteria exhausted fallback",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    rubric_calls_b = 0

    def _arch_persistent_bare(req: DriverTurnRequest) -> str:
        nonlocal rubric_calls_b
        del req
        rubric_calls_b += 1
        if rubric_calls_b == 1:
            return json.dumps(bare_criteria_payload)
        return "Sorry, I still could not format the JSON object."

    stage_b = ArenaStage(
        store=store,
        workspace_root=repo_b,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_b",
        sandbox_root=tmp_path / "sb_b",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", _arch_persistent_bare),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    out_b = stage_b.arena_race(
        run_id=run_b,
        raw_input="Fix calc.compute.",
        state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out_b["route"] == "pass"
    assert rubric_calls_b == 2
    assert out_b["arena_rubric"]["write_scope"] == ["calc.py", "test_calc.py"]
    assert any("test_calc.py" in cmd for cmd in out_b["arena_rubric"]["verification_plan"])

    # Sub-case C: unrelated bare JSON array ([1, 2, 3]) still fails closed with CraftPause.
    repo_c = tmp_path / "repo_c"
    _init_demo_repo(repo_c)
    run_c = store.create_run(
        title="Arena non-criteria array fail closed",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    stage_c = ArenaStage(
        store=store,
        workspace_root=repo_c,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_c",
        sandbox_root=tmp_path / "sb_c",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: "[1, 2, 3]"),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed structured JSON parsing"):
        stage_c.arena_race(
            run_id=run_c,
            raw_input="Fix calc.compute.",
            state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
            strict_scope=False,
        )


def test_arena_rubric_missing_test_path_degrades_only_under_strict_scope_false(
    tmp_path: Path,
) -> None:
    """Issue #299: under strict_scope=False, missing verification_plan test targets degrade to
    an existing discovered test command (or empty degraded verification when no tests exist),
    while disallowed commands and strict_scope=True remain strictly fail-closed.
    """
    store = RunStore(tmp_path / "olympus.db")

    def _worker_fix(req: DriverTurnRequest) -> str:
        (req.workspace_path / "calc.py").write_text(
            "def compute(x: int, y: int) -> int:\n    return x + y\n",
            encoding="utf-8",
        )
        return "ok"

    def _judge_pick(req: DriverTurnRequest) -> str:
        del req
        return ArenaVerdict(
            winner_id="cand_1",
            scores={
                "cand_1": {"correctness": 9.5, "simplicity": 9.0, "clarity": 9.0},
                "cand_2": {"correctness": 9.0, "simplicity": 8.5, "clarity": 8.5},
            },
            convergence_mode="single_winner",
            rationale="cand_1 wins cleanly.",
        ).model_dump_json()

    # Sub-case A: strict_scope=False + existing test file -> missing test path degrades cleanly
    # to discovered existing test (without carrying stale -k flags) and completes end-to-end.
    repo_a = tmp_path / "repo_a"
    _init_demo_repo(repo_a)
    run_a = store.create_run(
        title="Arena missing test fallback to existing test",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    missing_rubric_json = _sample_rubric().model_copy(
        update={
            "verification_plan": [
                f"{sys.executable} -m unittest test/cmd/develop/test_stub_generator.py"
            ]
        }
    ).model_dump_json()
    stage_a = ArenaStage(
        store=store,
        workspace_root=repo_a,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_a",
        sandbox_root=tmp_path / "sb_a",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: missing_rubric_json),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    out_a = stage_a.arena_race(
        run_id=run_a,
        raw_input="Fix calc.compute.",
        state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out_a["route"] == "pass"
    assert out_a["arena_rubric"]["verification_plan"] == [
        f"{sys.executable} -m unittest test_calc.py"
    ]
    assert out_a["architect_sketch"] is not None

    # Sub-case B: strict_scope=False + ZERO existing test files -> degrades to empty effective
    # verification commands, Blind Judge still selects winner, and verify_surface promotes it.
    repo_b = tmp_path / "repo_b"
    _init_demo_repo(repo_b)
    (repo_b / "test_calc.py").unlink()
    subprocess.run(["git", "add", "-A"], cwd=repo_b, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "remove tests"],
        cwd=repo_b,
        check=True,
        capture_output=True,
    )
    run_b = store.create_run(
        title="Arena missing test fallback with zero repo tests",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    worker_prompts_b: list[str] = []

    def _worker_record_b(req: DriverTurnRequest) -> str:
        worker_prompts_b.append(req.user_prompt)
        return _worker_fix(req)

    art_b = tmp_path / "art_b"
    sb_b = tmp_path / "sb_b"
    drivers_b = ExecutionDriversConfig.resolve(
        stage_driver="auto",
        worker_driver="worker",
        reviewer_driver="judge",
        role_drivers={"architect": "arch"},
    )
    reg_b = DriverRegistry(
        {
            "arch": _ScriptedDriver("arch", lambda _r: missing_rubric_json),
            "worker": _ScriptedDriver("worker", _worker_record_b),
            "judge": _ScriptedDriver("judge", _judge_pick),
        }
    )
    stage_b = ArenaStage(
        store=store,
        workspace_root=repo_b,
        provider=MockLLMProvider([]),
        artifacts_root=art_b,
        sandbox_root=sb_b,
        execution_drivers=drivers_b,
        driver_registry=reg_b,
    )
    out_b = stage_b.arena_race(
        run_id=run_b,
        raw_input="Fix calc.compute.",
        state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out_b["route"] == "pass"
    assert out_b["architect_sketch"] is None
    assert worker_prompts_b and all("Verification commands: []" in p for p in worker_prompts_b)

    from olympus.stages.craft import CraftStage

    craft_b = CraftStage(
        store=store,
        workspace_root=repo_b,
        provider=MockLLMProvider([]),
        artifacts_root=art_b,
        sandbox_root=sb_b,
        execution_drivers=drivers_b,
        driver_registry=reg_b,
    )
    verify_out_b = craft_b.verify_surface(
        run_id=run_b,
        state=out_b,
        apply_to_workspace=True,
        require_commands=False,
    )
    assert verify_out_b["route"] == "pass"
    assert "return x + y" in (repo_b / "calc.py").read_text(encoding="utf-8")

    # Sub-case C: disallowed command under strict_scope=False still fails closed with CraftPause.
    repo_c = tmp_path / "repo_c"
    _init_demo_repo(repo_c)
    run_c = store.create_run(
        title="Arena disallowed command still fails closed",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    disallowed_json = _sample_rubric().model_copy(
        update={"verification_plan": ["git status --porcelain"]}
    ).model_dump_json()
    stage_c = ArenaStage(
        store=store,
        workspace_root=repo_c,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_c",
        sandbox_root=tmp_path / "sb_c",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: disallowed_json),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed deterministic validation"):
        stage_c.arena_race(
            run_id=run_c,
            raw_input="Fix calc.compute.",
            state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
            strict_scope=False,
        )

    # Sub-case D: strict_scope=True still fails closed on missing test paths.
    repo_d = tmp_path / "repo_d"
    _init_demo_repo(repo_d)
    run_d = store.create_run(
        title="Arena strict_scope=True missing test fails closed",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    stage_d = ArenaStage(
        store=store,
        workspace_root=repo_d,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_d",
        sandbox_root=tmp_path / "sb_d",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: missing_rubric_json),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed deterministic validation"):
        stage_d.arena_race(
            run_id=run_d,
            raw_input="Fix calc.compute.",
            state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
            strict_scope=True,
        )

    # Sub-case E (Codex R1 P1 #1): malformed non-missing verification_plan (e.g. string
    # "git status --porcelain") must NOT be overwritten by fallback defaults -> fails closed.
    repo_e = tmp_path / "repo_e"
    _init_demo_repo(repo_e)
    run_e = store.create_run(
        title="Arena malformed string verification_plan fails closed",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    malformed_plan_json = json.dumps(
        {
            "criteria": [c.model_dump(mode="json") for c in _sample_rubric().criteria],
            "write_scope": ["calc.py"],
            "verification_plan": "git status --porcelain",
            "summary": "bad string plan",
        }
    )
    stage_e = ArenaStage(
        store=store,
        workspace_root=repo_e,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_e",
        sandbox_root=tmp_path / "sb_e",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: malformed_plan_json),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    with pytest.raises(CraftPause, match="failed structured JSON parsing"):
        stage_e.arena_race(
            run_id=run_e,
            raw_input="Fix calc.compute.",
            state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
            strict_scope=False,
        )

    # Sub-case F (Codex R1 P1 #2): pytest-style functional test file must select pytest runner
    # instead of python -m unittest (which would run 0 tests), even when model proposed unittest.
    repo_f = tmp_path / "repo_f"
    _init_demo_repo(repo_f)
    (repo_f / "test_calc.py").write_text(
        "from calc import compute\n\n\n"
        "def test_compute_add() -> None:\n    assert compute(2, 3) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=repo_f, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "switch test_calc to pytest function"],
        cwd=repo_f,
        check=True,
        capture_output=True,
    )
    run_f = store.create_run(
        title="Arena pytest-style existing test selects pytest runner",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    stage_f = ArenaStage(
        store=store,
        workspace_root=repo_f,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_f",
        sandbox_root=tmp_path / "sb_f",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: missing_rubric_json),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    out_f = stage_f.arena_race(
        run_id=run_f,
        raw_input="Fix calc.compute.",
        state={"evidence_brief": _sample_evidence().model_dump(mode="json")},
        strict_scope=False,
    )
    assert out_f["route"] == "pass"
    chosen_plan_f = out_f["arena_rubric"]["verification_plan"]
    assert len(chosen_plan_f) == 1
    assert "pytest" in chosen_plan_f[0] and "test_calc.py" in chosen_plan_f[0]
    assert "unittest" not in chosen_plan_f[0]

    # Sub-case G (Codex R1 P1 #3): strict_scope=True with zero repo test files recovers a
    # partial rubric missing ONLY write_scope when scope_paths is supplied and verification_plan
    # is already valid (e.g. ruff check calc.py).
    repo_g = tmp_path / "repo_g"
    _init_demo_repo(repo_g)
    (repo_g / "test_calc.py").unlink()
    subprocess.run(["git", "add", "-A"], cwd=repo_g, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "remove tests for strict partial recovery"],
        cwd=repo_g,
        check=True,
        capture_output=True,
    )
    run_g = store.create_run(
        title="Arena strict partial rubric missing only write_scope",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_arena",
    )
    missing_scope_only_json = json.dumps(
        {
            "criteria": [c.model_dump(mode="json") for c in _sample_rubric().criteria],
            "verification_plan": ["ruff check --no-cache calc.py"],
            "summary": "missing write_scope only",
        }
    )
    stage_g = ArenaStage(
        store=store,
        workspace_root=repo_g,
        provider=MockLLMProvider([]),
        artifacts_root=tmp_path / "art_g",
        sandbox_root=tmp_path / "sb_g",
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="worker",
            reviewer_driver="judge",
            role_drivers={"architect": "arch"},
        ),
        driver_registry=DriverRegistry(
            {
                "arch": _ScriptedDriver("arch", lambda _r: missing_scope_only_json),
                "worker": _ScriptedDriver("worker", _worker_fix),
                "judge": _ScriptedDriver("judge", _judge_pick),
            }
        ),
    )
    out_g = stage_g.arena_race(
        run_id=run_g,
        raw_input="Fix calc.compute.",
        state={},
        scope_paths=["calc.py"],
        strict_scope=True,
    )
    assert out_g["route"] == "pass"
    assert out_g["arena_rubric"]["write_scope"] == ["calc.py"]
    assert out_g["arena_rubric"]["verification_plan"] == ["ruff check --no-cache calc.py"]
