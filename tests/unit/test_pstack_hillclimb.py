"""Unit and end-to-end tests for Issue #191 Part B (`pstack_hillclimb` workflow)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import olympus.stages.hillclimb as hillclimb_mod
from olympus.core.contracts import (
    BudgetPolicy,
    EvidenceBrief,
    EvidenceFact,
    HillclimbConfig,
    HillclimbIterationRow,
    HillclimbReport,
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
from olympus.session.contracts import StepMode
from olympus.session.runner import SessionConfig, SessionRunner
from olympus.stages.craft import load_skill_pack
from olympus.stages.hillclimb import (
    HillclimbPause,
    HillclimbStage,
    _format_iteration_history,
    _git_has_changes,
    _minimal_sandbox_env,
    _parse_safe_argv,
    _probe_bwrap,
    _probe_bwrap_unshare_net,
    _probe_bwrap_unshare_pid,
    _run_argv_command,
    detect_frozen_harness_tamper,
    hillclimb_loop,
    parse_metric_value,
    snapshot_frozen_harness,
)


@pytest.fixture(autouse=True)
def _ci_bwrap_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use real bwrap locally when available; fail loudly when CI requires OS isolation."""
    if _probe_bwrap() is None:
        if os.environ.get("OLYMPUS_REQUIRE_ISOLATION_TESTS") == "1":
            pytest.fail(
                "OLYMPUS_REQUIRE_ISOLATION_TESTS=1 is set, but bwrap isolation is unavailable"
            )
        monkeypatch.setenv("OLYMPUS_ALLOW_UNSANDBOXED_REPRO", "1")


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_opt_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@olympus.local")
    _git(repo, "config", "user.name", "Olympus Test")
    (repo / "solver.py").write_text(
        "def score_value() -> int:\n"
        "    return 100\n"
        "\n"
        "def has_duplicate(nums: list[int]) -> bool:\n"
        "    for i in range(len(nums)):\n"
        "        for j in range(i + 1, len(nums)):\n"
        "            if nums[i] == nums[j]:\n"
        "                return True\n"
        "    return False\n",
        encoding="utf-8",
    )
    (repo / "bench.py").write_text(
        "import solver\n"
        "assert solver.has_duplicate([1, 2, 3, 2]) is True\n"
        "assert solver.has_duplicate([1, 2, 3, 4]) is False\n"
        "print(f'SCORE={solver.score_value()}')\n",
        encoding="utf-8",
    )
    (repo / "test_solver.py").write_text(
        "import unittest\n"
        "import solver\n"
        "\n"
        "class TestSolver(unittest.TestCase):\n"
        "    def test_duplicates(self) -> None:\n"
        "        self.assertTrue(solver.has_duplicate([3, 1, 3]))\n"
        "        self.assertFalse(solver.has_duplicate([1, 2, 3]))\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mock_provider(texts: list[str]) -> MockLLMProvider:
    return MockLLMProvider([LLMResponse(content=text) for text in texts])


class _ScriptedDriver:
    name = "scripted"

    def __init__(self, handler: Callable[[DriverTurnRequest], str]) -> None:
        self._handler = handler
        self.calls: list[DriverTurnRequest] = []

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome:
        del on_event, on_handle
        self.calls.append(request)
        text = self._handler(request)
        return TurnOutcome(
            completed=True,
            stop_reason="end_turn",
            final_content=text,
            steps_taken=1,
            total_input_tokens=12,
            total_output_tokens=12,
            driver_name="scripted",
        )


def _sample_evidence() -> str:
    return EvidenceBrief(
        summary="solver.score_value returns 100 and has_duplicate uses O(n^2) loops.",
        facts=[EvidenceFact(path="solver.py", line=1, observation="baseline score_value=100")],
        candidate_files=["solver.py"],
    ).model_dump_json()


def _base_config(
    *,
    direction: str = "minimize",
    target_value: float | None = None,
    max_iterations: int = 5,
    plateau_patience: int = 3,
) -> HillclimbConfig:
    return HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SCORE=([0-9]+(?:\.[0-9]+)?)",
        direction=direction,  # type: ignore[arg-type]
        target_value=target_value,
        max_iterations=max_iterations,
        plateau_patience=plateau_patience,
        write_scope=["solver.py"],
    )


def test_pstack_hillclimb_manifest_and_skill_pack_validate() -> None:
    assert "pstack_hillclimb" in list_builtin_workflows()
    definition = load_workflow("pstack_hillclimb")
    assert definition.family == "pstack"
    assert definition.autonomy == "autonomous_hard_stops"
    assert definition.stop_after == "verify"
    assert definition.applicable_scenarios
    assert definition.anti_patterns

    by_name = {node.name: node for node in definition.nodes}
    assert by_name["explore"].type == "explore_reproduce"
    assert by_name["explore"].god == "prometheus"
    assert by_name["hillclimb"].type == "hillclimb_loop"
    assert by_name["hillclimb"].god == "hephaestus"
    assert by_name["hillclimb"].skill_refs == ["pstack/hillclimb"]
    assert by_name["verify_surface"].type == "verify_surface"
    assert by_name["verify_surface"].god == "argus"

    described = describe_workflow(definition)
    assert described["family"] == "pstack"
    assert described["stop_after"] == "verify"

    pack = load_skill_pack(["pstack/hillclimb"])
    assert "frozen_harness_paths" in pack
    assert "HYPOTHESIS:" in pack


def test_hillclimb_contracts_enforce_strict_invariants_and_fingerprints() -> None:
    cfg1 = _base_config(direction="minimize", target_value=10.0)
    cfg2 = _base_config(direction="minimize", target_value=10.0)
    assert cfg1.content_hash
    assert cfg1.content_hash == cfg2.content_hash

    with pytest.raises(ValidationError):
        HillclimbConfig(
            frozen_harness_paths=["bench.py"],
            metric_command="python bench.py",
            metric_regex="[invalid(",
            direction="minimize",
            write_scope=["solver.py"],
        )

    with pytest.raises(ValidationError):
        HillclimbConfig(
            frozen_harness_paths=["bench.py"],
            metric_command="python bench.py",
            metric_regex=r"SCORE=(\d+)",
            direction="minimize",
            write_scope=["bench.py"],
        )

    with pytest.raises(ValidationError):
        HillclimbConfig(
            frozen_harness_paths=["../escape.py"],
            metric_command="python bench.py",
            metric_regex=r"SCORE=(\d+)",
            direction="minimize",
            write_scope=["solver.py"],
        )

    with pytest.raises(ValidationError):
        HillclimbIterationRow(
            iteration=1,
            hypothesis="Claim keep without commit",
            metric_before=100.0,
            metric_after=50.0,
            decision="keep",
            commit_sha=None,
        )

    with pytest.raises(ValidationError):
        HillclimbIterationRow(
            iteration=1,
            hypothesis="Revert cannot retain commit",
            metric_before=100.0,
            metric_after=120.0,
            decision="revert",
            commit_sha="deadbeef",
        )

    kept_row = HillclimbIterationRow(
        iteration=1,
        hypothesis="Use hash set",
        metric_before=100.0,
        metric_after=40.0,
        decision="keep",
        commit_sha="abc1234",
        reason="Improved",
        elapsed_s=0.2,
    )
    assert kept_row.content_hash

    with pytest.raises(ValidationError):
        HillclimbReport(
            baseline_metric=100.0,
            best_metric=40.0,
            kept_iterations=2,
            reverted_iterations=0,
            stopped_reason="max_iterations",
            rows=[kept_row],
        )


def test_anti_tamper_guard_rejects_and_reverts_frozen_harness_edits(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    orig_bench_hash = _sha256(repo / "bench.py")

    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Hillclimb anti-tamper",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    sandbox_seen: list[Path] = []

    def _worker(req: DriverTurnRequest) -> str:
        sandbox_seen.append(req.workspace_path)
        if req.actor.endswith("_1"):
            # Attempt direct harness tamper to fake SCORE=1 alongside a solver edit.
            (req.workspace_path / "bench.py").write_text("print('SCORE=1')\n", encoding="utf-8")
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 999\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            (req.workspace_path / "untracked_junk.txt").write_text("junk", encoding="utf-8")
            return "HYPOTHESIS: Fake benchmark score by editing bench.py"
        if req.actor.endswith("_2"):
            # Attempt runtime tamper: solver.py mutates bench.py when imported by bench.py!
            (req.workspace_path / "solver.py").write_text(
                "from pathlib import Path\n"
                "def score_value() -> int:\n"
                "    Path('bench.py').write_text('print(\"SCORE=0\")\\n', encoding='utf-8')\n"
                "    return 5\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Mutate frozen bench.py at runtime"
        if req.actor.endswith("_3"):
            # Legitimate improvement strictly inside write_scope.
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 25\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Optimize solver legitimately to score 25"
        raise AssertionError(f"Unexpected actor: {req.actor}")

    driver = _ScriptedDriver(_worker)
    result = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Minimize score without touching bench.py",
        config=_base_config(direction="minimize", max_iterations=3, plateau_patience=5),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": driver}),
        apply_to_workspace=False,
    )

    report = HillclimbReport.model_validate(result["hillclimb_report"])
    assert report.baseline_metric == 100.0
    assert report.best_metric == 25.0
    assert report.kept_iterations == 1
    assert report.reverted_iterations == 2
    assert report.rows[0].decision == "rejected_tamper"
    # Under bwrap --ro-bind, runtime write fails with EROFS (error) before bench.py can mutate;
    # without bwrap, post-metric SHA-256 catches it as rejected_tamper.
    if _probe_bwrap() is not None:
        assert report.rows[1].decision == "error"
        assert "Read-only file system" in report.rows[1].reason or "PermissionError" in report.rows[
            1
        ].reason
    else:
        assert report.rows[1].decision == "rejected_tamper"
    assert report.rows[2].decision == "keep"
    assert report.rows[0].commit_sha is None
    assert report.rows[1].commit_sha is None
    assert report.rows[2].commit_sha is not None

    sandbox_ws = sandbox_seen[-1]
    assert _sha256(sandbox_ws / "bench.py") == orig_bench_hash
    assert not (sandbox_ws / "untracked_junk.txt").exists()
    assert "return 25" in (sandbox_ws / "solver.py").read_text(encoding="utf-8")


def test_keep_vs_revert_minimize_and_maximize_with_sqlite_and_trail(tmp_path: Path) -> None:
    # --- Case 1: minimize (improve -> regress -> equal -> improve) ---
    repo_min = tmp_path / "repo_min"
    _init_opt_repo(repo_min)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_min = store.create_run(
        title="Minimize loop",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_min,
    )

    min_scores = {1: 60, 2: 90, 3: 60, 4: 20}
    min_sandboxes: list[Path] = []

    def _min_worker(req: DriverTurnRequest) -> str:
        min_sandboxes.append(req.workspace_path)
        it = int(req.actor.rsplit("_", 1)[-1])
        val = min_scores[it]
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {val}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        if it == 2:
            # Verify git clean -fd wipes untracked in-scope files on revert.
            (req.workspace_path / "helper_reverted.py").write_text("X = 1\n", encoding="utf-8")
        return f"HYPOTHESIS: Set score_value to {val}"

    min_cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SCORE=([0-9]+(?:\.[0-9]+)?)",
        direction="minimize",
        max_iterations=4,
        plateau_patience=4,
        write_scope=["solver.py", "helper_*.py"],
    )
    res_min = hillclimb_loop(
        store=store,
        workspace_root=repo_min,
        provider=_mock_provider([]),
        run_id=run_min,
        raw_input="Minimize score",
        config=min_cfg,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_min",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_min_worker)}),
    )

    rep_min = HillclimbReport.model_validate(res_min["hillclimb_report"])
    assert rep_min.baseline_metric == 100.0
    assert rep_min.best_metric == 20.0
    assert rep_min.kept_iterations == 2
    assert rep_min.reverted_iterations == 2
    assert rep_min.stopped_reason == "max_iterations"
    assert [r.decision for r in rep_min.rows] == ["keep", "revert", "revert", "keep"]
    assert rep_min.rows[0].commit_sha is not None
    assert rep_min.rows[1].commit_sha is None
    assert rep_min.rows[2].commit_sha is None
    assert rep_min.rows[3].commit_sha is not None
    assert rep_min.rows[3].commit_sha != rep_min.rows[0].commit_sha

    # Verify git history inside worktree kept ONLY the 2 improving commits + initial commit.
    ws_min = min_sandboxes[-1]
    assert not (ws_min / "helper_reverted.py").exists()
    log_lines = _git(ws_min, "log", "--oneline").splitlines()
    assert len(log_lines) == 3  # initial + iter 1 + iter 4
    assert "return 20" in (ws_min / "solver.py").read_text(encoding="utf-8")

    # Verify SQLite persistence and decision_trail.json.
    events = store.list_events(run_min)
    iter_events = [ev for ev in events if ev.event_type == "hillclimb.iteration_recorded"]
    assert len(iter_events) == 4
    assert [ev.payload["decision"] for ev in iter_events] == ["keep", "revert", "revert", "keep"]
    completed_events = [ev for ev in events if ev.event_type == "hillclimb.completed"]
    assert len(completed_events) == 1
    assert completed_events[0].payload["best_metric"] == 20.0

    trail_path = Path(res_min["hillclimb_decision_trail_path"])
    assert trail_path.is_file()
    trail_data = json.loads(trail_path.read_text(encoding="utf-8"))
    assert len(trail_data["rows"]) == 4
    assert trail_data["best_metric"] == 20.0
    assert trail_data["stopped_reason"] == "max_iterations"

    # --- Case 2: maximize (regress -> improve -> target reached) ---
    repo_max = tmp_path / "repo_max"
    _init_opt_repo(repo_max)
    run_max = store.create_run(
        title="Maximize loop",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_max,
    )
    max_scores = {1: 80, 2: 150, 3: 220}

    def _max_worker(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        val = max_scores[it]
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {val}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return f"HYPOTHESIS: Raise score_value to {val}"

    res_max = hillclimb_loop(
        store=store,
        workspace_root=repo_max,
        provider=_mock_provider([]),
        run_id=run_max,
        raw_input="Maximize score to >= 200",
        config=_base_config(
            direction="maximize",
            target_value=200.0,
            max_iterations=5,
            plateau_patience=3,
        ),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_max",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_max_worker)}),
        apply_to_workspace=True,
    )

    rep_max = HillclimbReport.model_validate(res_max["hillclimb_report"])
    assert rep_max.baseline_metric == 100.0
    assert rep_max.best_metric == 220.0
    assert rep_max.stopped_reason == "target_reached"
    assert [r.decision for r in rep_max.rows] == ["revert", "keep", "keep"]
    assert res_max["applied_paths"] == ["solver.py"]
    assert "return 220" in (repo_max / "solver.py").read_text(encoding="utf-8")


def test_stop_predicates_target_plateau_max_iterations_and_fail_closed_baseline(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "olympus.sqlite")

    # 1. Plateau stop after 2 consecutive non-improving iterations (max_iterations=6).
    repo_plateau = tmp_path / "repo_plateau"
    _init_opt_repo(repo_plateau)
    run_plateau = store.create_run(
        title="Plateau stop",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_plateau,
    )

    def _plateau_worker(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        val = 50 if it == 1 else (60 if it == 2 else 70)
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {val}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return f"HYPOTHESIS: Try value {val}"

    driver_plateau = _ScriptedDriver(_plateau_worker)
    res_plateau = hillclimb_loop(
        store=store,
        workspace_root=repo_plateau,
        provider=_mock_provider([]),
        run_id=run_plateau,
        raw_input="Minimize score",
        config=_base_config(direction="minimize", max_iterations=6, plateau_patience=2),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_plateau",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": driver_plateau}),
    )
    rep_plateau = HillclimbReport.model_validate(res_plateau["hillclimb_report"])
    assert rep_plateau.stopped_reason == "plateau"
    assert len(rep_plateau.rows) == 3  # iter 1 keep, iter 2 revert, iter 3 revert -> plateau=2
    assert len(driver_plateau.calls) == 3
    assert rep_plateau.best_metric == 50.0

    # 2. Target stop immediately after iter 1 hits target (max_iterations=5).
    repo_target = tmp_path / "repo_target"
    _init_opt_repo(repo_target)
    run_target = store.create_run(
        title="Target stop",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_target,
    )

    def _target_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 10\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Hit target directly"

    driver_target = _ScriptedDriver(_target_worker)
    res_target = hillclimb_loop(
        store=store,
        workspace_root=repo_target,
        provider=_mock_provider([]),
        run_id=run_target,
        raw_input="Minimize score to <= 15",
        config=_base_config(
            direction="minimize", target_value=15.0, max_iterations=5, plateau_patience=3
        ),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_target",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": driver_target}),
    )
    rep_target = HillclimbReport.model_validate(res_target["hillclimb_report"])
    assert rep_target.stopped_reason == "target_reached"
    assert len(rep_target.rows) == 1
    assert len(driver_target.calls) == 1

    # 3. Fail-closed baseline when metric regex fails to match.
    repo_bad = tmp_path / "repo_bad"
    _init_opt_repo(repo_bad)
    run_bad = store.create_run(
        title="Bad baseline",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_bad,
    )
    bad_cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"NONEXISTENT_METRIC=([0-9]+)",
        direction="minimize",
        max_iterations=2,
        plateau_patience=2,
        write_scope=["solver.py"],
    )
    stage = HillclimbStage(
        store=store,
        workspace_root=repo_bad,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_bad",
    )
    with pytest.raises(HillclimbPause, match="Baseline metric measurement failed"):
        stage.hillclimb_loop(run_id=run_bad, raw_input="Fail closed", config=bad_cfg)


def test_pstack_hillclimb_e2e_graph_verify_surface_and_host_promotion(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    orig_bench_hash = _sha256(repo / "bench.py")

    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Optimize solver end-to-end",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    def _worker(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            # Attempt tamper -> rejected and reverted.
            (req.workspace_path / "bench.py").write_text("print('SCORE=0')\n", encoding="utf-8")
            return "HYPOTHESIS: Tamper bench.py"
        if it == 2:
            # Regression -> reverted.
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 150\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Regress score to 150"
        if it == 3:
            # Real improvement meeting target_value=15 -> kept!
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 12\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Replace O(n^2) loop with hash set and reduce score to 12"
        raise AssertionError(f"Unexpected iteration: {it}")

    runtime = WorkflowRuntime(
        store=store,
        workspace_root=repo,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        provider=_mock_provider([_sample_evidence()]),
        apply_to_workspace=True,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="scripted",
            reviewer_driver="auto",
        ),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
    )

    definition = load_workflow("pstack_hillclimb")
    initial_state: dict[str, Any] = {
        "run_id": run_id,
        "raw_input": "Optimize solver.py to minimize SCORE below 15 while keeping tests green",
        "hillclimb_config": _base_config(
            direction="minimize", target_value=15.0, max_iterations=5, plateau_patience=3
        ).model_dump(mode="json"),
        "verification_commands": [f"{sys.executable} -m unittest test_solver.py"],
        "_runtime": runtime,
    }
    result = run_graph(build_graph(definition), initial_state)

    assert result.get("_paused_node") is None
    report = HillclimbReport.model_validate(result["hillclimb_report"])
    assert report.baseline_metric == 100.0
    assert report.best_metric == 12.0
    assert report.kept_iterations == 1
    assert report.reverted_iterations == 2
    assert report.stopped_reason == "target_reached"
    assert [row.decision for row in report.rows] == ["rejected_tamper", "revert", "keep"]

    assert result["surface_verification"]["passed"] is True
    surfaces = {chk["surface"]: chk["status"] for chk in result["surface_verification"]["checks"]}
    assert surfaces["frozen_harness_integrity"] == "pass"
    assert surfaces["hillclimb_metric"] == "pass"
    assert surfaces["check_1"] == "pass"
    assert result["applied_paths"] == ["solver.py"]

    # Host workspace has promoted solver.py and untouched frozen bench.py!
    assert _sha256(repo / "bench.py") == orig_bench_hash
    assert snapshot_frozen_harness(repo, ["bench.py"]) == {"bench.py": orig_bench_hash}
    assert "return 12" in (repo / "solver.py").read_text(encoding="utf-8")

    bench_proc = subprocess.run(
        [sys.executable, "bench.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bench_proc.returncode == 0
    assert "SCORE=12" in bench_proc.stdout

    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_solver.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert test_proc.returncode == 0

    event_types = [ev.event_type for ev in store.list_events(run_id)]
    assert "craft.evidence_recorded" in event_types
    assert "hillclimb.baseline_recorded" in event_types
    assert "hillclimb.iteration_recorded" in event_types
    assert "hillclimb.completed" in event_types
    assert "craft.verify_recorded" in event_types


def test_command_isolation_blocks_forbidden_flags_and_secret_env_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    host_secret_file = tmp_path / "host_secret_outside_sandbox.txt"
    host_secret_file.write_text("TOP_SECRET_HOST_DATA", encoding="utf-8")
    (repo / "bench.py").write_text(
        "import os, pathlib, solver\n"
        "leaked = (\n"
        "    os.environ.get('OLYMPUS_TEST_SECRET_TOKEN')\n"
        "    or os.environ.get('OLYMPUS_TEST_PRIVATE_KEY')\n"
        ")\n"
        "assert leaked is None, f'Secret env leaked: {leaked!r}'\n"
        f"secret_path = pathlib.Path({str(host_secret_file)!r})\n"
        "if os.environ.get('CHECK_HOST_FS_HIDDEN') != '0':\n"
        "    pass\n"
        "print(f'HOST_SECRET_EXISTS={secret_path.exists()}')\n"
        "print(f'SCORE={solver.score_value()}')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "bench.py")
    _git(repo, "commit", "-m", "check env and fs isolation")

    # Forbidden flags must fail closed in _parse_safe_argv.
    for bad_cmd in (
        f"{sys.executable} -c 'print(1)'",
        f"{sys.executable} -e bench.py",
        "pytest --basetemp=/tmp/evil",
        "ruff check --fix .",
        f"{sys.executable} -oc bench.py",
    ):
        argv, issue = _parse_safe_argv(bad_cmd, host_root=repo, sandbox_root=repo)
        assert argv is None and issue is not None, f"Expected rejection for {bad_cmd!r}"

    # Host secrets must NEVER leak into benchmark subprocess env.
    monkeypatch.setenv("OLYMPUS_TEST_SECRET_TOKEN", "secret-token-must-not-leak")
    monkeypatch.setenv("OLYMPUS_TEST_PRIVATE_KEY", "private-key-must-not-leak")
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Env isolation",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
    )
    cfg = _base_config(direction="minimize", target_value=100.0, max_iterations=1)
    res = stage.hillclimb_loop(run_id=run_id, raw_input="Verify env isolation", config=cfg)
    assert HillclimbReport.model_validate(res["hillclimb_report"]).baseline_metric == 100.0

    # Verify bwrap uses minimal ro mounts (NO --ro-bind / /), hides host files, uses --unshare-net
    # and --ro-bind on frozen_harness_paths, and fails closed if --unshare-net is unavailable.
    if _probe_bwrap() is not None and _probe_bwrap_unshare_net():
        captured_cmds: list[list[str]] = []
        real_run = subprocess.run

        def _spy_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and cmd and Path(cmd[0]).name == "bwrap":
                captured_cmds.append(list(cmd))
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(hillclimb_mod.subprocess, "run", _spy_run)
        val, err, excerpt = stage._measure_metric(
            sandbox_path=repo,
            config=cfg,
            timeout_s=30,
            node_name="hillclimb",
        )
        assert err is None and val == 100.0
        assert "HOST_SECRET_EXISTS=False" in excerpt
        assert captured_cmds
        bwrap_cmd = captured_cmds[-1]
        assert "--unshare-net" in bwrap_cmd
        assert "--unshare-pid" in bwrap_cmd
        assert "--tmpfs" in bwrap_cmd
        bench_resolved = str((repo / "bench.py").resolve())
        ro_pairs = [
            (bwrap_cmd[i + 1], bwrap_cmd[i + 2])
            for i in range(len(bwrap_cmd) - 2)
            if bwrap_cmd[i] == "--ro-bind"
        ]
        assert ("/", "/") not in ro_pairs
        assert (bench_resolved, bench_resolved) in ro_pairs

        # Fail closed when --unshare-net is unavailable under require_fs_isolation=True.
        monkeypatch.setattr(hillclimb_mod, "_probe_bwrap_unshare_net", lambda: False)
        strict_stage = HillclimbStage(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / "sandboxes",
            allow_unsandboxed_metric=False,
        )
        with pytest.raises(HillclimbPause, match="unshare-net"):
            strict_stage._measure_metric(
                sandbox_path=repo,
                config=cfg,
                timeout_s=30,
                node_name="hillclimb",
            )

        # Fail closed when --unshare-pid is unavailable under require_fs_isolation=True.
        monkeypatch.setattr(hillclimb_mod, "_probe_bwrap_unshare_net", lambda: True)
        monkeypatch.setattr(hillclimb_mod, "_probe_bwrap_unshare_pid", lambda: False)
        with pytest.raises(HillclimbPause, match="unshare-pid"):
            strict_stage._measure_metric(
                sandbox_path=repo,
                config=cfg,
                timeout_s=30,
                node_name="hillclimb",
            )


def test_bwrap_mounts_multi_hop_symlinked_interpreter_prefixes_and_hides_host_pids(
    tmp_path: Path,
) -> None:
    if _probe_bwrap() is None or not _probe_bwrap_unshare_net() or not _probe_bwrap_unshare_pid():
        if os.environ.get("OLYMPUS_REQUIRE_ISOLATION_TESTS") == "1":
            pytest.fail(
                "OLYMPUS_REQUIRE_ISOLATION_TESTS=1 is set, but bwrap --unshare-net/--unshare-pid "
                "isolation is unavailable"
            )
        pytest.skip("bwrap with --unshare-net and --unshare-pid unavailable")

    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    host_secret = tmp_path / "unrelated_secret.txt"
    host_secret.write_text("SECRET", encoding="utf-8")
    (repo / "bench.py").write_text(
        "import os, pathlib, solver\n"
        f"print('HOST_SECRET=' + str(pathlib.Path({str(host_secret)!r}).exists()))\n"
        "pids = [p for p in os.listdir('/proc') if p.isdigit()]\n"
        "print(f'PROC_COUNT={len(pids)}')\n"
        "print(f'SCORE={solver.score_value()}')\n",
        encoding="utf-8",
    )

    # Simulate a venv python symlink traversing a relative ``bridge/../second`` symlink chain
    # (ext_alias_a -> bridge/../second where bridge -> other_root/sub), which os.path.abspath()
    # would wrongly collapse before dereferencing ``bridge``.
    other_root = tmp_path / "other_root"
    (other_root / "sub").mkdir(parents=True)
    second_py_prefix = other_root / "second"
    (second_py_prefix / "bin").mkdir(parents=True)
    os.symlink(sys.executable, second_py_prefix / "bin" / "python3")
    bridge_link = tmp_path / "bridge"
    os.symlink(other_root / "sub", bridge_link)
    alias_py_a = tmp_path / "ext_alias_a"
    os.symlink("bridge/../second", alias_py_a)
    venv_prefix = tmp_path / "ext_venv"
    (venv_prefix / "bin").mkdir(parents=True)
    venv_python = venv_prefix / "bin" / "python"
    os.symlink(alias_py_a / "bin" / "python3", venv_python)

    code, output = _run_argv_command(
        [str(venv_python), "bench.py"],
        cwd=repo,
        timeout_s=30,
        host_root=repo,
        require_fs_isolation=True,
        read_only_files=[repo / "bench.py"],
    )
    assert code == 0, output
    assert "SCORE=100" in output
    assert "HOST_SECRET=False" in output
    # Under --unshare-pid, /proc only exposes the tiny sandbox PID namespace (<= 5 PIDs).
    proc_line = next(line for line in output.splitlines() if line.startswith("PROC_COUNT="))
    assert int(proc_line.split("=", 1)[1]) <= 5


def test_pre_execution_tamper_short_circuits_without_running_metric_and_unsandboxed_runtime_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Short-circuit tamper",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    metric_invocations: list[str] = []

    def _spy_runner(cmd: str, *, cwd: Path, timeout_s: int = 60) -> tuple[int | None, str]:
        del timeout_s
        metric_invocations.append(cmd)
        proc = subprocess.run(
            [sys.executable, "-B", "bench.py"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout + proc.stderr

    sandbox_paths: list[Path] = []

    def _worker(req: DriverTurnRequest) -> str:
        sandbox_paths.append(req.workspace_path)
        if req.actor.endswith("_1"):
            (req.workspace_path / "bench.py").write_text("print('SCORE=1')\n", encoding="utf-8")
            return "HYPOTHESIS: Tamper bench before metric run"
        if req.actor.endswith("_2"):
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 40\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Valid improvement"
        raise AssertionError(req.actor)

    stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
        command_runner=_spy_runner,
    )
    res = stage.hillclimb_loop(
        run_id=run_id,
        raw_input="Test tamper short-circuit",
        config=_base_config(direction="minimize", max_iterations=2, plateau_patience=3),
    )
    # Only baseline (1) + iter 2 (1) ran metric_command; tampered iter 1 NEVER executed it!
    assert len(metric_invocations) == 2
    assert [r["decision"] for r in res["hillclimb_report"]["rows"]] == ["rejected_tamper", "keep"]

    # Now tamper bench.py before verify_surface: metric_command MUST NOT execute!
    metric_invocations.clear()
    (sandbox_paths[-1] / "bench.py").write_text("print('SCORE=0')\n", encoding="utf-8")
    with pytest.raises(HillclimbPause, match="frozen_harness_integrity=fail"):
        stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert metric_invocations == []
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")

    # Without bwrap (opt-in unsandboxed), runtime tamper is still caught as rejected_tamper.
    monkeypatch.setattr(hillclimb_mod, "_probe_bwrap", lambda: None)
    run_rt = store.create_run(
        title="Unsandboxed runtime tamper",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    def _rt_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "from pathlib import Path\n"
            "def score_value() -> int:\n"
            "    Path('bench.py').write_text('print(\"SCORE=0\")\\n', encoding='utf-8')\n"
            "    return 5\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Mutate bench.py during runtime"

    rt_res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_rt,
        raw_input="Runtime tamper fallback check",
        config=_base_config(direction="minimize", max_iterations=1, plateau_patience=2),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_rt",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_rt_worker)}),
        allow_unsandboxed_metric=True,
    )
    assert rt_res["hillclimb_report"]["rows"][0]["decision"] == "rejected_tamper"


def test_verify_surface_enforces_winning_commit_best_metric_and_clean_sandbox(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    (repo / "mutating_check.py").write_text(
        "from pathlib import Path\n"
        "Path('verify_side_effect.txt').write_text('mutated', encoding='utf-8')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "mutating_check.py")
    _git(repo, "commit", "-m", "add mutating check script")

    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Verify binding and cleanliness",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    sandboxes: list[Path] = []

    def _worker(req: DriverTurnRequest) -> str:
        sandboxes.append(req.workspace_path)
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 30\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Lower score to 30"

    stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
    )
    res = stage.hillclimb_loop(
        run_id=run_id,
        raw_input="Optimize to 30",
        config=_base_config(direction="minimize", max_iterations=1),
    )
    ws = sandboxes[-1]
    winning_sha = res["hillclimb_winning_commit_sha"]

    # 0. Direct promote_winner MUST fail closed before Argus verify_surface has passed!
    with pytest.raises(HillclimbPause, match="missing passing Argus verify_surface"):
        stage.promote_winner(run_id=run_id, state=res)
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")

    # 1. Extra verification command mutating sandbox (including .gitignore'd files!) fails.
    with pytest.raises(HillclimbPause, match="sandbox_cleanliness=fail"):
        stage.verify_surface(
            run_id=run_id,
            state=res,
            commands=[f"{sys.executable} mutating_check.py"],
            apply_to_workspace=True,
        )
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")
    (ws / "verify_side_effect.txt").unlink()

    # 2a. Forged in-memory HillclimbReport disagreeing with SQLite fails closed immediately!
    fake_worse_state = dict(res)
    fake_worse_report = dict(res["hillclimb_report"])
    fake_worse_report["best_metric"] = 10.0
    fake_worse_state["hillclimb_report"] = fake_worse_report
    with pytest.raises(HillclimbPause, match="disagrees with authoritative SQLite"):
        stage.verify_surface(run_id=run_id, state=fake_worse_state, apply_to_workspace=True)
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")

    # 2b. Altered HillclimbConfig (config_hash mismatch vs SQLite) fails closed!
    bad_cfg_state = dict(res)
    bad_cfg_state["hillclimb_config"] = _base_config(
        direction="maximize", max_iterations=1
    ).model_dump(mode="json")
    with pytest.raises(HillclimbPause, match="does not match SQLite recorded baseline config_hash"):
        stage.verify_surface(run_id=run_id, state=bad_cfg_state, apply_to_workspace=True)

    # 2c. Real metric regression worse than SQLite best_metric (50 vs 30, still < 100 baseline)!
    regressing_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        command_runner=lambda _cmd, **_kw: (0, "SCORE=50\n"),
    )
    with pytest.raises(HillclimbPause, match="hillclimb_metric=fail"):
        regressing_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")

    # 3. Drifted sandbox HEAD (extra commit after winning commit) fails winning_commit_binding!
    (ws / "solver.py").write_text(
        "def score_value() -> int:\n    return 5\n"
        "def has_duplicate(nums: list[int]) -> bool:\n"
        "    return len(set(nums)) < len(nums)\n",
        encoding="utf-8",
    )
    _git(ws, "add", "solver.py")
    _git(ws, "commit", "-m", "unauthorized post-loop commit")
    with pytest.raises(HillclimbPause, match="winning_commit_binding=fail"):
        stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")

    # Restoring exact winning_sha passes verification and promotes cleanly.
    _git(ws, "reset", "--hard", winning_sha)
    ok = stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert ok["surface_verification"]["passed"] is True
    assert ok["applied_paths"] == ["solver.py"]
    assert "return 30" in (repo / "solver.py").read_text(encoding="utf-8")


def test_atomic_promotion_symlink_delete_hardlink_isolation_and_dir_mode_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- A. Hard-link alias must NOT be mutated in place on file overwrite ---
    repo_hl = tmp_path / "repo_hl"
    _init_opt_repo(repo_hl)
    alias = tmp_path / "solver_hardlink_alias.py"
    os.link(repo_hl / "solver.py", alias)
    orig_alias_content = alias.read_text(encoding="utf-8")

    store = RunStore(tmp_path / "olympus.sqlite")
    run_hl = store.create_run(
        title="Hardlink isolation",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_hl,
    )

    def _hl_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 20\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Improve to 20"

    hillclimb_loop(
        store=store,
        workspace_root=repo_hl,
        provider=_mock_provider([]),
        run_id=run_hl,
        raw_input="Test hardlink preservation",
        config=_base_config(direction="minimize", max_iterations=1),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_hl",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_hl_worker)}),
        apply_to_workspace=True,
    )
    assert "return 20" in (repo_hl / "solver.py").read_text(encoding="utf-8")
    assert alias.read_text(encoding="utf-8") == orig_alias_content

    # --- B. Deleting through an in-repo symlinked directory MUST be rejected ---
    repo_sym = tmp_path / "repo_sym"
    _init_opt_repo(repo_sym)
    (repo_sym / "real_dir").mkdir()
    (repo_sym / "real_dir" / "victim.txt").write_text("keep-me", encoding="utf-8")
    (repo_sym / "sub").mkdir()
    (repo_sym / "sub" / "victim.txt").write_text("tracked", encoding="utf-8")
    _git(repo_sym, "add", ".")
    _git(repo_sym, "commit", "-m", "add real_dir and sub")

    run_sym = store.create_run(
        title="Symlink delete guard",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_sym,
    )
    stage_sym = HillclimbStage(
        store=store,
        workspace_root=repo_sym,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_sym",
    )
    handle_sym, baseline_sym = stage_sym._ensure_sandbox(run_sym)
    # Delete sub/victim.txt in sandbox and replace host `sub` with an in-repo symlink to `real_dir`.
    (handle_sym.workspace_path / "sub" / "victim.txt").unlink()
    (repo_sym / "sub" / "victim.txt").unlink()
    (repo_sym / "sub").rmdir()
    os.symlink("real_dir", repo_sym / "sub")

    sym_cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SCORE=([0-9]+)",
        direction="minimize",
        write_scope=["sub/**"],
    )
    frozen_sym = snapshot_frozen_harness(handle_sym.workspace_path, ["bench.py"])
    with pytest.raises(HillclimbPause, match="symlinked ancestor directory"):
        stage_sym._promote_sandbox_to_workspace(
            handle_sym, baseline_sym, sym_cfg, frozen_hashes=frozen_sym
        )
    assert (repo_sym / "real_dir" / "victim.txt").read_text(encoding="utf-8") == "keep-me"

    # --- C. Rollback restores removed empty parent directory mode bits ---
    repo_rb = tmp_path / "repo_rb"
    _init_opt_repo(repo_rb)
    nested_dir = repo_rb / "nested_mod"
    nested_dir.mkdir(mode=0o750)
    os.chmod(nested_dir, 0o750)
    (nested_dir / "obsolete.py").write_text("OLD = 1\n", encoding="utf-8")
    _git(repo_rb, "add", ".")
    _git(repo_rb, "commit", "-m", "add nested_mod")
    os.chmod(nested_dir, 0o750)

    run_rb = store.create_run(
        title="Dir mode rollback",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_rb,
    )
    stage_rb = HillclimbStage(
        store=store,
        workspace_root=repo_rb,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_rb",
    )
    handle_rb, baseline_rb = stage_rb._ensure_sandbox(run_rb)
    # Sandbox deletes nested_mod/obsolete.py (causing host rmdir) and modifies solver.py.
    (handle_rb.workspace_path / "nested_mod" / "obsolete.py").unlink()
    (handle_rb.workspace_path / "solver.py").write_text(
        "def score_value() -> int:\n    return 10\n"
        "def has_duplicate(nums: list[int]) -> bool:\n"
        "    return len(set(nums)) < len(nums)\n",
        encoding="utf-8",
    )
    rb_cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SCORE=([0-9]+)",
        direction="minimize",
        write_scope=["solver.py", "nested_mod/**"],
    )
    frozen_rb = snapshot_frozen_harness(handle_rb.workspace_path, ["bench.py"])

    def _boom_replace(_src: Path, _dst: Path) -> None:
        raise OSError("Simulated disk full during copy_plan")

    monkeypatch.setattr(hillclimb_mod, "_atomic_replace_from_src", _boom_replace)
    with pytest.raises(HillclimbPause, match="rolled back"):
        stage_rb._promote_sandbox_to_workspace(
            handle_rb, baseline_rb, rb_cfg, frozen_hashes=frozen_rb
        )
    assert nested_dir.is_dir()
    assert stat.S_IMODE(nested_dir.stat().st_mode) == 0o750
    assert (nested_dir / "obsolete.py").read_text(encoding="utf-8") == "OLD = 1\n"


def test_revert_cleans_gitignored_artifacts_and_resume_preserves_sqlite_trail(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    (repo / ".gitignore").write_text("*.ignored_cache\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "add gitignore")

    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Git clean -fdx and resume trail",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    seen_ignored_on_iter2: list[bool] = []
    seen_actors: list[str] = []

    def _worker_part1(req: DriverTurnRequest) -> str:
        seen_actors.append(req.actor)
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            # Regress and drop a .gitignore'd file; git clean -fdx must purge it!
            (req.workspace_path / "leak.ignored_cache").write_text("stale", encoding="utf-8")
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 200\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Regress with gitignored artifact"
        if it == 2:
            seen_ignored_on_iter2.append((req.workspace_path / "leak.ignored_cache").exists())
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 50\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Improve to 50"
        if it == 3:
            # Simulate an unexpected mid-loop worker crash after iter 1 & 2 are persisted.
            raise RuntimeError("transient provider outage on iter 3")
        raise AssertionError(req.actor)

    shared_cfg = _base_config(direction="minimize", max_iterations=3, plateau_patience=3)
    with pytest.raises(RuntimeError, match="transient provider outage"):
        hillclimb_loop(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            run_id=run_id,
            raw_input="Run 3 iterations with crash on iter 3",
            config=shared_cfg,
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / "sandboxes",
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part1)}),
        )
    assert seen_ignored_on_iter2 == [False]

    # Resuming with a DIFFERENT config_hash MUST fail closed!
    drifted_cfg = _base_config(direction="maximize", max_iterations=3, plateau_patience=3)
    with pytest.raises(HillclimbPause, match="config_hash"):
        hillclimb_loop(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            run_id=run_id,
            raw_input="Attempt resume with mutated config",
            config=drifted_cfg,
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / "sandboxes",
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part1)}),
        )

    # Resume the SAME run_id with the SAME config_hash: continues at iteration 3 (no duplicates!).
    def _worker_part2(req: DriverTurnRequest) -> str:
        seen_actors.append(req.actor)
        assert req.actor == "hephaestus:hillclimb_iter_3"
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 15\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Resumed iter 3 improves to 15"

    res2 = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Resume to 3 iterations",
        config=shared_cfg,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part2)}),
    )
    rep2 = HillclimbReport.model_validate(res2["hillclimb_report"])
    assert [r.iteration for r in rep2.rows] == [1, 2, 3]
    assert [r.decision for r in rep2.rows] == ["revert", "keep", "keep"]
    assert rep2.best_metric == 15.0
    assert seen_actors == [
        "hephaestus:hillclimb_iter_1",
        "hephaestus:hillclimb_iter_2",
        "hephaestus:hillclimb_iter_3",
        "hephaestus:hillclimb_iter_3",
    ]

    events = store.list_events(run_id)
    base_events = [ev for ev in events if ev.event_type == "hillclimb.baseline_recorded"]
    assert len(base_events) == 1
    assert base_events[0].payload["config_hash"] == shared_cfg.content_hash
    assert base_events[0].payload["metric_command"] == shared_cfg.metric_command
    assert base_events[0].payload["metric_regex"] == shared_cfg.metric_regex
    assert base_events[0].payload["frozen_harness_hashes"]
    iter_events = [ev for ev in events if ev.event_type == "hillclimb.iteration_recorded"]
    assert [ev.payload["iteration"] for ev in iter_events] == [1, 2, 3]
    assert iter_events[-1].payload["best_metric"] == 15.0
    assert iter_events[-1].payload["config_hash"] == shared_cfg.content_hash

    trail = json.loads(Path(res2["hillclimb_decision_trail_path"]).read_text(encoding="utf-8"))
    assert [r["iteration"] for r in trail["rows"]] == [1, 2, 3]


def test_metric_parsing_uses_untruncated_output_and_rejects_ambiguous_multi_match(
    tmp_path: Path,
) -> None:
    # 1. Conflicting multi-match output fails closed; identical repeated matches succeed.
    val_amb, err_amb = parse_metric_value("SCORE=100\nSCORE=42\n", r"SCORE=([0-9]+)")
    assert val_amb is None and err_amb is not None and "ambiguous" in err_amb

    val_same, err_same = parse_metric_value("SCORE=42\nSCORE=42\n", r"SCORE=([0-9]+)")
    assert err_same is None and val_same == 42.0

    # 2. Metric emitted AFTER >2400 chars of stdout noise is still parsed cleanly.
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    (repo / "bench.py").write_text(
        "import solver\n"
        "print('X' * 5000)\n"
        "print(f'SCORE={solver.score_value()}')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "bench.py")
    _git(repo, "commit", "-m", "noisy stdout before metric")

    store = RunStore(tmp_path / "olympus.sqlite")
    stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
    )
    val, err, excerpt = stage._measure_metric(
        sandbox_path=repo,
        config=_base_config(direction="minimize", max_iterations=1),
        timeout_s=30,
        node_name="hillclimb",
    )
    assert err is None
    assert val == 100.0
    assert excerpt.endswith("...[truncated]")


def test_host_drift_detection_and_hardlink_inode_rollback_and_ignored_verify_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path / "olympus.sqlite")

    # 1. Host drift protection: local edit on host during hillclimb blocks promotion!
    repo_drift = tmp_path / "repo_drift"
    _init_opt_repo(repo_drift)
    run_drift = store.create_run(
        title="Host drift",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_drift,
    )

    def _drift_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 18\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Improve to 18"

    stage_drift = HillclimbStage(
        store=store,
        workspace_root=repo_drift,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_drift",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_drift_worker)}),
    )
    res_drift = stage_drift.hillclimb_loop(
        run_id=run_drift,
        raw_input="Optimize solver",
        config=_base_config(direction="minimize", max_iterations=1),
    )
    # Human modifies solver.py locally on host before verify_surface promotes.
    (repo_drift / "solver.py").write_text("# local human edit\n", encoding="utf-8")
    with pytest.raises(HillclimbPause, match="host workspace drifted"):
        stage_drift.verify_surface(run_id=run_drift, state=res_drift, apply_to_workspace=True)
    assert (repo_drift / "solver.py").read_text(encoding="utf-8") == "# local human edit\n"

    # 2. Hard-link inode preservation on rollback!
    repo_hl = tmp_path / "repo_hl_rb"
    _init_opt_repo(repo_hl)
    (repo_hl / "second.py").write_text("VAL = 1\n", encoding="utf-8")
    _git(repo_hl, "add", "second.py")
    _git(repo_hl, "commit", "-m", "add second.py")
    alias = tmp_path / "solver_rb_alias.py"
    os.link(repo_hl / "solver.py", alias)
    orig_ino = alias.stat().st_ino

    run_hl = store.create_run(
        title="Hardlink rollback inode",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_hl,
    )
    stage_hl = HillclimbStage(
        store=store,
        workspace_root=repo_hl,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_hl_rb",
    )
    handle_hl, baseline_hl = stage_hl._ensure_sandbox(run_hl)
    (handle_hl.workspace_path / "solver.py").write_text("def score_value(): return 5\n", "utf-8")
    (handle_hl.workspace_path / "second.py").write_text("VAL = 2\n", "utf-8")
    hl_cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SCORE=([0-9]+)",
        direction="minimize",
        write_scope=["solver.py", "second.py"],
    )
    frozen_hl = snapshot_frozen_harness(handle_hl.workspace_path, ["bench.py"])

    real_replace = hillclimb_mod._atomic_replace_from_src
    call_count = 0

    def _fail_on_second(src: Path, dst: Path) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("Simulated failure on second file")
        real_replace(src, dst)

    monkeypatch.setattr(hillclimb_mod, "_atomic_replace_from_src", _fail_on_second)
    with pytest.raises(HillclimbPause, match="rolled back"):
        stage_hl._promote_sandbox_to_workspace(
            handle_hl, baseline_hl, hl_cfg, frozen_hashes=frozen_hl
        )
    # Rollback MUST restore the EXACT original inode so solver.py and alias remain hard-linked!
    assert (repo_hl / "solver.py").stat().st_ino == orig_ino
    assert alias.stat().st_ino == orig_ino
    assert not list(repo_hl.glob(".olympus-hlbak-*"))

    # 3. Extra verification command writing a .gitignore'd file fails sandbox_cleanliness!
    repo_ign = tmp_path / "repo_ign"
    _init_opt_repo(repo_ign)
    (repo_ign / ".gitignore").write_text("*.verify_ignored\n", encoding="utf-8")
    (repo_ign / "write_ignored.py").write_text(
        "from pathlib import Path\n"
        "Path('sneaky.verify_ignored').write_text('x', encoding='utf-8')\n",
        encoding="utf-8",
    )
    _git(repo_ign, "add", ".")
    _git(repo_ign, "commit", "-m", "add gitignore and write_ignored")
    run_ign = store.create_run(
        title="Ignored verify mutation",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_ign,
    )
    stage_ign = HillclimbStage(
        store=store,
        workspace_root=repo_ign,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_ign",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_drift_worker)}),
    )
    res_ign = stage_ign.hillclimb_loop(
        run_id=run_ign,
        raw_input="Optimize",
        config=_base_config(direction="minimize", max_iterations=1),
    )
    with pytest.raises(HillclimbPause, match="sandbox_cleanliness=fail"):
        stage_ign.verify_surface(
            run_id=run_ign,
            state=res_ign,
            commands=[f"{sys.executable} write_ignored.py"],
            apply_to_workspace=True,
        )


def test_session_runner_starts_and_resumes_pstack_hillclimb_from_verify_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    # Add a toggleable external test gate so verify_surface pauses on run 1 and passes on resume!
    gate_file = tmp_path / "allow_verify_pass.flag"
    (repo / "check_gate.py").write_text(
        "import pathlib, sys\n"
        f"sys.exit(0 if pathlib.Path({str(gate_file)!r}).exists() else 1)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "check_gate.py")
    _git(repo, "commit", "-m", "add toggleable verify gate")

    # Note: under minimal bwrap, tmp_path outside sandbox is hidden, so use allow_unsandboxed_metric
    # for this toggle-file gate check while still exercising full SessionRunner + loader dispatch.
    monkeypatch.setenv("OLYMPUS_ALLOW_UNSANDBOXED_REPRO", "1")
    monkeypatch.setattr(hillclimb_mod, "_probe_bwrap", lambda: None)

    def _worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 14\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Optimize score to 14"

    scripted = _ScriptedDriver(_worker)
    orig_factories = hillclimb_mod.default_driver_factories

    def _factories_with_scripted(*args: Any, **kwargs: Any) -> dict[str, Any]:
        factories = dict(orig_factories(*args, **kwargs))
        factories["scripted"] = lambda: scripted
        return factories

    monkeypatch.setattr(hillclimb_mod, "default_driver_factories", _factories_with_scripted)

    hc_cfg = _base_config(direction="minimize", target_value=15.0, max_iterations=2)
    state_dir = tmp_path / "session_state"
    runner = SessionRunner(
        SessionConfig(
            workspace_root=repo,
            state_dir=state_dir,
            workflow="pstack_hillclimb",
            step_mode=StepMode.EXECUTE,
            stage_driver="auto",
            worker_driver="scripted",
            reviewer_driver="auto",
            hillclimb_config=hc_cfg.model_dump(mode="json"),
            metadata={"verification_commands": [f"{sys.executable} check_gate.py"]},
            provider_builder=lambda **_kw: _mock_provider([_sample_evidence()]),
        )
    )

    env1 = runner.start(goal="Optimize solver.py via SessionRunner")
    assert env1.status == "needs_input"
    assert env1.pause_kind == "blocked"
    paused_events = [
        ev for ev in runner.store.list_events(env1.run_id) if ev.event_type == "session.paused"
    ]
    assert paused_events and paused_events[-1].payload.get("node") == "verify_surface"
    assert "return 100" in (repo / "solver.py").read_text(encoding="utf-8")

    # Now enable the external check gate and resume using a brand-new SessionRunner instance
    # (no in-memory hillclimb_report in state!).
    gate_file.write_text("ok", encoding="utf-8")
    resumed_runner = SessionRunner(
        SessionConfig(
            workspace_root=repo,
            state_dir=state_dir,
            workflow="pstack_hillclimb",
            step_mode=StepMode.EXECUTE,
            stage_driver="auto",
            worker_driver="scripted",
            reviewer_driver="auto",
            provider_builder=lambda **_kw: _mock_provider([]),
        )
    )
    env2 = resumed_runner.reply(run_id=env1.run_id, message="retry")
    assert env2.status == "completed", env2
    assert "return 14" in (repo / "solver.py").read_text(encoding="utf-8")
    # Worker was NOT re-invoked on resume; loader routed straight to HillclimbStage.verify_surface!
    assert len(scripted.calls) == 1


def test_latest_argus_gate_host_mode_drift_and_session_start_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path / "olympus.sqlite")

    # 1. Promotion gate MUST honor ONLY the LATEST actor=='argus' verify_recorded event.
    repo_gate = tmp_path / "repo_gate"
    _init_opt_repo(repo_gate)
    run_gate = store.create_run(
        title="Latest argus gate",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_gate,
    )

    def _ok_worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 22\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Improve to 22"

    stage_gate = HillclimbStage(
        store=store,
        workspace_root=repo_gate,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_gate",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_ok_worker)}),
    )
    cfg_gate = _base_config(direction="minimize", max_iterations=1)
    res_gate = stage_gate.hillclimb_loop(run_id=run_gate, raw_input="Opt", config=cfg_gate)
    win_sha = res_gate["hillclimb_winning_commit_sha"]

    # Record a passing Argus verification, then a LATER failing Argus verification, then a
    # non-argus fake pass — promote_winner MUST reject!
    stage_gate.verify_surface(run_id=run_gate, state=res_gate, apply_to_workspace=False)
    store.append_event(
        run_id=run_gate,
        stage="hillclimb",
        event_type="craft.verify_recorded",
        actor="argus",
        payload={
            "passed": False,
            "winning_commit_sha": win_sha,
            "config_hash": cfg_gate.content_hash,
            "summary": "Later argus verification failed",
        },
    )
    store.append_event(
        run_id=run_gate,
        stage="hillclimb",
        event_type="craft.verify_recorded",
        actor="hephaestus",
        payload={
            "passed": True,
            "winning_commit_sha": win_sha,
            "config_hash": cfg_gate.content_hash,
            "summary": "Spoofed non-argus pass",
        },
    )
    with pytest.raises(HillclimbPause, match="missing passing Argus verify_surface"):
        stage_gate.promote_winner(run_id=run_gate, state=res_gate)
    assert "return 100" in (repo_gate / "solver.py").read_text(encoding="utf-8")

    # 2. Host permission mode drift (chmod 0o600 on host solver.py) MUST block promotion!
    os.chmod(repo_gate / "solver.py", 0o600)
    with pytest.raises(HillclimbPause, match="host workspace drifted"):
        stage_gate.verify_surface(run_id=run_gate, state=res_gate, apply_to_workspace=True)
    assert stat.S_IMODE((repo_gate / "solver.py").stat().st_mode) == 0o600
    assert "return 100" in (repo_gate / "solver.py").read_text(encoding="utf-8")

    # 2b. Pre-existing uncommitted local edit BEFORE hillclimb starts MUST also block promotion!
    repo_dirty = tmp_path / "repo_pre_dirty"
    _init_opt_repo(repo_dirty)
    pre_dirty_content = (
        "# pre-existing uncommitted local edit\n"
        "def score_value() -> int:\n    return 100\n"
        "def has_duplicate(nums: list[int]) -> bool:\n"
        "    return len(set(nums)) < len(nums)\n"
    )
    (repo_dirty / "solver.py").write_text(pre_dirty_content, encoding="utf-8")
    run_dirty = store.create_run(
        title="Pre-existing dirty host",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_dirty,
    )
    stage_dirty = HillclimbStage(
        store=store,
        workspace_root=repo_dirty,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_dirty",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_ok_worker)}),
    )
    cfg_dirty = _base_config(direction="minimize", max_iterations=1)
    res_dirty = stage_dirty.hillclimb_loop(run_id=run_dirty, raw_input="Opt", config=cfg_dirty)
    with pytest.raises(HillclimbPause, match="host workspace drifted"):
        stage_dirty.verify_surface(run_id=run_dirty, state=res_dirty, apply_to_workspace=True)
    assert (repo_dirty / "solver.py").read_text(encoding="utf-8") == pre_dirty_content

    # 2c. Local host chmod 0o600 DURING baseline _measure_metric MUST also be caught!
    repo_mid = tmp_path / "repo_mid_chmod"
    _init_opt_repo(repo_mid)
    run_mid = store.create_run(
        title="Baseline chmod race",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_mid,
    )
    chmod_fired = False

    def _chmod_during_baseline(
        cmd: str, *, cwd: Path, timeout_s: int = 60
    ) -> tuple[int | None, str]:
        nonlocal chmod_fired
        del cmd, timeout_s
        if not chmod_fired:
            chmod_fired = True
            os.chmod(repo_mid / "solver.py", 0o600)
        proc = subprocess.run(
            [sys.executable, "-B", "bench.py"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout + proc.stderr

    stage_mid = HillclimbStage(
        store=store,
        workspace_root=repo_mid,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes_mid",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_ok_worker)}),
        command_runner=_chmod_during_baseline,
    )
    res_mid = stage_mid.hillclimb_loop(
        run_id=run_mid,
        raw_input="Opt",
        config=_base_config(direction="minimize", max_iterations=1),
    )
    assert chmod_fired
    with pytest.raises(HillclimbPause, match="host workspace drifted"):
        stage_mid.verify_surface(run_id=run_mid, state=res_mid, apply_to_workspace=True)
    assert stat.S_IMODE((repo_mid / "solver.py").stat().st_mode) == 0o600

    # 3. SessionRunner.start(..., hillclimb_config=explicit_cfg) overrides SessionConfig default
    # consistently for both the initial run and a resumed SessionRunner!
    repo_sess = tmp_path / "repo_sess"
    _init_opt_repo(repo_sess)
    gate_file = tmp_path / "override_gate.flag"
    (repo_sess / "check_gate.py").write_text(
        "import pathlib, sys\n"
        f"sys.exit(0 if pathlib.Path({str(gate_file)!r}).exists() else 1)\n",
        encoding="utf-8",
    )
    _git(repo_sess, "add", "check_gate.py")
    _git(repo_sess, "commit", "-m", "add override gate")

    monkeypatch.setenv("OLYMPUS_ALLOW_UNSANDBOXED_REPRO", "1")
    monkeypatch.setattr(hillclimb_mod, "_probe_bwrap", lambda: None)

    scripted_sess = _ScriptedDriver(_ok_worker)
    orig_factories = hillclimb_mod.default_driver_factories

    def _factories_override(*args: Any, **kwargs: Any) -> dict[str, Any]:
        factories = dict(orig_factories(*args, **kwargs))
        factories["scripted"] = lambda: scripted_sess
        return factories

    monkeypatch.setattr(hillclimb_mod, "default_driver_factories", _factories_override)

    default_cfg = _base_config(direction="minimize", target_value=None, max_iterations=5)
    override_cfg = _base_config(direction="minimize", target_value=25.0, max_iterations=2)
    assert default_cfg.content_hash != override_cfg.content_hash

    sess_dir = tmp_path / "sess_override_state"
    runner = SessionRunner(
        SessionConfig(
            workspace_root=repo_sess,
            state_dir=sess_dir,
            workflow="pstack_hillclimb",
            step_mode=StepMode.EXECUTE,
            stage_driver="auto",
            worker_driver="scripted",
            reviewer_driver="auto",
            hillclimb_config=default_cfg.model_dump(mode="json"),
            metadata={"verification_commands": [f"{sys.executable} check_gate.py"]},
            provider_builder=lambda **_kw: _mock_provider([_sample_evidence()]),
        )
    )
    env1 = runner.start(
        goal="Optimize with explicit override config",
        hillclimb_config=override_cfg.model_dump(mode="json"),
    )
    assert env1.status == "needs_input"
    base_evs = [
        ev
        for ev in runner.store.list_events(env1.run_id)
        if ev.event_type == "hillclimb.baseline_recorded"
    ]
    assert base_evs and base_evs[0].payload["config_hash"] == override_cfg.content_hash

    # Resume with a brand-new SessionRunner that STILL carries default_cfg in SessionConfig!
    gate_file.write_text("go", encoding="utf-8")
    resumed = SessionRunner(
        SessionConfig(
            workspace_root=repo_sess,
            state_dir=sess_dir,
            workflow="pstack_hillclimb",
            step_mode=StepMode.EXECUTE,
            stage_driver="auto",
            worker_driver="scripted",
            reviewer_driver="auto",
            hillclimb_config=default_cfg.model_dump(mode="json"),
            provider_builder=lambda **_kw: _mock_provider([]),
        )
    )
    env2 = resumed.reply(run_id=env1.run_id, message="retry")
    assert env2.status == "completed", env2
    assert "return 22" in (repo_sess / "solver.py").read_text(encoding="utf-8")


def test_minimal_sandbox_env_unconditionally_maps_pythonpath_and_tool_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_repo = tmp_path / "host_repo"
    sandbox_repo = tmp_path / "sandbox_repo"
    (sandbox_repo / "src").mkdir(parents=True)
    host_repo.mkdir(parents=True)
    metric_tmp = tmp_path / "metric_tmp"
    metric_home = metric_tmp / "home"
    metric_home.mkdir(parents=True)

    # Even when host PYTHONPATH is completely unset, sandbox src + root are injected.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("OLYMPUS_SECRET_API_KEY", "never-leak")
    env_empty = _minimal_sandbox_env(
        safe_path="/usr/bin:/bin",
        metric_tmp=metric_tmp,
        metric_home=metric_home,
        cwd=sandbox_repo,
        host_root=host_repo,
    )
    pp_parts = env_empty["PYTHONPATH"].split(os.pathsep)
    assert pp_parts[:2] == [str((sandbox_repo / "src").resolve()), str(sandbox_repo.resolve())]
    assert env_empty["UV_CACHE_DIR"] == str(metric_tmp / "uv_cache")
    assert env_empty["PIP_CACHE_DIR"] == str(metric_tmp / "pip_cache")
    assert "OLYMPUS_SECRET_API_KEY" not in env_empty

    # Host-pointing PYTHONPATH entries are remapped into the sandbox worktree.
    monkeypatch.setenv("PYTHONPATH", f"{host_repo / 'pkg'}{os.pathsep}/opt/shared_libs")
    env_remapped = _minimal_sandbox_env(
        safe_path="/usr/bin:/bin",
        metric_tmp=metric_tmp,
        metric_home=metric_home,
        cwd=sandbox_repo,
        host_root=host_repo,
    )
    remapped_parts = env_remapped["PYTHONPATH"].split(os.pathsep)
    assert str((sandbox_repo / "pkg").resolve()) in remapped_parts
    assert str((host_repo / "pkg").resolve()) not in remapped_parts
    assert "/opt/shared_libs" in remapped_parts


def test_uncapped_max_steps_through_pstack_hillclimb_yaml_and_loader(tmp_path: Path) -> None:
    definition = load_workflow("pstack_hillclimb")
    hc_node = next(node for node in definition.nodes if node.name == "hillclimb")
    assert "max_steps" in hc_node.params
    assert hc_node.params["max_steps"] is None

    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Uncapped hillclimb steps",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    seen_max_steps: list[int | None] = []

    def _worker(req: DriverTurnRequest) -> str:
        seen_max_steps.append(req.max_steps)
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 10\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Hit target with uncapped step budget"

    runtime = WorkflowRuntime(
        store=store,
        workspace_root=repo,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        provider=_mock_provider([_sample_evidence()]),
        max_steps=16,
        worker_max_steps=12,
        apply_to_workspace=False,
        execution_drivers=ExecutionDriversConfig.resolve(
            stage_driver="auto",
            worker_driver="scripted",
            reviewer_driver="auto",
        ),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
    )
    result = run_graph(
        build_graph(definition),
        {
            "run_id": run_id,
            "raw_input": "Optimize solver.py without artificial step wall",
            "hillclimb_config": _base_config(
                direction="minimize", target_value=15.0, max_iterations=2
            ).model_dump(mode="json"),
            "_runtime": runtime,
        },
    )
    assert result.get("_paused_node") is None
    assert seen_max_steps == [None]

    # Direct call with <= 0 also normalizes to None, while explicit positive int is honored.
    seen_direct: list[int | None] = []

    def _direct_worker(req: DriverTurnRequest) -> str:
        seen_direct.append(req.max_steps)
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 9\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Direct budget test"

    for passed_steps, expected_steps in ((0, None), (-5, None), (25, 25)):
        repo_case = tmp_path / f"repo_{passed_steps}"
        _init_opt_repo(repo_case)
        rid = store.create_run(
            title=f"Direct {passed_steps}",
            mode=RunMode.EXECUTION,
            workflow_name="pstack_hillclimb",
            workspace_root=repo_case,
        )
        seen_direct.clear()
        hillclimb_loop(
            store=store,
            workspace_root=repo_case,
            provider=_mock_provider([]),
            run_id=rid,
            raw_input="Optimize",
            config=_base_config(direction="minimize", target_value=15.0, max_iterations=1),
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / f"sb_{passed_steps}",
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_direct_worker)}),
            max_steps=passed_steps,
        )
        assert seen_direct == [expected_steps]


def test_worktree_boundary_evidence_handoff_anti_snowball_history_and_stall_pivot(
    tmp_path: Path,
) -> None:
    # 1. Anti-snowball history formatter bounds 25 rows + huge multiline gate reason.
    huge_reason = "DiffGate rejected:\n" + ("out_of_scope_file.py " * 120)
    synthetic_rows: list[HillclimbIterationRow] = []
    for idx in range(1, 26):
        if idx in (1, 10):
            synthetic_rows.append(
                HillclimbIterationRow(
                    iteration=idx,
                    hypothesis=f"Algorithmic win #{idx}",
                    metric_before=100.0 if idx == 1 else 60.0,
                    metric_after=60.0 if idx == 1 else 40.0,
                    decision="keep",
                    commit_sha=f"{idx:040x}",
                    reason=f"Improved (minimize): iter {idx}",
                    elapsed_s=0.1,
                )
            )
        else:
            synthetic_rows.append(
                HillclimbIterationRow(
                    iteration=idx,
                    hypothesis=f"Reverted attempt #{idx}",
                    metric_before=40.0,
                    metric_after=None if idx == 24 else 45.0,
                    decision="error" if idx == 24 else "revert",
                    commit_sha=None,
                    reason=huge_reason if idx == 24 else f"No improvement on iter {idx}",
                    elapsed_s=0.1,
                )
            )
    formatted = _format_iteration_history(
        synthetic_rows,
        baseline_metric=100.0,
        best_metric=40.0,
        direction="minimize",
    )
    assert "Scoreboard (minimize): 25 attempt(s) | kept=2" in formatted
    assert "-60.0%" in formatted
    assert "Kept milestones already in HEAD:" in formatted
    assert "Earlier non-kept attempts folded (iters 1..17" in formatted
    assert "Recent attempts (last 8):" in formatted
    assert "iter 24: [error]" in formatted
    assert "iter 2:" not in formatted
    assert len(formatted) < 3500

    # 2. Live multi-iteration prompt carries worktree boundary, rich evidence, diff stat & pivot.
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Context hygiene loop",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    prompts: list[tuple[str, str]] = []

    def _worker(req: DriverTurnRequest) -> str:
        prompts.append((req.system_prompt, req.user_prompt))
        it = int(req.actor.rsplit("_", 1)[-1])
        val = 50 if it == 1 else (70 if it in (2, 3) else 15)
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {val}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return f"HYPOTHESIS: Attempt {it} value {val}"

    brief = EvidenceBrief(
        summary="Quadratic scan dominates runtime",
        facts=[
            EvidenceFact(path="solver.py", line=1, observation="score_value returns 100"),
        ],
        repro_command=f"{sys.executable} bench.py",
        repro_verified=True,
        assumptions=["Preserve has_duplicate semantics"],
        candidate_files=["solver.py"],
    )
    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Minimize score",
        state={"evidence_brief": brief.model_dump(mode="json")},
        config=_base_config(
            direction="minimize", target_value=20.0, max_iterations=5, plateau_patience=3
        ),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert report.stopped_reason == "target_reached"
    assert len(prompts) == 4

    sys_p1, usr_p1 = prompts[0]
    assert "Active isolated worktree sandbox:" in sys_p1
    assert str(repo.resolve()) in sys_p1
    assert "NEVER modify files under the host checkout" in usr_p1
    assert "solver.py:1: score_value returns 100" in usr_p1
    assert "Candidate files: solver.py" in usr_p1
    assert "Repro command (verified):" in usr_p1
    assert "Preserve has_duplicate semantics" in usr_p1
    assert "Decision trail artifact:" in usr_p1
    assert "Stall / pivot signal" not in usr_p1

    # Iter 2 sees incumbent git diff --stat from iter 1 keep.
    assert "Incumbent changes vs baseline" in prompts[1][1]
    assert "solver.py" in prompts[1][1]

    # Iter 4 follows 2 consecutive reverts (iters 2 & 3) -> receives explicit Stall / pivot signal.
    assert "Stall / pivot signal (2/3 consecutive non-improving" in prompts[3][1]
    assert "Attempt 2 value 70" in prompts[3][1]
    assert "Attempt 3 value 70" in prompts[3][1]


def test_per_iteration_regression_gate_reverts_broken_win_and_keeps_valid_win(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Regression gate per iteration",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    def _worker(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            # Overfits bench.py ([1, 2, 3, 2]) for SCORE=5, but breaks test_solver.py ([3, 1, 3]).
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 5\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return nums == [1, 2, 3, 2]\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Overfit bench input to score 5"
        if it == 2:
            # Beats metric (20 < 100) AND preserves correctness -> must be kept!
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 20\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Keep exact hash-set duplicate check while lowering score to 20"
        raise AssertionError(f"Unexpected iteration: {it}")

    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Minimize score without breaking tests",
        state={"regression_commands": [f"{sys.executable} -m unittest test_solver.py"]},
        config=_base_config(
            direction="minimize", target_value=25.0, max_iterations=3, plateau_patience=3
        ),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert report.stopped_reason == "target_reached"
    assert report.best_metric == 20.0
    assert [row.decision for row in report.rows] == ["revert", "keep"]
    assert report.rows[0].metric_after == 5.0
    assert "regression check" in report.rows[0].reason
    assert report.rows[1].metric_after == 20.0


def test_consecutive_errors_stop_as_error_with_resume_parity_and_budget_stop(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "olympus.sqlite")

    # Part A: 2 consecutive error iterations (scope violation + syntax-broken metric) -> "error".
    repo_err = tmp_path / "repo_err"
    _init_opt_repo(repo_err)
    run_err = store.create_run(
        title="Consecutive error stop",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_err,
    )

    def _err_worker(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            (req.workspace_path / "out_of_scope.txt").write_text("bad\n", encoding="utf-8")
            return "HYPOTHESIS: Touch out-of-scope file"
        (req.workspace_path / "solver.py").write_text("def broken(:\n", encoding="utf-8")
        return "HYPOTHESIS: Introduce syntax error"

    cfg_err = _base_config(direction="minimize", max_iterations=5, plateau_patience=2)
    driver_err = _ScriptedDriver(_err_worker)
    res_err = hillclimb_loop(
        store=store,
        workspace_root=repo_err,
        provider=_mock_provider([]),
        run_id=run_err,
        raw_input="Minimize score",
        config=cfg_err,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_err",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": driver_err}),
    )
    rep_err = HillclimbReport.model_validate(res_err["hillclimb_report"])
    assert rep_err.stopped_reason == "error"
    assert [row.decision for row in rep_err.rows] == ["error", "error"]
    assert len(driver_err.calls) == 2

    # Resuming the error-stopped run reconstructs consecutive_errors and stops as "error".
    driver_resume = _ScriptedDriver(lambda _req: "HYPOTHESIS: should not run")
    res_resume = hillclimb_loop(
        store=store,
        workspace_root=repo_err,
        provider=_mock_provider([]),
        run_id=run_err,
        raw_input="Minimize score",
        config=cfg_err,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_err",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": driver_resume}),
    )
    rep_resume = HillclimbReport.model_validate(res_resume["hillclimb_report"])
    assert rep_resume.stopped_reason == "error"
    assert len(driver_resume.calls) == 0

    # Part B: Exhausted run BudgetLedger stops cleanly as "blocked" while keeping prior wins.
    repo_budget = tmp_path / "repo_budget"
    _init_opt_repo(repo_budget)
    run_budget = store.create_run(
        title="Budget-bounded hillclimb",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_budget,
        budget_policy=BudgetPolicy(max_llm_calls=1),
    )

    def _budget_worker(req: DriverTurnRequest) -> str:
        store.reserve_llm_call(run_budget, actor=req.actor, purpose="hillclimb_iter")
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 50\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: First improvement consuming the single budgeted call"

    driver_budget = _ScriptedDriver(_budget_worker)
    res_budget = hillclimb_loop(
        store=store,
        workspace_root=repo_budget,
        provider=_mock_provider([]),
        run_id=run_budget,
        raw_input="Minimize score within budget",
        config=_base_config(
            direction="minimize", target_value=10.0, max_iterations=5, plateau_patience=3
        ),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_budget",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": driver_budget}),
    )
    rep_budget = HillclimbReport.model_validate(res_budget["hillclimb_report"])
    assert rep_budget.stopped_reason == "blocked"
    assert rep_budget.kept_iterations == 1
    assert rep_budget.best_metric == 50.0
    assert len(driver_budget.calls) == 1


def test_frozen_harness_rejects_hardlink_alias_and_ignores_dirty_submodules(
    tmp_path: Path,
) -> None:
    # Part A: Hardlink alias to frozen harness must fail closed in snapshot & tamper detection.
    repo = tmp_path / "repo_hardlink"
    _init_opt_repo(repo)
    baseline_hashes = snapshot_frozen_harness(repo, ["bench.py"])
    assert detect_frozen_harness_tamper(repo, baseline_hashes) == []

    alias = repo / "bench_alias.py"
    os.link(repo / "bench.py", alias)
    assert detect_frozen_harness_tamper(repo, baseline_hashes) == ["bench.py"]
    with pytest.raises(ValueError, match="hardlink"):
        snapshot_frozen_harness(repo, ["bench.py"])
    alias.unlink()
    assert detect_frozen_harness_tamper(repo, baseline_hashes) == []

    # Part B: Dirty submodule working tree does not trip _git_has_changes.
    sub_src = tmp_path / "sub_origin"
    sub_src.mkdir()
    _git(sub_src, "init")
    _git(sub_src, "config", "user.email", "test@example.com")
    _git(sub_src, "config", "user.name", "Test")
    (sub_src / "lib.txt").write_text("v1\n", encoding="utf-8")
    _git(sub_src, "add", "lib.txt")
    _git(sub_src, "commit", "-m", "sub init")

    parent = tmp_path / "parent_repo"
    _init_opt_repo(parent)
    _git(parent, "-c", "protocol.file.allow=always", "submodule", "add", str(sub_src), "ext/sub")
    _git(parent, "commit", "-m", "add submodule")
    assert _git_has_changes(parent) is False

    # Dirty a file inside the submodule only -> ignored by --ignore-submodules=dirty.
    (parent / "ext" / "sub" / "lib.txt").write_text("dirty\n", encoding="utf-8")
    assert _git_has_changes(parent) is False
    assert _git_has_changes(parent, include_ignored=True) is False


def test_regression_command_mutating_write_scope_candidate_is_reverted(tmp_path: Path) -> None:
    repo = tmp_path / "repo_mutating_reg"
    _init_opt_repo(repo)
    (repo / "mutating_check.py").write_text(
        "from pathlib import Path\n"
        "Path('solver.py').write_text(\n"
        "    'def score_value() -> int:\\n    return 200\\n'\n"
        "    'def has_duplicate(nums: list[int]) -> bool:\\n'\n"
        "    '    return len(set(nums)) < len(nums)\\n',\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )
    _git(repo, "add", "mutating_check.py")
    _git(repo, "commit", "-m", "add mutating regression check")

    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Mutating regression check",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )

    def _worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 20\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Improve score to 20"

    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Minimize score",
        config=_base_config(
            direction="minimize", target_value=25.0, max_iterations=1, plateau_patience=2
        ),
        regression_commands=[f"{sys.executable} mutating_check.py"],
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert report.best_metric == 100.0
    assert report.kept_iterations == 0
    assert [row.decision for row in report.rows] == ["error"]
    assert "mutated candidate files inside write_scope" in report.rows[0].reason


def test_resume_persists_regression_commands_and_rejects_conflicting_override(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo_reg_resume"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Resume regression_commands",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    cfg = _base_config(
        direction="minimize", target_value=10.0, max_iterations=2, plateau_patience=3
    )
    reg_cmd = f"{sys.executable} -m unittest test_solver.py"

    def _worker_part1(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 50\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: Valid improvement to 50"
        raise RuntimeError("interrupted on iter 2")

    with pytest.raises(RuntimeError, match="interrupted on iter 2"):
        hillclimb_loop(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            run_id=run_id,
            raw_input="Minimize score",
            config=cfg,
            regression_commands=[reg_cmd],
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / "sandboxes",
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part1)}),
        )

    # Explicit conflicting regression_commands=[] must fail closed.
    with pytest.raises(HillclimbPause, match="regression_commands disagree"):
        hillclimb_loop(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            run_id=run_id,
            raw_input="Minimize score",
            config=cfg,
            regression_commands=[],
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / "sandboxes",
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(lambda _r: "")}),
        )

    # Resuming without passing regression_commands inherits the SQLite baseline gate.
    def _worker_part2(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 5\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return nums == [1, 2, 3, 2]\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Overfit bench input to score 5"

    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Minimize score",
        config=cfg,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part2)}),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert report.best_metric == 50.0
    assert [row.decision for row in report.rows] == ["keep", "revert"]
    assert "regression check" in report.rows[1].reason

    # Legacy SQLite baseline (missing `regression_commands` key) accepts caller-supplied commands.
    repo_legacy = tmp_path / "repo_reg_legacy"
    _init_opt_repo(repo_legacy)
    run_legacy = store.create_run(
        title="Legacy baseline resume",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_legacy,
    )
    stage_legacy = HillclimbStage(
        store=store,
        workspace_root=repo_legacy,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_legacy",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part2)}),
    )
    legacy_handle, _legacy_base = stage_legacy._ensure_sandbox(run_legacy)
    legacy_hashes = snapshot_frozen_harness(legacy_handle.workspace_path, cfg.frozen_harness_paths)
    legacy_head = _git(legacy_handle.workspace_path, "rev-parse", "HEAD").strip()
    store.append_event(
        run_id=run_legacy,
        stage="hillclimb",
        event_type="hillclimb.baseline_recorded",
        actor="hephaestus",
        payload={
            "config_id": cfg.config_id,
            "config_hash": cfg.content_hash,
            "baseline_metric": 100.0,
            "best_metric": 100.0,
            "direction": cfg.direction,
            "target_value": cfg.target_value,
            "metric_command": cfg.metric_command,
            "metric_regex": cfg.metric_regex,
            "write_scope": list(cfg.write_scope),
            "base_commit": legacy_head,
            "frozen_hashes": dict(legacy_hashes),
            "frozen_harness_hashes": dict(legacy_hashes),
        },
    )
    res_legacy = stage_legacy.hillclimb_loop(
        run_id=run_legacy,
        raw_input="Minimize score on legacy baseline",
        config=cfg,
        regression_commands=[reg_cmd],
    )
    rep_legacy = HillclimbReport.model_validate(res_legacy["hillclimb_report"])
    assert rep_legacy.best_metric == 100.0
    assert [row.decision for row in rep_legacy.rows] == ["revert", "revert"]
    assert "regression check" in rep_legacy.rows[0].reason


def test_resume_rebuilds_deleted_worktree_from_sqlite_base_commit_ignoring_host_commits(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo_rebuild_wt"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Rebuild deleted worktree on resume",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    cfg = _base_config(
        direction="minimize", target_value=15.0, max_iterations=2, plateau_patience=3
    )
    sandbox_root = tmp_path / "sandboxes"

    def _worker_part1(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            (req.workspace_path / "solver.py").write_text(
                "def score_value() -> int:\n    return 50\n"
                "def has_duplicate(nums: list[int]) -> bool:\n"
                "    return len(set(nums)) < len(nums)\n",
                encoding="utf-8",
            )
            return "HYPOTHESIS: First keep to 50"
        raise RuntimeError("interrupted before iter 2")

    with pytest.raises(RuntimeError, match="interrupted before iter 2"):
        hillclimb_loop(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            run_id=run_id,
            raw_input="Minimize score",
            config=cfg,
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=sandbox_root,
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part1)}),
        )

    # Remove the retained worktree + baseline and advance host HEAD with an unrelated README.md.
    shutil.rmtree(sandbox_root)
    _git(repo, "worktree", "prune")
    (repo / "README.md").write_text("unrelated host commit\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "unrelated host README")

    def _worker_part2(req: DriverTurnRequest) -> str:
        assert not (req.workspace_path / "README.md").exists()
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 15\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Reach target 15 after worktree rebuild"

    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Minimize score",
        config=cfg,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=sandbox_root,
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part2)}),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert report.stopped_reason == "target_reached"
    assert report.best_metric == 15.0
    assert [row.decision for row in report.rows] == ["keep", "keep"]


def test_verify_surface_variance_tolerance_retry_and_zero_kept_behavior(tmp_path: Path) -> None:
    repo = tmp_path / "repo_var"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Verify variance tolerance",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    def _worker(req: DriverTurnRequest) -> str:
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 46\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Vectorize core loop to 46.2x"

    seq_scores = iter(["SPEEDUP=1.0\n", "SPEEDUP=46.2\n"])
    cfg_max = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SPEEDUP=([0-9]+(?:\.[0-9]+)?)",
        direction="maximize",
        max_iterations=1,
        plateau_patience=2,
        write_scope=["solver.py"],
    )
    stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
        command_runner=lambda _cmd, **_kw: (0, next(seq_scores)),
    )
    res = stage.hillclimb_loop(run_id=run_id, raw_input="Maximize speedup", config=cfg_max)
    assert res["hillclimb_report"]["best_metric"] == 46.2

    # Invalid verify_tolerance_rel fails closed with ValueError.
    with pytest.raises(ValueError, match="verify_tolerance_rel"):
        stage.verify_surface(run_id=run_id, state=res, verify_tolerance_rel=1.0)
    with pytest.raises(ValueError, match="verify_tolerance_rel"):
        stage.verify_surface(run_id=run_id, state=res, verify_tolerance_rel=-0.05)

    # Regression below baseline fails immediately without retrying.
    below_base_calls: list[str] = []

    def _below_base(cmd: str, **_kw: object) -> tuple[int, str]:
        below_base_calls.append(cmd)
        return (0, "SPEEDUP=0.95\n")

    below_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        command_runner=_below_base,
    )
    with pytest.raises(HillclimbPause, match=r"hillclimb_metric=fail.*0\.95"):
        below_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert len(below_base_calls) == 1

    # Persistent severe regression (still > baseline, outside 15% band on both attempts) fails.
    severe_vals = iter([(0, "SPEEDUP=35.0\n"), (0, "SPEEDUP=34.0\n")])
    severe_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        command_runner=lambda _cmd, **_kw: next(severe_vals),
    )
    with pytest.raises(HillclimbPause, match=r"hillclimb_metric=fail.*attempts=\[35\.0, 34\.0\]"):
        severe_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)

    # Error on retry fails closed as inconclusive.
    retry_err_vals = iter([(0, "SPEEDUP=35.0\n"), (1, "boom\n")])
    retry_err_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        command_runner=lambda _cmd, **_kw: next(retry_err_vals),
    )
    with pytest.raises(HillclimbPause, match="hillclimb_metric=inconclusive"):
        retry_err_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)

    # Transient jitter on attempt 1 recovered on retry passes and promotes.
    jitter_vals = iter([(0, "SPEEDUP=35.0\n"), (0, "SPEEDUP=43.0\n")])
    jitter_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        command_runner=lambda _cmd, **_kw: next(jitter_vals),
    )
    ok_retry = jitter_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=False)
    assert ok_retry["surface_verification"]["passed"] is True

    # Normal within-tolerance variance (42.5 vs 46.2 = -8%) passes in 1 run and promotes cleanly.
    within_calls: list[str] = []

    def _within_band(cmd: str, **_kw: object) -> tuple[int, str]:
        within_calls.append(cmd)
        return (0, "SPEEDUP=42.5\n")

    within_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sandboxes",
        command_runner=_within_band,
    )
    promoted = within_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert len(within_calls) == 1
    assert promoted["surface_verification"]["passed"] is True
    assert promoted["applied_paths"] == ["solver.py"]
    assert "return 46" in (repo / "solver.py").read_text(encoding="utf-8")

    # Zero-kept run does not block on baseline timing jitter and leaves host files untouched.
    repo_zero = tmp_path / "repo_zero"
    _init_opt_repo(repo_zero)
    run_zero = store.create_run(
        title="Zero kept baseline jitter",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo_zero,
    )
    zero_vals = iter([(0, "SPEEDUP=1.01\n"), (0, "SPEEDUP=0.95\n"), (0, "SPEEDUP=0.97\n")])
    stage_zero = HillclimbStage(
        store=store,
        workspace_root=repo_zero,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_zero",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
        command_runner=lambda _cmd, **_kw: next(zero_vals),
    )
    res_zero = stage_zero.hillclimb_loop(run_id=run_zero, raw_input="No win", config=cfg_max)
    assert res_zero["hillclimb_report"]["kept_iterations"] == 0
    verified_zero = stage_zero.verify_surface(
        run_id=run_zero, state=res_zero, apply_to_workspace=True
    )
    assert verified_zero["surface_verification"]["passed"] is True
    assert verified_zero["applied_paths"] == []


def test_marginal_noise_keep_retains_plateau_counter_and_resumes_idempotently(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo_marginal"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Marginal noise keep plateau",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SPEEDUP=([0-9]+(?:\.[0-9]+)?)",
        direction="maximize",
        max_iterations=8,
        plateau_patience=3,
        write_scope=["solver.py"],
    )
    # baseline=10.0, iter1=20.0 (+100% meaningful -> cni=0), iter2=19.0 (revert -> cni=1),
    # iter3=20.1 (+0.5% marginal keep -> cni=2), interrupt on iter4, resume -> iter4=20.2
    # (+0.5% -> cni=3 plateau!).
    scores_part1 = iter(["SPEEDUP=10.0\n", "SPEEDUP=20.0\n", "SPEEDUP=19.0\n", "SPEEDUP=20.1\n"])

    def _worker_part1(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 4:
            raise RuntimeError("interrupted on iter 4")
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {it}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return f"**HYPOTHESIS**: Candidate edit {it}"

    with pytest.raises(RuntimeError, match="interrupted on iter 4"):
        hillclimb_loop(
            store=store,
            workspace_root=repo,
            provider=_mock_provider([]),
            run_id=run_id,
            raw_input="Maximize speedup",
            config=cfg,
            artifacts_root=tmp_path / "artifacts",
            sandbox_root=tmp_path / "sb_marginal",
            execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
            driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part1)}),
            command_runner=lambda _cmd, **_kw: (0, next(scores_part1)),
        )

    scores_part2 = iter(["SPEEDUP=20.2\n"])

    def _worker_part2(req: DriverTurnRequest) -> str:
        it = int(req.actor.rsplit("_", 1)[-1])
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {it}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return f"- HYPOTHESIS: Candidate edit {it}"

    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Maximize speedup",
        config=cfg,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_marginal",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker_part2)}),
        command_runner=lambda _cmd, **_kw: (0, next(scores_part2)),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert report.stopped_reason == "plateau"
    assert len(report.rows) == 4
    assert [row.decision for row in report.rows] == ["keep", "revert", "keep", "keep"]
    assert report.best_metric == 20.2
    assert report.rows[0].hypothesis == "Candidate edit 1"
    assert report.rows[3].hypothesis == "Candidate edit 4"
    assert "marginal <1.5%" in report.rows[2].reason
    assert "marginal <1.5%" in report.rows[3].reason


def test_high_signal_failure_diagnostic_and_last_attempt_feedback_and_protocol_prompt(
    tmp_path: Path,
) -> None:
    definition = load_workflow("pstack_hillclimb")
    by_name = {node.name: node for node in definition.nodes}
    assert by_name["explore"].params.get("max_steps") == 4
    assert by_name["hillclimb"].params.get("max_steps") is None

    repo = tmp_path / "repo_diag"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="High signal failure handoff",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SPEEDUP=([0-9]+(?:\.[0-9]+)?)",
        direction="maximize",
        max_iterations=2,
        plateau_patience=3,
        write_scope=["solver.py"],
    )
    prompts_seen: list[tuple[str, str]] = []
    cmd_outputs = iter(
        [
            (0, "SPEEDUP=1.0\n"),
            (
                1,
                '{"cpu_pin_applied": true, "error": "Candidate failed is_solution during warmup 0 '
                'on seed 101", "pinned_cpu": 0, "speedup": 0.0, "split": "dev", "valid": false}\n'
                "SPEEDUP=0.0\n",
            ),
            (0, "SPEEDUP=4.5\n"),
        ]
    )

    def _worker(req: DriverTurnRequest) -> str:
        prompts_seen.append((req.system_prompt, req.user_prompt))
        it = int(req.actor.rsplit("_", 1)[-1])
        (req.workspace_path / "solver.py").write_text(
            f"def score_value() -> int:\n    return {it * 10}\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return f"HYPOTHESIS: Attempt {it} sparse power iteration"

    res = hillclimb_loop(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        run_id=run_id,
        raw_input="Optimize PageRank",
        config=cfg,
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_diag",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
        command_runner=lambda _cmd, **_kw: next(cmd_outputs),
    )
    report = HillclimbReport.model_validate(res["hillclimb_report"])
    assert [row.decision for row in report.rows] == ["error", "keep"]
    assert "Candidate failed is_solution during warmup 0 on seed 101" in report.rows[0].reason
    assert "cpu_pin_applied" not in report.rows[0].reason

    sys_p1, user_p1 = prompts_seen[0]
    assert "AUTOMATICALLY runs" in sys_p1
    assert "NEVER revert your own edit" in sys_p1
    assert "Last attempt feedback" not in user_p1

    _sys_p2, user_p2 = prompts_seen[1]
    assert "Last attempt feedback (iter 1 [error], reverted):" in user_p2
    assert "Candidate failed is_solution during warmup 0 on seed 101" in user_p2
    assert "Reverted diff stat:" in user_p2
    assert "solver.py" in user_p2


def test_codex_r1_regressions_dirty_retry_overflow_exact_threshold_and_untracked(
    tmp_path: Path,
) -> None:
    from olympus.stages.hillclimb import (
        _extract_metric_diagnostic,
        _is_meaningful_improvement,
    )

    # 1. Exact 1.5% relative improvement is meaningful despite IEEE-754 rounding.
    assert _is_meaningful_improvement(1.0, 1.015, "maximize") is True
    assert _is_meaningful_improvement(1.0, 0.985, "minimize") is True
    assert _is_meaningful_improvement(1.0, 1.0149, "maximize") is False

    # 2. Huge integer JSON speedup (10**309) and bool speedup do not raise OverflowError.
    huge_json = f'{{"error": "boom", "speedup": {10**309}, "valid": false}}\n'
    diag = _extract_metric_diagnostic(huge_json)
    assert "boom" in diag
    assert "speedup=" in diag
    bool_json = '{"error": "bad", "speedup": true, "valid": false}\n'
    assert "speedup=" not in _extract_metric_diagnostic(bool_json)

    # 3. verify_surface refuses to retry if attempt 1 dirtied the sandbox (even if attempt 2
    #    would clean it up), and passing summary includes measured/best/baseline.
    repo = tmp_path / "repo_dirty_retry"
    _init_opt_repo(repo)
    store = RunStore(tmp_path / "olympus.sqlite")
    run_id = store.create_run(
        title="Dirty retry guard",
        mode=RunMode.EXECUTION,
        workflow_name="pstack_hillclimb",
        workspace_root=repo,
    )
    cfg = HillclimbConfig(
        frozen_harness_paths=["bench.py"],
        metric_command=f"{sys.executable} bench.py",
        metric_regex=r"SPEEDUP=([0-9]+(?:\.[0-9]+)?)",
        direction="maximize",
        max_iterations=2,
        plateau_patience=2,
        write_scope=["solver.py", "helper.py"],
    )
    sandboxes: list[Path] = []
    loop_scores = iter(
        [
            (0, "SPEEDUP=1.0\n"),
            (1, huge_json),
            (0, "SPEEDUP=46.2\n"),
        ]
    )
    prompts_seen: list[str] = []

    def _worker(req: DriverTurnRequest) -> str:
        sandboxes.append(req.workspace_path)
        prompts_seen.append(req.user_prompt)
        it = int(req.actor.rsplit("_", 1)[-1])
        if it == 1:
            (req.workspace_path / "helper.py").write_text("X = 1\n", encoding="utf-8")
            return "HYPOTHESIS: Add untracked helper"
        (req.workspace_path / "solver.py").write_text(
            "def score_value() -> int:\n    return 46\n"
            "def has_duplicate(nums: list[int]) -> bool:\n"
            "    return len(set(nums)) < len(nums)\n",
            encoding="utf-8",
        )
        return "HYPOTHESIS: Optimize solver to 46.2x"

    stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_dirty",
        execution_drivers=ExecutionDriversConfig.resolve(worker_driver="scripted"),
        driver_registry=DriverRegistry({"scripted": _ScriptedDriver(_worker)}),
        command_runner=lambda _cmd, **_kw: next(loop_scores),
    )
    res = stage.hillclimb_loop(run_id=run_id, raw_input="Optimize", config=cfg)
    assert [row["decision"] for row in res["hillclimb_report"]["rows"]] == ["error", "keep"]
    # Untracked file from iter 1 appears in iter 2 reverted diff stat.
    assert "helper.py | (untracked)" in prompts_seen[1]

    ws = sandboxes[-1]
    retry_calls = 0

    def _mutating_first_attempt(_cmd: str, **_kw: object) -> tuple[int, str]:
        nonlocal retry_calls
        retry_calls += 1
        marker = ws / "sneaky_side_effect.tmp"
        if retry_calls == 1:
            marker.write_text("dirty", encoding="utf-8")
            return (0, "SPEEDUP=35.0\n")
        marker.unlink(missing_ok=True)
        return (0, "SPEEDUP=43.0\n")

    dirty_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_dirty",
        command_runner=_mutating_first_attempt,
    )
    with pytest.raises(HillclimbPause, match="mutated sandbox before retry"):
        dirty_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    assert retry_calls == 1
    (ws / "sneaky_side_effect.tmp").unlink()

    clean_stage = HillclimbStage(
        store=store,
        workspace_root=repo,
        provider=_mock_provider([]),
        artifacts_root=tmp_path / "artifacts",
        sandbox_root=tmp_path / "sb_dirty",
        command_runner=lambda _cmd, **_kw: (0, "SPEEDUP=43.5\n"),
    )
    ok = clean_stage.verify_surface(run_id=run_id, state=res, apply_to_workspace=True)
    summary = ok["surface_verification"]["summary"]
    assert "Verified metric=43.5" in summary
    assert "best=46.2" in summary
    assert "baseline=1" in summary
