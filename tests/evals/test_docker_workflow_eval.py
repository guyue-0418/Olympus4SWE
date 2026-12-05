"""Unit and real-shell behavior tests for the local Docker workflow A/B evaluator."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.evals.benchmarks.docker_workflow_eval import (
    DEFAULT_GATEWAY_RELAY_CONTAINER_DIR,
    DEFAULT_NETWORK_MODE,
    DEFAULT_PURE_PI_CFG_DIR,
    DEFAULT_PURE_PI_EVENTS_PATH,
    DEFAULT_PURE_PI_SKILLS_PROMPT_PATH,
    PI_PSTACK_SKILL_WORKFLOW,
    PURE_PI_DEFAULT_TOOLS,
    PURE_PI_PSTACK_SKILL_FILES,
    PURE_PI_WORKFLOW,
    DockerBenchmarkTask,
    DockerWorkflowContainer,
    DockerWorkflowEvaluator,
    EvalRunOptions,
    HostPiLayout,
    LocalGatewayRelay,
    LocalGatewayTarget,
    ModelPricing,
    StallDetectionConfig,
    StallMonitor,
    StallProbeSnapshot,
    TrialResult,
    WorkflowArmSpec,
    _arm_needs_pi,
    _arm_requires_pi,
    _arm_uses_opencode,
    _contains_credentials,
    _last_trace_node,
    _redact_structure,
    _redact_text,
    build_arg_parser,
    build_gateway_relay_command,
    build_git_sanitize_command,
    build_node_trace_command,
    build_patch_capture_command,
    build_pure_pi_command,
    build_pure_pi_events_read_command,
    build_session_start_command,
    build_stall_probe_command,
    build_terminate_pgid_command,
    classify_failure,
    discover_local_gateway_targets,
    discover_tasks,
    effective_subprocess_timeout,
    extract_error_signature,
    format_agent_timeout,
    load_key_ledger_pricing,
    load_pstack_skill_prompt,
    main,
    parse_git_sanitize_stdout,
    parse_node_trace_stdout,
    parse_patch_capture_stdout,
    parse_pure_pi_jsonl,
    parse_reward_text,
    parse_stall_probe_stdout,
    render_scorecard_markdown,
    resolve_docker_network_arg,
    resolve_pure_pi_gateway,
    summarize_scorecard,
    validate_agent_timeout,
    write_scorecard_artifacts,
)
from tests.evals.benchmarks.local_docker_judge import DockerCli
from tests.evals.benchmarks.token_usage import BUDGET_SETTLED_DB_MARKER, zero_token_usage


def _make_task(
    root: Path,
    name: str,
    *,
    category: str = "debugging",
    difficulty: str = "medium",
    image: str = "example/bench:latest",
    instruction: str = "Fix the bug in module foo.",
    with_hillclimb: bool = False,
) -> Path:
    task_dir = root / name
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "instruction.md").write_text(instruction, encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    (task_dir / "task.toml").write_text(
        f"""
[metadata]
category = "{category}"
difficulty = "{difficulty}"
language = "python"

[agent]
timeout_sec = 300

[verifier]
timeout_sec = 120

[environment]
docker_image = "{image}"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    if with_hillclimb:
        (task_dir / "hillclimb_config.json").write_text(
            json.dumps({"metric_command": "pytest -q", "direction": "minimize"}),
            encoding="utf-8",
        )
    return task_dir


def _make_source_checkout(root: Path) -> Path:
    src = root / "olympus-src"
    (src / "src" / "olympus").mkdir(parents=True)
    (src / "pyproject.toml").write_text('[project]\nname = "olympus4swe"\n', encoding="utf-8")
    (src / "src" / "olympus" / "__init__.py").write_text("", encoding="utf-8")
    return src


class _FakeDockerRunner:
    """In-memory stub for ``subprocess.run`` driven by ``DockerCli``."""

    def __init__(
        self,
        *,
        envelope_by_workflow: dict[str, dict[str, Any]],
        reward_by_workflow: dict[str, str | None],
        patch_by_workflow: dict[str, str] | None = None,
        db_budget_by_workflow: dict[str, list[Any]] | None = None,
        trace_events: list[dict[str, Any]] | None = None,
        timeout_workflows: set[str] | None = None,
        verifier_timeout_workflows: set[str] | None = None,
        discovered_repo: str | None = "/workspace/repo/proj",
        fail_ready_probe: bool = False,
    ) -> None:
        self.calls: list[list[str]] = []
        self.envelope_by_workflow = envelope_by_workflow
        self.reward_by_workflow = reward_by_workflow
        self.patch_by_workflow = patch_by_workflow or {}
        self.db_budget_by_workflow = db_budget_by_workflow or {}
        self.trace_events = trace_events or []
        self.timeout_workflows = timeout_workflows or set()
        self.verifier_timeout_workflows = verifier_timeout_workflows or set()
        self.discovered_repo = discovered_repo
        self.fail_ready_probe = fail_ready_probe
        self._active_workflow = "unknown"

    def __call__(
        self,
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        sub = argv[1] if len(argv) > 1 else ""
        if sub == "run":
            return subprocess.CompletedProcess(argv, 0, stdout="cid-123\n", stderr="")
        if sub in {"cp", "rm"}:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if sub == "exec":
            cmd = argv[-1]
            if cmd == "true":
                code = 1 if self.fail_ready_probe else 0
                return subprocess.CompletedProcess(argv, code, stdout="", stderr="")
            if "# OLYMPUS_PI_PROVISION" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, stdout="OLYMPUS_PI_BIN=/tmp/olympus-pi/bin/pi\n", stderr=""
                )
            if "tar -xzf" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, stdout="/opt/olympus/venv/bin/olympus\n", stderr=""
                )
            if "--is-inside-work-tree" in cmd:
                ok = bool(self.discovered_repo)
                return subprocess.CompletedProcess(
                    argv, 0 if ok else 128, stdout="true\n" if ok else "", stderr=""
                )
            if "# OLYMPUS_GATEWAY_RELAY" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, stdout="OLYMPUS_GATEWAY_RELAY_READY\n", stderr=""
                )
            if "# OLYMPUS_GIT_SANITIZE" in cmd:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=(
                        'OLYMPUS_GIT_SANITIZED={"head":"deadbeef","commit_count":1,'
                        '"ref_count":0,"remote_count":0}\n'
                    ),
                    stderr="",
                )
            if "rev-parse --verify HEAD" in cmd:
                return subprocess.CompletedProcess(argv, 0, stdout="deadbeef\n", stderr="")
            if "OLYMPUS_REPO=" in cmd:
                stdout = f"OLYMPUS_REPO={self.discovered_repo}\n" if self.discovered_repo else ""
                return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")
            if "TERMINATED_NO_PGID" in cmd:
                return subprocess.CompletedProcess(argv, 0, stdout="TERMINATED\n", stderr="")
            if " session start " in cmd:
                for wf in self.envelope_by_workflow:
                    if f"--workflow {wf}" in cmd or f"--workflow '{wf}'" in cmd:
                        self._active_workflow = wf
                        break
                if self._active_workflow in self.timeout_workflows:
                    raise subprocess.TimeoutExpired(argv, timeout or 10)
                env = self.envelope_by_workflow[self._active_workflow]
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(env), stderr="")
            if BUDGET_SETTLED_DB_MARKER in cmd:
                payload = self.db_budget_by_workflow.get(self._active_workflow)
                stdout = json.dumps(payload) if payload else ""
                return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")
            if "# OLYMPUS_NODE_TRACE" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, stdout=json.dumps(self.trace_events), stderr=""
                )
            if "# OLYMPUS_DRIVERS_USED" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, stdout=json.dumps(["pi"]), stderr=""
                )
            if "# OLYMPUS_PATCH_CAPTURE" in cmd:
                patch = self.patch_by_workflow.get(
                    self._active_workflow,
                    "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n"
                    "@@ -1 +1 @@\n-old\n+new\n",
                )
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    stdout=json.dumps(
                        {
                            "patch": patch,
                            "untracked_total": 0,
                            "untracked_truncated": False,
                            "binary_untracked": [],
                        }
                    ),
                    stderr="",
                )
            if "bash /tests/test.sh" in cmd:
                if self._active_workflow in self.verifier_timeout_workflows:
                    raise subprocess.TimeoutExpired(argv, timeout or 10)
                reward = self.reward_by_workflow.get(self._active_workflow)
                parsed = parse_reward_text(reward)
                exit_code = 0 if parsed is not None and parsed >= 1.0 else 1
                stderr = "" if exit_code == 0 else "AssertionError: expected fixed behavior"
                return subprocess.CompletedProcess(
                    argv, exit_code, stdout="running tests...\n", stderr=stderr
                )
            if "/logs/verifier/reward.txt" in cmd:
                reward = self.reward_by_workflow.get(self._active_workflow)
                if reward is None:
                    return subprocess.CompletedProcess(argv, 44, stdout="", stderr="")
                return subprocess.CompletedProcess(argv, 0, stdout=f"{reward}\n", stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def test_real_shell_patch_capture_tracks_modified_untracked_and_invalid_base(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Eval"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "eval@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "new_file.py").write_text("y = 3\n", encoding="utf-8")
    (repo / "extra.py").write_text("z = 4\n", encoding="utf-8")

    cmd = build_patch_capture_command(str(repo), base_sha, max_untracked_files=1)
    proc = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    patch, status = parse_patch_capture_stdout(proc.stdout)
    assert "-x = 1" in patch and "+x = 2" in patch
    assert "+z = 4" in patch or "+y = 3" in patch
    assert "untracked_truncated(total=2)" in status

    bad_cmd = build_patch_capture_command(str(repo), "0000000000000000000000000000000000000000")
    bad_proc = subprocess.run(["/bin/sh", "-c", bad_cmd], capture_output=True, text=True)
    assert bad_proc.returncode == 2


def test_discover_tasks_filters_and_sorts_deterministically(tmp_path: Path) -> None:
    _make_task(tmp_path, "swebenchpro_b", category="debugging")
    _make_task(tmp_path, "swebenchpro_a", category="debugging")
    _make_task(tmp_path, "deepswe_c", category="feature_request")
    (tmp_path / "not_a_task").mkdir()

    filtered = discover_tasks(tmp_path, categories=["debugging"], prefix="swebenchpro_")
    assert [t.task_id for t in filtered] == ["swebenchpro_a", "swebenchpro_b"]

    limited = discover_tasks(tmp_path, categories=["debugging"], limit=1)
    assert [t.task_id for t in limited] == ["swebenchpro_a"]

    explicit = discover_tasks(tmp_path, task_ids=["deepswe_c", "swebenchpro_b"])
    assert [t.task_id for t in explicit] == ["deepswe_c", "swebenchpro_b"]


def test_strict_reward_parser_and_secret_redaction_and_last_node() -> None:
    assert parse_reward_text("1\n") == 1.0
    assert parse_reward_text("0.75") == 0.75
    assert parse_reward_text("error 200") is None
    assert parse_reward_text("") is None
    assert parse_reward_text(None) is None

    redacted = _redact_text(
        '{"api_key": "secret-val-12345"} Authorization: Bearer tok_987654321 sk-abcdefghijklmno',
        secrets=("secret-val-12345",),
    )
    assert "secret-val-12345" not in redacted
    assert "tok_987654321" not in redacted
    assert "sk-abcdefghijklmno" not in redacted

    trace = [
        {"stage": "craft", "event_type": "craft.build_failed", "summary": {"node": "build"}},
        {"stage": "session", "event_type": "session.failed", "summary": {"error": "boom"}},
    ]
    assert _last_trace_node(trace) == "build (craft.build_failed)"

    cmd = build_node_trace_command("/tmp/state/olympus.db", "run-1")
    assert "olympus.db" in cmd
    assert parse_node_trace_stdout('noise\n[{"seq":1,"event_type":"craft.build_completed"}]\n') == [
        {"seq": 1, "event_type": "craft.build_completed"}
    ]

    assert classify_failure(
        resolved=True, status="completed", patch_lines=2, timed_out=False, infra_error=False
    ) == "passed"
    assert classify_failure(
        resolved=True,
        status="timeout",
        patch_lines=2,
        timed_out=True,
        infra_error=False,
    ) == "timeout"
    assert classify_failure(
        resolved=False,
        status="completed",
        patch_lines=2,
        timed_out=False,
        infra_error=False,
        verifier_status="missing_reward",
    ) == "verifier_error"


def test_long_inline_hillclimb_json_does_not_raise_enametoolong(tmp_path: Path) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "perf_1", category="perf")
    source_root = _make_source_checkout(tmp_path)
    long_json = json.dumps({"metric_command": "pytest -q " + "x" * 300, "direction": "minimize"})

    runner = _FakeDockerRunner(
        envelope_by_workflow={
            "pstack_hillclimb": {
                "run_id": "run-hill",
                "status": "completed",
                "message": "done",
                "workflow": "pstack_hillclimb",
            }
        },
        reward_by_workflow={"pstack_hillclimb": "1"},
    )
    evaluator = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out", source_root=source_root),
        cli=DockerCli(runner=runner),
    )
    task = DockerBenchmarkTask.from_dir(tasks_root / "perf_1")
    arm = WorkflowArmSpec(
        label="hill",
        workflow="pstack_hillclimb",
        hillclimb_config=long_json,
        extra_cli_args=("--thinking", "low"),
    )
    result = asyncio.run(evaluator.run_trial(task, arm))
    assert result.resolved is True
    session_calls = [c[-1] for c in runner.calls if c[1] == "exec" and " session start " in c[-1]]
    assert len(session_calls) == 1
    assert "--hillclimb-config /tmp/olympus-hillclimb-config.json" in session_calls[0]
    assert "--thinking low" in session_calls[0]


def test_end_to_end_matrix_resume_fingerprint_and_scorecard(tmp_path: Path) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "bug_1", category="debugging")
    source_root = _make_source_checkout(tmp_path)
    providers_file = tmp_path / "providers.json"
    providers_file.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "id": "acme",
                        "default": True,
                        "default_model": "demo-flash",
                        "endpoints": [{"api_key": "super-secret-key-99999"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    runner = _FakeDockerRunner(
        envelope_by_workflow={
            "pstack_bugfix": {
                "run_id": "run-bugfix",
                "status": "completed",
                "message": "Fixed using super-secret-key-99999",
                "workflow": "pstack_bugfix",
                "token_usage": {
                    "llm_calls": 4,
                    "input_tokens": 40_000,
                    "output_tokens": 6_000,
                    "reasoning_tokens": 1_000,
                    "cache_read_tokens": 10_000,
                    "cache_write_tokens": 0,
                },
            },
            "repo_fast_patch": {
                "run_id": "run-fast",
                "status": "completed",
                "message": "Patched quickly.",
                "workflow": "repo_fast_patch",
            },
        },
        db_budget_by_workflow={
            "repo_fast_patch": [
                [
                    "hephaestus",
                    {
                        "used": 2,
                        "input_tokens": 15_000,
                        "output_tokens": 2_000,
                        "reasoning_tokens": 0,
                        "cache_read_tokens": 5_000,
                        "cache_write_tokens": 0,
                    },
                ]
            ]
        },
        reward_by_workflow={"pstack_bugfix": "1", "repo_fast_patch": "0"},
        trace_events=[
            {
                "seq": 1,
                "stage": "craft",
                "event_type": "craft.verify_recorded",
                "actor": "argus",
                "created_at": "2026-11-29T00:00:00Z",
                "summary": {"node": "verify_surface", "passed": True},
            }
        ],
    )
    options = EvalRunOptions(
        output_dir=out_dir,
        source_root=source_root,
        providers_file=providers_file,
        pricing_by_model={
            "demo-flash": ModelPricing(
                input_per_1m=0.80, output_per_1m=2.70, cached_input_per_1m=0.10, currency="CNY"
            )
        },
    )
    evaluator = DockerWorkflowEvaluator(options, cli=DockerCli(runner=runner))
    tasks = discover_tasks(tasks_root)
    arms = [
        WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix", provider="acme"),
        WorkflowArmSpec(label="repo_fast_patch", workflow="repo_fast_patch", provider="acme"),
    ]

    results = asyncio.run(evaluator.run_matrix(tasks, arms, concurrency=1))
    by_arm = {r.arm: r for r in results}
    assert by_arm["pstack_bugfix"].resolved is True
    assert by_arm["pstack_bugfix"].model == "demo-flash"
    assert by_arm["pstack_bugfix"].estimated_cost is not None
    assert by_arm["repo_fast_patch"].token_usage["total_tokens"] == 22_000

    env_text = (Path(by_arm["pstack_bugfix"].artifact_dir) / "envelope.json").read_text()
    assert "super-secret-key-99999" not in env_text

    # Resume reuses cache when fingerprint matches (only read-only image inspect may run).
    exec_calls_before = [c for c in runner.calls if c[1:3] != ["image", "inspect"]]
    asyncio.run(evaluator.run_matrix(tasks, arms, concurrency=1))
    exec_calls_after = [c for c in runner.calls if c[1:3] != ["image", "inspect"]]
    assert len(exec_calls_after) == len(exec_calls_before)

    # Changing model invalidates fingerprint and triggers re-execution.
    changed_arms = [
        WorkflowArmSpec(
            label="pstack_bugfix",
            workflow="pstack_bugfix",
            provider="acme",
            model="demo-coder",
        )
    ]
    asyncio.run(evaluator.run_matrix(tasks, changed_arms, concurrency=1))
    exec_calls_changed = [c for c in runner.calls if c[1:3] != ["image", "inspect"]]
    assert len(exec_calls_changed) > len(exec_calls_after)

    json_path, md_path, scorecard = write_scorecard_artifacts(
        out_dir,
        results,
        arm_order=["pstack_bugfix", "repo_fast_patch"],
        task_order=["bug_1"],
    )
    assert json_path.is_file() and md_path.is_file()
    md = render_scorecard_markdown(scorecard)
    assert "Avg Verifier (s)" in md
    assert "## Head-to-Head (`pstack_bugfix` vs `repo_fast_patch`)" in md


def test_agent_timeout_terminates_pgid_skips_verifier_and_stays_timeout(tmp_path: Path) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "slow_bug")
    source_root = _make_source_checkout(tmp_path)

    runner = _FakeDockerRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "", "status": "failed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
        timeout_workflows={"pstack_bugfix"},
    )
    evaluator = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out", source_root=source_root),
        cli=DockerCli(runner=runner),
    )
    result = asyncio.run(
        evaluator.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "slow_bug"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert result.resolved is False
    assert result.status == "timeout"
    assert result.failure_category == "timeout"
    assert any("TERMINATED_NO_PGID" in c[-1] for c in runner.calls if c[1] == "exec")
    assert not any("bash /tests/test.sh" in c[-1] for c in runner.calls if c[1] == "exec")


def test_missing_reward_and_verifier_timeout_classified_separately(tmp_path: Path) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "broken_verifier")
    source_root = _make_source_checkout(tmp_path)

    runner_missing = _FakeDockerRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r1", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": None},
    )
    ev1 = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out1", source_root=source_root),
        cli=DockerCli(runner=runner_missing),
    )
    res1 = asyncio.run(
        ev1.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "broken_verifier"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert res1.resolved is False
    assert res1.reward is None
    assert res1.failure_category == "verifier_error"

    runner_timeout = _FakeDockerRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r2", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
        verifier_timeout_workflows={"pstack_bugfix"},
    )
    ev2 = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out2", source_root=source_root),
        cli=DockerCli(runner=runner_timeout),
    )
    res2 = asyncio.run(
        ev2.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "broken_verifier"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert res2.resolved is False
    assert res2.failure_category == "verifier_timeout"

    sc = summarize_scorecard([res1, res2])
    assert sc["arm_summaries"]["pstack_bugfix"]["valid_trials"] == 0
    assert sc["arm_summaries"]["pstack_bugfix"]["infra_or_verifier_errors"] == 2


def test_container_create_cleans_up_on_cancellation_and_slug_collision_rejected(
    tmp_path: Path,
) -> None:
    runner = _FakeDockerRunner(
        envelope_by_workflow={},
        reward_by_workflow={},
        fail_ready_probe=True,
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        asyncio.run(
            DockerWorkflowContainer.create(
                image="example:latest",
                cli=DockerCli(runner=runner),
                ready_timeout_sec=0.05,
            )
        )
    assert any(c[1] == "rm" and c[2] == "-f" for c in runner.calls)

    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1")
    ev = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out", source_root=_make_source_checkout(tmp_path)),
        cli=DockerCli(runner=runner),
    )
    with pytest.raises(ValueError, match="artifact directory collision"):
        asyncio.run(
            ev.run_matrix(
                discover_tasks(tasks_root),
                [
                    WorkflowArmSpec(label="a/b", workflow="pstack_bugfix"),
                    WorkflowArmSpec(label="a-b", workflow="repo_fast_patch"),
                ],
            )
        )


def test_load_pricing_and_cli_arm_arg_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
pools:
  acme:
    currency: CNY
    pricing:
      demo-flash:
        currency: CNY
        input_per_1m: "0.80"
        output_per_1m: "2.70"
        cached_input_per_1m: "0.10"
        cache_write_per_1m: "1.25"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    pricing = load_key_ledger_pricing(cfg)
    assert pricing["demo-flash"].estimate(
        {"input_tokens": 1_000_000, "output_tokens": 500_000, "cache_read_tokens": 2_000_000}
    ) == pytest.approx(2.35)

    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1", category="debugging")
    rc = main(
        [
            "--tasks-root",
            str(tasks_root),
            "--arm",
            "pstack_bugfix",
            "--arm",
            "arena=pstack_arena",
            "--arm-arg",
            "arena:--thinking medium",
            "--output-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["arms"][1]["extra_cli_args"] == ["--thinking", "medium"]

    cmd = build_session_start_command(
        olympus_bin="/opt/olympus/venv/bin/olympus",
        workspace="/app",
        state_dir="/tmp/state",
        arm=WorkflowArmSpec(
            label="arena", workflow="pstack_arena", extra_cli_args=("--thinking", "low")
        ),
    )
    assert "--thinking low" in cmd

    sample = [
        TrialResult(
            task_id="t1",
            category="debugging",
            arm="pstack_bugfix",
            workflow="pstack_bugfix",
            model="m",
            image="img",
            resolved=True,
            reward=1.0,
            status="completed",
            failure_category="passed",
            run_id="r1",
            setup_duration_sec=5.0,
            agent_duration_sec=30.0,
            verifier_duration_sec=4.0,
            total_duration_sec=39.0,
            token_usage={
                **zero_token_usage(),
                "total_tokens": 1000,
                "input_tokens": 800,
                "output_tokens": 200,
            },
            estimated_cost=0.01,
            cost_currency="CNY",
            patch_lines=10,
            patch_files=["a.py"],
            node_trace=[],
            last_node="verify_surface",
            failure_excerpt="",
            verifier_tail="",
            artifact_dir="/tmp/t1",
        )
    ]
    assert summarize_scorecard(sample)["arm_summaries"]["pstack_bugfix"]["resolve_rate"] == 1.0


def test_real_posix_sh_terminate_pgid_kills_process_group(tmp_path: Path) -> None:
    pgid_file = tmp_path / "agent.pgid"
    proc = subprocess.Popen(
        ["/bin/sh", "-c", f'printf "%s\\n" "$$" > {pgid_file}; sleep 30 & wait'],
        start_new_session=True,
    )
    try:
        for _ in range(40):
            if pgid_file.is_file() and pgid_file.read_text().strip():
                break
            subprocess.run(["sleep", "0.05"], check=False)
        term_cmd = build_terminate_pgid_command(str(pgid_file))
        res = subprocess.run(["/bin/sh", "-c", term_cmd], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert "TERMINATED" in res.stdout
        assert proc.wait(timeout=3) != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def test_fingerprint_is_deterministic_across_instances_and_sensitive_to_configs(
    tmp_path: Path,
) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1")
    source_root = _make_source_checkout(tmp_path)
    providers = tmp_path / "providers.json"
    providers.write_text(
        json.dumps({"providers": [{"id": "acme", "default": True, "default_model": "m1"}]}),
        encoding="utf-8",
    )
    hc_file = tmp_path / "hc.json"
    hc_file.write_text(json.dumps({"metric_command": "echo 1"}), encoding="utf-8")

    task = DockerBenchmarkTask.from_dir(tasks_root / "t1")
    arm = WorkflowArmSpec(
        label="hill", workflow="pstack_hillclimb", provider="acme", hillclimb_config=str(hc_file)
    )
    opts = EvalRunOptions(
        output_dir=tmp_path / "out", source_root=source_root, providers_file=providers
    )

    ev1 = DockerWorkflowEvaluator(opts)
    _, src1 = ev1._ensure_source_archive()
    fp1 = ev1._trial_fingerprint(task, arm, source_digest=src1, image="img:1")

    ev2 = DockerWorkflowEvaluator(opts)
    _, src2 = ev2._ensure_source_archive()
    fp2 = ev2._trial_fingerprint(task, arm, source_digest=src2, image="img:1")
    assert src1 == src2
    assert fp1 == fp2

    providers.write_text(
        json.dumps({"providers": [{"id": "acme", "default": True, "default_model": "m2"}]}),
        encoding="utf-8",
    )
    fp_model_changed = ev2._trial_fingerprint(task, arm, source_digest=src2, image="img:1")
    assert fp_model_changed != fp1

    hc_file.write_text(json.dumps({"metric_command": "echo 2"}), encoding="utf-8")
    fp_hc_changed = ev2._trial_fingerprint(task, arm, source_digest=src2, image="img:1")
    assert fp_hc_changed != fp_model_changed


def test_create_waits_for_docker_run_before_rm_on_cancellation() -> None:
    import threading

    run_started = threading.Event()
    allow_run_finish = threading.Event()
    order: list[str] = []

    def runner(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        sub = argv[1]
        if sub == "run":
            run_started.set()
            allow_run_finish.wait(timeout=5)
            order.append("run_finished")
            return subprocess.CompletedProcess(argv, 0, stdout="cid\n", stderr="")
        if sub == "rm":
            order.append("rm_finished")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    async def _scenario() -> None:
        create_task = asyncio.create_task(
            DockerWorkflowContainer.create(image="img:1", cli=DockerCli(runner=runner))
        )
        await asyncio.to_thread(run_started.wait, 2)
        create_task.cancel()
        await asyncio.sleep(0.05)
        allow_run_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await create_task

    asyncio.run(_scenario())
    assert order == ["run_finished", "rm_finished"]


def test_redacts_access_token_in_structure_and_password_in_patch_and_preserves_telemetry(
    tmp_path: Path,
) -> None:
    redacted_obj = _redact_structure(
        {
            "access_token": "tok_live_secret",
            "token_usage": {"input_tokens": 100, "total_tokens": 142},
            "nested": [{"auth_token": "another_secret"}],
        }
    )
    assert redacted_obj["access_token"] == "<REDACTED>"
    assert redacted_obj["nested"][0]["auth_token"] == "<REDACTED>"
    assert redacted_obj["token_usage"]["total_tokens"] == 142

    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1")
    source_root = _make_source_checkout(tmp_path)

    class _PostFailRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if argv[1] == "exec" and "/logs/verifier/reward.txt" in argv[-1]:
                raise RuntimeError("reward exec dropped")
            return super().__call__(argv, **kwargs)

    runner = _PostFailRunner(
        envelope_by_workflow={
            "pstack_bugfix": {
                "run_id": "r1",
                "status": "completed",
                "token_usage": {"llm_calls": 1, "input_tokens": 30, "output_tokens": 12},
            }
        },
        reward_by_workflow={"pstack_bugfix": "0"},
        patch_by_workflow={
            "pstack_bugfix": "diff --git a/a.py b/a.py\n+password=my_secret_pw\n",
        },
    )
    ev = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out", source_root=source_root),
        cli=DockerCli(runner=runner),
    )
    res = asyncio.run(
        ev.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t1"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert res.failure_category == "infra_error"
    assert res.token_usage["total_tokens"] == 42
    assert "AssertionError" in res.verifier_tail
    assert "credentials_redacted" in res.patch_status
    saved_patch = (Path(res.artifact_dir) / "final.patch").read_text(encoding="utf-8")
    assert "my_secret_pw" not in saved_patch


def test_r3_edge_cases_quoted_secret_dash_fallback_and_cancel_before_start(
    tmp_path: Path,
) -> None:
    quoted_patch = (
        '+password="synthetic passphrase"\n'
        '+# password="unclosed quote\n'
        '+api_key=plain_next_line_secret\n'
    )
    redacted = _redact_text(quoted_patch)
    assert "synthetic passphrase" not in redacted
    assert 'password="<REDACTED>"' in redacted
    assert "plain_next_line_secret" not in redacted
    multiline_json = '{\n  "access_token":\n  "multiline_json_secret"\n}'
    assert "multiline_json_secret" not in _redact_text(multiline_json)

    # Dash fallback without python must still succeed even if killed child is a zombie.
    pgid_file = tmp_path / "agent_dash.pgid"
    proc = subprocess.Popen(
        ["/bin/sh", "-c", f'printf "%s\\n" "$$" > {pgid_file}; sleep 30 & wait'],
        start_new_session=True,
    )
    try:
        for _ in range(40):
            if pgid_file.is_file() and pgid_file.read_text().strip():
                break
            subprocess.run(["sleep", "0.05"], check=False)
        term_cmd = build_terminate_pgid_command(str(pgid_file)).replace(
            "command -v python3 || command -v python", "false"
        )
        res = subprocess.run(["/bin/sh", "-c", term_cmd], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert "TERMINATED" in res.stdout
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)

    # Cancelling create() immediately (before docker run starts) must not hang or call rm.
    seen_calls: list[list[str]] = []

    def _dummy_runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    async def _cancel_immediately() -> None:
        task = asyncio.create_task(
            DockerWorkflowContainer.create(image="img:1", cli=DockerCli(runner=_dummy_runner))
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)

    asyncio.run(_cancel_immediately())
    assert seen_calls == []


def test_proxy_forwarding_uv_python_mount_and_opencode_driver_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1")
    source_root = _make_source_checkout(tmp_path)
    uv_py_dir = tmp_path / "uv-python"
    py313_bin = uv_py_dir / "cpython-3.13.16-linux-x86_64-gnu" / "bin"
    py313_bin.mkdir(parents=True)
    (py313_bin / "python3.13").write_text("", encoding="utf-8")
    uv_py_empty = tmp_path / "uv-python-empty"
    uv_py_empty.mkdir()
    fake_opencode = tmp_path / "opencode"
    fake_opencode.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_uv = tmp_path / "uv"
    fake_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("https_proxy", "http://user:pass@127.0.0.1:7890")
    assert "user:pass" not in _redact_text("proxy=http://user:pass@127.0.0.1:7890")
    redacted_complex_url = _redact_text("https://alice:prod-abc-password=secret@proxy.example")
    assert "alice" not in redacted_complex_url and "prod-abc" not in redacted_complex_url

    captured_env_files: list[str] = []

    class _EnvCaptureRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "run" and "--env-file" in argv:
                idx = argv.index("--env-file")
                captured_env_files.append(Path(argv[idx + 1]).read_text(encoding="utf-8"))
            return super().__call__(argv, **kwargs)

    runner = _EnvCaptureRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r1", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )
    ev = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out",
            source_root=source_root,
            network="host",
            uv_python_dir=uv_py_dir,
            uv_bin=fake_uv,
            opencode_bin=fake_opencode,
            forward_host_proxy=True,
            extra_envs={"HTTPS_PROXY": "http://127.0.0.1:9999"},
        ),
        cli=DockerCli(runner=runner),
    )
    res = asyncio.run(
        ev.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t1"),
            WorkflowArmSpec(
                label="pstack_bugfix",
                workflow="pstack_bugfix",
                extra_cli_args=("--worker-driver", "opencode@demo/free-model"),
            ),
        )
    )
    assert res.resolved is True
    run_calls = [c for c in runner.calls if c[1] == "run"]
    assert len(run_calls) == 1
    assert f"{uv_py_dir.resolve()}:{uv_py_dir.resolve()}:ro" in run_calls[0]
    assert f"{fake_uv.resolve()}:/opt/olympus-host-bin/uv:ro" in run_calls[0]
    assert f"{fake_opencode.resolve()}:/usr/local/bin/opencode:ro" in run_calls[0]
    assert "OLYMPUS_ALLOW_UNSANDBOXED_REPRO=1" in captured_env_files[0]
    assert "HTTP_PROXY=http://127.0.0.1:7890" in captured_env_files[0]
    assert "HTTPS_PROXY=http://127.0.0.1:9999" in captured_env_files[0]
    assert "https_proxy=" not in captured_env_files[0]
    assert f"UV_PYTHON_INSTALL_DIR={uv_py_dir.resolve()}" in captured_env_files[0]

    verifier_calls = [
        c[-1] for c in runner.calls if c[1] == "exec" and "bash /tests/test.sh" in c[-1]
    ]
    assert len(verifier_calls) == 1
    assert "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY" in verifier_calls[0]
    install_calls = [
        c[-1] for c in runner.calls if c[1] == "exec" and "/tmp/olympus-src" in c[-1]
    ]
    assert len(install_calls) == 1
    assert "/opt/olympus-host-bin/uv --version >/dev/null 2>&1" in install_calls[0]

    # Fingerprint must distinguish uv_bin toggle and env values whose keys contain "key".
    task_obj = DockerBenchmarkTask.from_dir(tasks_root / "t1")
    arm_obj = WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix")
    ev_a = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "fpa",
            source_root=source_root,
            uv_bin=fake_uv,
            extra_envs={"UV_KEYRING_PROVIDER": "disabled"},
        )
    )
    ev_b = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "fpb",
            source_root=source_root,
            uv_bin=fake_uv,
            extra_envs={"UV_KEYRING_PROVIDER": "subprocess"},
        )
    )
    ev_c = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "fpc",
            source_root=source_root,
            uv_bin=None,
            extra_envs={"UV_KEYRING_PROVIDER": "disabled"},
        )
    )
    fp_a = ev_a._trial_fingerprint(task_obj, arm_obj, source_digest="s", image="i")
    fp_b = ev_b._trial_fingerprint(task_obj, arm_obj, source_digest="s", image="i")
    fp_c = ev_c._trial_fingerprint(task_obj, arm_obj, source_digest="s", image="i")
    assert fp_a != fp_b
    assert fp_a != fp_c

    # Host uv_python_dir without cpython-3.13 must NOT be mounted read-only.
    runner2 = _EnvCaptureRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r2", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )
    ev2 = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out2",
            source_root=source_root,
            uv_python_dir=uv_py_empty,
            forward_host_proxy=False,
        ),
        cli=DockerCli(runner=runner2),
    )
    asyncio.run(
        ev2.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t1"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    run_calls2 = [c for c in runner2.calls if c[1] == "run"]
    assert not any("uv-python-empty" in arg for arg in run_calls2[0])

    rc = main(
        [
            "--tasks-root",
            str(tasks_root),
            "--arm",
            "pstack_bugfix",
            "--stage-driver",
            "pi",
            "--worker-driver",
            "opencode@demo/free-model",
            "--reviewer-driver",
            "opencode@demo/free-model",
            "--output-dir",
            str(tmp_path / "out-dry"),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["arms"][0]["stage_driver"] == "pi"
    assert payload["arms"][0]["worker_driver"] == "opencode@demo/free-model"
    assert payload["arms"][0]["reviewer_driver"] == "opencode@demo/free-model"


def test_host_pi_mount_provisioning_fingerprint_and_drivers_used(tmp_path: Path) -> None:
    import sqlite3

    from tests.evals.benchmarks.docker_workflow_eval import (
        DEFAULT_HOST_NODE_BIN_DIR_CONTAINER_PATH,
        DEFAULT_HOST_PI_BIN_DIR_CONTAINER_PATH,
        DEFAULT_HOST_PI_INSTALL_DIR_CONTAINER_PATH,
        HostPiLayout,
        _arm_needs_pi,
        build_drivers_used_command,
        discover_host_pi_layout,
        parse_drivers_used_stdout,
    )

    # 1. Reject "native" in WorkflowArmSpec everywhere.
    with pytest.raises(ValueError, match="removed"):
        WorkflowArmSpec(label="bad", workflow="pstack_bugfix", worker_driver="native")
    with pytest.raises(ValueError, match="removed"):
        WorkflowArmSpec(
            label="bad2",
            workflow="pstack_bugfix",
            extra_cli_args=("--stage-driver=native@m",),
        )
    assert _arm_needs_pi(WorkflowArmSpec(label="a", workflow="pstack_bugfix")) is True
    assert (
        _arm_needs_pi(
            WorkflowArmSpec(
                label="oc",
                workflow="pstack_bugfix",
                stage_driver="opencode@demo/m",
                worker_driver="opencode@demo/m",
                reviewer_driver="opencode@demo/m",
            )
        )
        is False
    )

    # 2. Discover managed host Pi layout without ever exposing ~/.pi/agent/auth.json.
    fake_agent = tmp_path / "pi-home" / ".pi" / "agent"
    (fake_agent / "bin").mkdir(parents=True)
    (fake_agent / "install").mkdir(parents=True)
    pi_exe = fake_agent / "bin" / "pi"
    pi_exe.write_text("#!/bin/sh\necho 1.5.2\n", encoding="utf-8")
    pi_exe.chmod(0o755)
    (fake_agent / "install" / "current-version").write_text("1.5.2\n", encoding="utf-8")
    (fake_agent / "auth.json").write_text('{"secret": "never-mount"}', encoding="utf-8")
    node_dir = tmp_path / "node-v24" / "bin"
    node_dir.mkdir(parents=True)
    node_exe = node_dir / "node"
    node_exe.write_text("#!/bin/sh\necho v24.18.0\n", encoding="utf-8")
    node_exe.chmod(0o755)

    layout = discover_host_pi_layout(pi_bin=pi_exe, node_bin=node_exe)
    assert layout == HostPiLayout(
        pi_bin_dir=pi_exe.parent.resolve(),
        pi_exec_name="pi",
        node_bin_dir=node_dir.resolve(),
        pi_install_dir=(fake_agent / "install").resolve(),
    )

    # 3. Verify read-only host Pi mounts, OLYMPUS_PI_BIN injection, and fingerprint sensitivity.
    src_root = tmp_path / "src"
    (src_root / "src" / "olympus").mkdir(parents=True)
    (src_root / "src" / "olympus" / "__init__.py").write_text("", encoding="utf-8")
    (src_root / "pyproject.toml").write_text("[project]\nname='olympus4swe'\n", encoding="utf-8")
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1", category="debugging")
    task = DockerBenchmarkTask.from_dir(tasks_root / "t1")
    arm = WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix")

    runner = _FakeDockerRunner(
        envelope_by_workflow={"pstack_bugfix": {"status": "completed", "run_id": "r1"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )
    opts_host_pi = EvalRunOptions(
        output_dir=tmp_path / "out-pi",
        source_root=src_root,
        host_pi_layout=layout,
        build_missing_images=False,
    )
    evaluator = DockerWorkflowEvaluator(opts_host_pi, cli=DockerCli(runner=runner))
    res = asyncio.run(evaluator.run_trial(task, arm))
    assert res.resolved is True
    assert res.drivers_used == ["pi"]

    run_argv = [c for c in runner.calls if c[1] == "run"][0]
    joined_run = " ".join(run_argv)
    assert f":{DEFAULT_HOST_PI_BIN_DIR_CONTAINER_PATH}:ro" in joined_run
    assert f":{DEFAULT_HOST_PI_INSTALL_DIR_CONTAINER_PATH}:ro" in joined_run
    assert f":{DEFAULT_HOST_NODE_BIN_DIR_CONTAINER_PATH}:ro" in joined_run
    assert "auth.json" not in joined_run

    exec_cmds = [c[-1] for c in runner.calls if c[1] == "exec"]
    pi_prov = [cmd for cmd in exec_cmds if "# OLYMPUS_PI_PROVISION" in cmd]
    assert len(pi_prov) == 1
    assert "node --version" in pi_prov[0]
    assert f"{DEFAULT_HOST_PI_BIN_DIR_CONTAINER_PATH}/pi" in pi_prov[0]
    session_cmds = [cmd for cmd in exec_cmds if " session start " in cmd]
    assert len(session_cmds) == 1
    assert "OLYMPUS_PI_BIN=/tmp/olympus-pi/bin/pi" in session_cmds[0]

    # Toggling --no-host-pi or bumping host Pi version changes fingerprint.
    fp_with_host = evaluator._trial_fingerprint(task, arm, source_digest="abc", image="img:1")
    opts_no_host = EvalRunOptions(
        output_dir=tmp_path / "out-no-pi",
        source_root=src_root,
        host_pi_layout=None,
        build_missing_images=False,
    )
    fp_no_host = DockerWorkflowEvaluator(opts_no_host)._trial_fingerprint(
        task, arm, source_digest="abc", image="img:1"
    )
    assert fp_with_host != fp_no_host

    (fake_agent / "install" / "current-version").write_text("1.6.0\n", encoding="utf-8")
    fp_bumped = evaluator._trial_fingerprint(task, arm, source_digest="abc", image="img:1")
    assert fp_bumped != fp_with_host

    # 4. Real SQLite drivers_used extraction ignores unsettled reservations & unexecuted
    # dispatches, while counting settled OpenCode reservations and executed Pi turns.
    db_file = tmp_path / "olympus.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE events (event_seq INTEGER, run_id TEXT, event_type TEXT, "
        "actor TEXT, payload_json TEXT)"
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (1, "r1", "craft.role_dispatched", "craft:builder", json.dumps({"driver_spec": "pi@m"})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (2, "r1", "budget.reserved", "hephaestus:T1", json.dumps({"purpose": "opencode_step_1"})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (3, "r1", "budget.settled", "craft:builder", json.dumps({"purpose": "pi_step_1"})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (4, "r-unexec", "craft.role_dispatched", "craft:b", json.dumps({"driver_spec": "pi@m"})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (5, "r-oc", "budget.reserved", "hephaestus:T1", json.dumps({"purpose": "opencode_step_1"})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (6, "r-oc", "budget.settled", "hephaestus:T1", json.dumps({"used": 1})),
    )
    # Released Pi reservation followed by settled OpenCode on same actor -> only opencode.
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (7, "r-rel", "budget.reserved", "hephaestus:T1", json.dumps({"purpose": "pi_step_1"})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (8, "r-rel", "budget.released", "hephaestus:T1", json.dumps({})),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (
            9,
            "r-rel",
            "budget.reserved",
            "hephaestus:T1",
            json.dumps({"purpose": "opencode_step_1"}),
        ),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (10, "r-rel", "budget.settled", "hephaestus:T1", json.dumps({"used": 1})),
    )
    # Unrelated actor settling does not attribute an unexecuted Pi dispatch on another actor.
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (
            11,
            "r-other-actor",
            "craft.role_dispatched",
            "craft:b",
            json.dumps({"driver_spec": "pi"}),
        ),
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        (12, "r-other-actor", "budget.settled", "align:proposer", json.dumps({"used": 1})),
    )
    conn.commit()
    conn.close()
    for rid, expected in (
        ("r1", ["pi"]),
        ("r-unexec", []),
        ("r-oc", ["opencode"]),
        ("r-rel", ["opencode"]),
        ("r-other-actor", []),
    ):
        proc = subprocess.run(
            ["/bin/sh", "-c", build_drivers_used_command(str(db_file), rid)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert parse_drivers_used_stdout(proc.stdout) == expected

    scorecard = summarize_scorecard([res], arm_order=["pstack_bugfix"], task_order=["t1"])
    assert scorecard["arm_summaries"]["pstack_bugfix"]["drivers_used"] == ["pi"]
    md = render_scorecard_markdown(scorecard)
    assert "| Drivers |" in md
    assert "| `pi` |" in md


def test_codex_r1_pi_hardening_boundaries_probe_proxy_and_auto_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.evals.benchmarks.docker_workflow_eval import (
        HostPiLayout,
        _arm_needs_pi,
        _arm_requires_pi,
        discover_host_pi_layout,
    )

    # 1. Secret boundary: pi or node directly inside a dir with auth.json is never mounted.
    secret_dir = tmp_path / "agent-root"
    secret_dir.mkdir()
    (secret_dir / "auth.json").write_text('{"k":"v"}', encoding="utf-8")
    unsafe_pi = secret_dir / "pi"
    unsafe_pi.write_text("#!/bin/sh\necho 1.0\n", encoding="utf-8")
    unsafe_pi.chmod(0o755)
    safe_node_dir = tmp_path / "safe-node" / "bin"
    safe_node_dir.mkdir(parents=True)
    safe_node = safe_node_dir / "node"
    safe_node.write_text("#!/bin/sh\necho v24\n", encoding="utf-8")
    safe_node.chmod(0o755)
    assert discover_host_pi_layout(pi_bin=unsafe_pi, node_bin=safe_node) is None
    # Ancestor directory enclosing agent/auth.json + agent/sessions/ is also rejected.
    nested_root = tmp_path / "dot-pi"
    (nested_root / "agent" / "sessions").mkdir(parents=True)
    (nested_root / "agent" / "auth.json").write_text('{"k":"v"}', encoding="utf-8")
    nested_pi = nested_root / "pi"
    nested_pi.write_text("#!/bin/sh\necho 1.0\n", encoding="utf-8")
    nested_pi.chmod(0o755)
    assert discover_host_pi_layout(pi_bin=nested_pi, node_bin=safe_node) is None
    # Credentials inside releases/ are also caught (not skipped).
    rel_root = tmp_path / "rel-pi"
    (rel_root / "releases").mkdir(parents=True)
    (rel_root / "releases" / "auth.json").write_text('{"k":"v"}', encoding="utf-8")
    rel_pi = rel_root / "pi"
    rel_pi.write_text("#!/bin/sh\necho 1.0\n", encoding="utf-8")
    rel_pi.chmod(0o755)
    assert discover_host_pi_layout(pi_bin=rel_pi, node_bin=safe_node) is None

    # 2. OLYMPUS_ROLE_DRIVERS normalization + OLYMPUS_WORKER_DRIVER=pi parity.
    oc_arm = WorkflowArmSpec(
        label="oc-only",
        workflow="pstack_bugfix",
        stage_driver="opencode@demo/m",
        worker_driver="opencode@demo/m",
        reviewer_driver="opencode@demo/m",
    )
    role_env = {"OLYMPUS_ROLE_DRIVERS": '{"builder": "pi"}'}
    assert _arm_needs_pi(oc_arm) is False
    assert _arm_needs_pi(oc_arm, role_env) is True
    assert _arm_requires_pi(oc_arm, role_env) is True
    overridden_role_env = {"OLYMPUS_ROLE_DRIVERS": '{"builder": "pi", " BUILDER ": "opencode"}'}
    assert _arm_requires_pi(oc_arm, overridden_role_env) is False
    assert _arm_needs_pi(oc_arm, overridden_role_env) is False
    assert _arm_requires_pi(
        WorkflowArmSpec(label="auto-arm", workflow="pstack_bugfix"),
        {"OLYMPUS_WORKER_DRIVER": "pi"},
    ) is True

    # 3. Uppercase-only NO_PROXY propagates identically to NO_PROXY & no_proxy + affects fp.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("NO_PROXY", "corp.internal")
    monkeypatch.delenv("no_proxy", raising=False)
    src_root = tmp_path / "src"
    (src_root / "src" / "olympus").mkdir(parents=True)
    (src_root / "src" / "olympus" / "__init__.py").write_text("", encoding="utf-8")
    (src_root / "pyproject.toml").write_text("[project]\nname='olympus4swe'\n", encoding="utf-8")
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t1", category="debugging")
    task = DockerBenchmarkTask.from_dir(tasks_root / "t1")
    arm = WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix")

    ev_proxy_a = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o1",
            source_root=src_root,
            network="host",
            forward_host_proxy=True,
        )
    )
    resolved_proxy = ev_proxy_a._resolved_proxy_envs()
    assert resolved_proxy["NO_PROXY"] == "corp.internal,127.0.0.1,localhost"
    assert resolved_proxy["no_proxy"] == "corp.internal,127.0.0.1,localhost"

    fp_a = ev_proxy_a._trial_fingerprint(task, arm, source_digest="s1", image="img:1")
    monkeypatch.setenv("NO_PROXY", "other.internal")
    fp_b = ev_proxy_a._trial_fingerprint(task, arm, source_digest="s1", image="img:1")
    assert fp_a != fp_b

    ev_no_proxy = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o2",
            source_root=src_root,
            network="host",
            forward_host_proxy=False,
        )
    )
    assert ev_no_proxy._trial_fingerprint(task, arm, source_digest="s1", image="img:1") != fp_b
    # Explicit NO_PROXY in extra_envs still gets both cases + loopback entries.
    ev_explicit_np = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o-np",
            source_root=src_root,
            network="host",
            forward_host_proxy=True,
            extra_envs={"NO_PROXY": "custom.local"},
        )
    )
    np_resolved = ev_explicit_np._resolved_proxy_envs()
    assert np_resolved["NO_PROXY"] == "custom.local,127.0.0.1,localhost"
    assert np_resolved["no_proxy"] == "custom.local,127.0.0.1,localhost"
    # With forward_host_proxy=False / bridge, explicit HTTP_PROXY + empty NO_PROXY adds loopback.
    ev_bridge_np = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o-bnp",
            source_root=src_root,
            network="bridge",
            forward_host_proxy=False,
            extra_envs={"HTTP_PROXY": "http://proxy:8080", "NO_PROXY": ""},
        )
    )
    bnp = ev_bridge_np._resolved_proxy_envs()
    assert bnp["NO_PROXY"] == "127.0.0.1,localhost"
    assert bnp["no_proxy"] == "127.0.0.1,localhost"
    ev_all_proxy = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o-ap",
            source_root=src_root,
            network="bridge",
            forward_host_proxy=False,
            extra_envs={"ALL_PROXY": "socks5://proxy:1080", "NO_PROXY": ""},
        )
    )
    ap_resolved = ev_all_proxy._resolved_proxy_envs()
    assert ap_resolved["NO_PROXY"] == "127.0.0.1,localhost"
    assert ap_resolved["no_proxy"] == "127.0.0.1,localhost"
    # Swapping opencode_bin alters fingerprint.
    oc_a = tmp_path / "oc-a"
    oc_b = tmp_path / "oc-b"
    oc_a.write_text("#!/bin/sh\n", encoding="utf-8")
    oc_b.write_text("#!/bin/sh\n", encoding="utf-8")
    ev_oca = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "oca", source_root=src_root, opencode_bin=oc_a)
    )
    ev_ocb = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "ocb", source_root=src_root, opencode_bin=oc_b)
    )
    assert (
        ev_oca._trial_fingerprint(task, arm, source_digest="s1", image="img:1")
        != ev_ocb._trial_fingerprint(task, arm, source_digest="s1", image="img:1")
    )

    # Host Pi/Node path change alters fingerprint.
    dir_a = tmp_path / "pi-a" / "bin"
    dir_b = tmp_path / "pi-b" / "bin"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    ev_pa = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o3",
            source_root=src_root,
            host_pi_layout=HostPiLayout(
                pi_bin_dir=dir_a, pi_exec_name="pi", node_bin_dir=safe_node_dir
            ),
        )
    )
    ev_pb = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "o4",
            source_root=src_root,
            host_pi_layout=HostPiLayout(
                pi_bin_dir=dir_b, pi_exec_name="pi", node_bin_dir=safe_node_dir
            ),
        )
    )
    assert (
        ev_pa._trial_fingerprint(task, arm, source_digest="s1", image="img:1")
        != ev_pb._trial_fingerprint(task, arm, source_digest="s1", image="img:1")
    )

    # 4. Real /bin/sh test of strict check_pi: --mode text + config.json rejected;
    # --mode <mode> json accepted.
    bad_pi = tmp_path / "bad-pi"
    bad_pi.write_text(
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo 1.0; exit 0; fi\n'
        "printf '%s\\n%s\\n' '--mode text' '--config config.json'; exit 0\n",
        encoding="utf-8",
    )
    bad_pi.chmod(0o755)
    good_pi = tmp_path / "good-pi"
    good_pi.write_text(
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo 1.5; exit 0; fi\n'
        "echo '--mode <mode> json rpc'; exit 0\n",
        encoding="utf-8",
    )
    good_pi.chmod(0o755)
    check_fn = (
        'check_pi() { cand="$1"; [ -x "$cand" ] || return 1; '
        '"$cand" --version >/dev/null 2>&1 || return 1; '
        'help_out=$("$cand" --help 2>&1) || return 1; '
        'printf "%s\\n" "$help_out" | grep -E -- "--mode" '
        "| grep -Eq '(^|[^[:alnum:]_.-])json([^[:alnum:]_.-]|$)' || return 1; }\n"
    )
    assert subprocess.run(["/bin/sh", "-c", check_fn + f'check_pi "{bad_pi}"']).returncode != 0
    assert subprocess.run(["/bin/sh", "-c", check_fn + f'check_pi "{good_pi}"']).returncode == 0

    # 5. Auto arm continues when Pi provisioning fails if container opencode is available,
    # and disables incompatible PATH pi via OLYMPUS_PI_BIN so runtime auto selects opencode.
    class _PiFailOpenCodeOkRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "exec":
                cmd = argv[-1]
                if "# OLYMPUS_PI_PROVISION" in cmd:
                    return subprocess.CompletedProcess(argv, 1, stdout="", stderr="pi missing")
                if "opencode --version" in cmd:
                    return subprocess.CompletedProcess(argv, 0, stdout="opencode 1.0\n", stderr="")
            return super().__call__(argv, **kwargs)

    runner = _PiFailOpenCodeOkRunner(
        envelope_by_workflow={"pstack_bugfix": {"status": "completed", "run_id": "r-oc"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )
    ev_auto = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-auto-oc",
            source_root=src_root,
            build_missing_images=False,
        ),
        cli=DockerCli(runner=runner),
    )
    res_auto = asyncio.run(ev_auto.run_trial(task, arm))
    assert res_auto.resolved is True
    session_cmds = [c[-1] for c in runner.calls if c[1] == "exec" and " session start " in c[-1]]
    assert "OLYMPUS_PI_BIN=/nonexistent/olympus-pi-disabled" in session_cmds[0]

    # Explicit pi arm still fails closed when Pi provisioning fails even if opencode exists.
    explicit_pi_arm = WorkflowArmSpec(
        label="pi-explicit", workflow="pstack_bugfix", worker_driver="pi"
    )
    res_pi = asyncio.run(ev_auto.run_trial(task, explicit_pi_arm))
    assert res_pi.resolved is False
    assert res_pi.failure_category == "infra_error"


def test_local_image_reuse_rebuild_flag_concurrency_and_fingerprint(tmp_path: Path) -> None:
    """Reuse existing olympus-judge-<slug>:local unless --rebuild-images is passed."""
    src_root = _make_source_checkout(tmp_path)
    task_dir = tmp_path / "tasks" / "Task__Alpha_V1"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Fix issue alpha.", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    (task_dir / "task.toml").write_text("[agent]\ntimeout_sec = 300\n", encoding="utf-8")
    dockerfile = task_dir / "environment" / "Dockerfile"
    dockerfile.write_text("FROM scratch\n# v1\n", encoding="utf-8")
    task = discover_tasks(tmp_path / "tasks")[0]
    assert task.docker_image is None
    expected_tag = "olympus-judge-task__alpha_v1:local"

    # 1. Existing local image is reused without invoking docker build (even if build would fail).
    class _ImageStubRunner(_FakeDockerRunner):
        def __init__(self, *, existing: dict[str, str], fail_build: bool = False) -> None:
            super().__init__(
                envelope_by_workflow={
                    "pstack_bugfix": {"status": "completed", "run_id": "r1"},
                    "repo_fast_patch": {"status": "completed", "run_id": "r2"},
                },
                reward_by_workflow={"pstack_bugfix": "1", "repo_fast_patch": "1"},
            )
            self.existing = dict(existing)
            self.fail_build = fail_build
            self.build_count = 0

        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) >= 5 and argv[1] == "image" and argv[2] == "inspect":
                self.calls.append(list(argv))
                ref = argv[-1]
                image_id = self.existing.get(ref)
                if image_id:
                    return subprocess.CompletedProcess(argv, 0, stdout=f"{image_id}\n", stderr="")
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="No such image")
            if len(argv) >= 2 and argv[1] == "build":
                self.calls.append(list(argv))
                self.build_count += 1
                if self.fail_build:
                    return subprocess.CompletedProcess(
                        argv, 1, stdout="", stderr="failed to fetch anonymous token: EOF"
                    )
                tag = argv[argv.index("-t") + 1]
                self.existing[tag] = f"sha256:built-{self.build_count}"
                return subprocess.CompletedProcess(argv, 0, stdout="built\n", stderr="")
            return super().__call__(argv, **kwargs)

    reuse_runner = _ImageStubRunner(
        existing={expected_tag: "sha256:cached-1"},
        fail_build=True,
    )
    ev_reuse = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out-reuse", source_root=src_root),
        cli=DockerCli(runner=reuse_runner),
    )
    image, image_id = ev_reuse._resolve_task_image(task)
    assert image == expected_tag
    assert image_id == "sha256:cached-1"
    assert reuse_runner.build_count == 0

    # 2. Missing local image builds once across two arms of the same task.
    miss_runner = _ImageStubRunner(existing={})
    ev_miss = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out-miss", source_root=src_root),
        cli=DockerCli(runner=miss_runner),
    )
    arms = [
        WorkflowArmSpec(label="a1", workflow="pstack_bugfix"),
        WorkflowArmSpec(label="a2", workflow="repo_fast_patch"),
    ]
    results = asyncio.run(ev_miss.run_matrix([task], arms, concurrency=2))
    assert len(results) == 2
    assert all(r.resolved for r in results)
    assert miss_runner.build_count == 1

    # 3. rebuild_images=True rebuilds once per content tag across arms, and CLI parses flag.
    rebuild_runner = _ImageStubRunner(existing={expected_tag: "sha256:old"})
    ev_rebuild = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-rebuild",
            source_root=src_root,
            rebuild_images=True,
        ),
        cli=DockerCli(runner=rebuild_runner),
    )
    img1, id1 = ev_rebuild._resolve_task_image(task)
    img2, id2 = ev_rebuild._resolve_task_image(task)
    assert img1.startswith("olympus-judge-task__alpha_v1:local-")
    assert (img1, id1) == (img2, id2)
    assert id1 == "sha256:built-1"
    assert rebuild_runner.build_count == 1
    parsed = build_arg_parser().parse_args(
        [
            "--tasks-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "cli-out"),
            "--rebuild-images",
        ]
    )
    assert parsed.rebuild_images is True

    # 4. Colliding slug tasks ("Task" vs "task") with different context files build distinct tags
    # in both default mode and --rebuild-images mode (never sharing the wrong image).
    colliding_root = tmp_path / "colliding"
    for dir_name, payload in (("Task", "payload-upper"), ("task", "payload-lower")):
        tdir = colliding_root / dir_name
        (tdir / "tests").mkdir(parents=True)
        (tdir / "environment").mkdir(parents=True)
        (tdir / "instruction.md").write_text(f"Fix {dir_name}", encoding="utf-8")
        (tdir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
        (tdir / "task.toml").write_text("[agent]\ntimeout_sec = 300\n", encoding="utf-8")
        (tdir / "environment" / "Dockerfile").write_text(
            "FROM scratch\nCOPY payload.txt /payload.txt\n", encoding="utf-8"
        )
        (tdir / "environment" / "payload.txt").write_text(payload, encoding="utf-8")
    discovered = {t.task_id: t for t in discover_tasks(colliding_root)}
    upper_task = discovered["Task"]
    lower_task = discovered["task"]

    for rebuild_flag in (False, True):
        col_runner = _ImageStubRunner(existing={"olympus-judge-task:local": "sha256:legacy"})
        ev_col = DockerWorkflowEvaluator(
            EvalRunOptions(
                output_dir=tmp_path / f"out-col-{rebuild_flag}",
                source_root=src_root,
                rebuild_images=rebuild_flag,
            ),
            cli=DockerCli(runner=col_runner),
        )
        col_results = asyncio.run(
            ev_col.run_matrix(
                [upper_task, lower_task],
                [WorkflowArmSpec(label="a1", workflow="pstack_bugfix")],
                concurrency=1,
            )
        )
        assert len(col_results) == 2
        assert col_runner.build_count == 2
        assert col_results[0].image != col_results[1].image
        assert col_results[0].image != "olympus-judge-task:local"
        assert col_results[1].image != "olympus-judge-task:local"

    # Separate single-task evaluators (e.g. --task Task then --task task) must also refuse
    # the ambiguous pre-existing legacy tag and build distinct content-addressed images.
    shared_existing = {"olympus-judge-task:local": "sha256:legacy"}
    sep_imgs: list[str] = []
    for idx, single_task in enumerate((upper_task, lower_task)):
        sep_runner = _ImageStubRunner(existing=shared_existing)
        ev_sep = DockerWorkflowEvaluator(
            EvalRunOptions(output_dir=tmp_path / f"out-sep-{idx}", source_root=src_root),
            cli=DockerCli(runner=sep_runner),
        )
        img, _ = ev_sep._resolve_task_image(single_task)
        assert sep_runner.build_count == 1
        assert img != "olympus-judge-task:local"
        sep_imgs.append(img)
    assert sep_imgs[0] != sep_imgs[1]

    # File permission differences (0644 vs 0600) with identical content produce distinct tags
    # and invalidate fingerprints.
    perm_root = tmp_path / "perm_tasks"
    perm_tags: list[str] = []
    perm_fps: list[str] = []
    for dir_name, mode in (("PermA", 0o644), ("PermB", 0o600)):
        pdir = perm_root / dir_name
        (pdir / "tests").mkdir(parents=True)
        (pdir / "environment").mkdir(parents=True)
        (pdir / "instruction.md").write_text("Fix perm", encoding="utf-8")
        (pdir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
        (pdir / "task.toml").write_text("[agent]\ntimeout_sec = 300\n", encoding="utf-8")
        (pdir / "environment" / "Dockerfile").write_text(
            "FROM scratch\nCOPY secret.txt /secret.txt\n", encoding="utf-8"
        )
        secret_file = pdir / "environment" / "secret.txt"
        secret_file.write_text("same-bytes", encoding="utf-8")
        secret_file.chmod(mode)
    perm_by_id = {t.task_id: t for t in discover_tasks(perm_root)}
    perm_runner = _ImageStubRunner(existing={})
    ev_perm = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out-perm", source_root=src_root),
        cli=DockerCli(runner=perm_runner),
    )
    for tid in ("PermA", "PermB"):
        t = perm_by_id[tid]
        ptag, pid = ev_perm._resolve_task_image(t)
        perm_tags.append(ptag.split(":", 1)[1])
        perm_fps.append(
            ev_perm._trial_fingerprint(t, arms[0], source_digest="src1", image=ptag, image_id=pid)
        )
    assert perm_tags[0] != perm_tags[1]
    assert perm_fps[0] != perm_fps[1]

    # 5. Moving a tag from image A to image B updates both container launch image_id and
    # trial fingerprint, and invalidates resume even when reusing the same evaluator instance.
    mutable_runner = _ImageStubRunner(existing={expected_tag: "sha256:img-a"})
    ev_mutable = DockerWorkflowEvaluator(
        EvalRunOptions(output_dir=tmp_path / "out-mutable", source_root=src_root),
        cli=DockerCli(runner=mutable_runner),
    )
    res_a = asyncio.run(ev_mutable.run_trial(task, arms[0]))
    assert res_a.resolved is True
    run_calls_a = [c for c in mutable_runner.calls if c[1] == "run"]
    assert "sha256:img-a" in run_calls_a[-1]

    # Repoint tag to image B before arm 2 and before resuming arm 1 on the same evaluator.
    mutable_runner.existing[expected_tag] = "sha256:img-b"
    res_b_arm2 = asyncio.run(ev_mutable.run_trial(task, arms[1]))
    assert res_b_arm2.resolved is True
    run_calls_b2 = [c for c in mutable_runner.calls if c[1] == "run"]
    assert "sha256:img-b" in run_calls_b2[-1]
    assert res_b_arm2.trial_fingerprint != res_a.trial_fingerprint

    runs_before_resume = len([c for c in mutable_runner.calls if c[1] == "run"])
    res_b_arm1 = asyncio.run(ev_mutable.run_trial(task, arms[0]))
    runs_after_resume = len([c for c in mutable_runner.calls if c[1] == "run"])
    assert runs_after_resume == runs_before_resume + 1
    assert res_b_arm1.trial_fingerprint != res_a.trial_fingerprint
    assert "sha256:img-b" in [c for c in mutable_runner.calls if c[1] == "run"][-1]

    # 6. task.toml docker_image overrides an existing local tag; missing Dockerfile fails.
    toml_task_dir = _make_task(tmp_path / "toml_tasks", "Task__Alpha_V1", image="registry/img:2")
    toml_task = DockerBenchmarkTask(
        task_id="Task__Alpha_V1",
        task_dir=toml_task_dir,
        instruction="Fix",
        docker_image=None,
    )
    cfg_img, _ = ev_reuse._resolve_task_image(toml_task)
    assert cfg_img == "registry/img:2"

    orphan_dir = tmp_path / "orphan_tasks" / "Task__Alpha_V1"
    orphan_dir.mkdir(parents=True)
    orphan_task = DockerBenchmarkTask(
        task_id="Task__Alpha_V1",
        task_dir=orphan_dir,
        instruction="Fix",
        docker_image=None,
    )
    with pytest.raises(FileNotFoundError):
        ev_reuse._resolve_task_image(orphan_task)

    # 7. Fingerprint invalidates when image_id or environment context files change.
    fp1 = ev_reuse._trial_fingerprint(
        task, arms[0], source_digest="src1", image=expected_tag, image_id="sha256:cached-1"
    )
    fp2 = ev_reuse._trial_fingerprint(
        task, arms[0], source_digest="src1", image=expected_tag, image_id="sha256:built-2"
    )
    assert fp1 != fp2
    dockerfile.write_text("FROM scratch\n# v2\n", encoding="utf-8")
    fp3 = ev_reuse._trial_fingerprint(
        task, arms[0], source_digest="src1", image=expected_tag, image_id="sha256:cached-1"
    )
    assert fp1 != fp3


def test_pure_pi_arm_parsing_gateway_and_command_construction(tmp_path: Path) -> None:
    # 1. Arm parsing normalizes pure_pi and strips Olympus-only driver/hillclimb flags.
    arm = WorkflowArmSpec.parse(
        "baseline=PURE_PI@demo-model-v1",
        default_provider="acme-gw",
        default_stage_driver="opencode",
        default_worker_driver="opencode",
        default_reviewer_driver="opencode",
        default_hillclimb_config='{"metric_command": "pytest"}',
        extra_cli_args=("--thinking", "high"),
    )
    assert arm.label == "baseline"
    assert arm.workflow == PURE_PI_WORKFLOW
    assert arm.runner == "pure_pi"
    assert arm.is_pure_pi is True
    assert arm.provider == "acme-gw"
    assert arm.model == "demo-model-v1"
    assert arm.stage_driver is None
    assert arm.worker_driver is None
    assert arm.reviewer_driver is None
    assert arm.hillclimb_config is None
    assert arm.extra_cli_args == ("--thinking", "high")
    assert _arm_requires_pi(arm) is True
    assert _arm_needs_pi(arm) is True
    assert _arm_uses_opencode(arm) is False

    # 2. Gateway resolution from providers.json never writes plaintext API key to models.json.
    secret_key = "sk-acme-super-secret-value-999"
    providers_file = tmp_path / "providers.json"
    providers_file.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "id": "acme-gw",
                        "dialect": "openai-chat",
                        "default_model": "demo-model-v1",
                        "default": True,
                        "endpoints": [
                            {
                                "base_url": "http://127.0.0.1:8788/p/acme/v1",
                                "api_key": secret_key,
                                "headers": {
                                    "X-Ledger-Tag": "olympus4swe",
                                    "X-Auth-Token": "tok-header-secret-777",
                                },
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    gw = resolve_pure_pi_gateway(arm, providers_file=providers_file, container_envs={})
    assert gw.pi_provider == "olympus-gateway"
    assert gw.model_id == "demo-model-v1"
    assert gw.models_json is not None
    assert secret_key not in gw.models_json
    assert "tok-header-secret-777" not in gw.models_json
    assert "olympus4swe" not in gw.models_json
    parsed_models = json.loads(gw.models_json)
    entry = parsed_models["providers"]["olympus-gateway"]
    assert entry["baseUrl"] == "http://127.0.0.1:8788/p/acme/v1"
    assert entry["api"] == "openai-completions"
    assert entry["apiKey"] == "$OLYMPUS_PI_GATEWAY_KEY"
    assert entry["models"] == [{"id": "demo-model-v1"}]
    assert entry["headers"] == {
        "X-Auth-Token": "$OLYMPUS_PI_HEADER_0",
        "X-Ledger-Tag": "$OLYMPUS_PI_HEADER_1",
    }
    gw_env_map = dict(gw.extra_envs)
    assert gw_env_map["OLYMPUS_PI_GATEWAY_KEY"] == secret_key
    assert gw_env_map["OLYMPUS_PI_HEADER_0"] == "tok-header-secret-777"
    assert gw_env_map["OLYMPUS_PI_HEADER_1"] == "olympus4swe"
    assert gw_env_map["PI_CODING_AGENT_DIR"] == DEFAULT_PURE_PI_CFG_DIR
    assert gw_env_map["PI_OFFLINE"] == "1"
    assert secret_key in gw.extra_secrets
    assert "tok-header-secret-777" in gw.extra_secrets

    # 2b. Embedded URL credentials in base_url are rejected before writing models.json.
    cred_url_arm = WorkflowArmSpec.parse(
        "pure_pi@demo-model-v1",
        default_provider="acme-gw",
        default_base_url="https://alice:topsecret@gateway.example.test/v1",
    )
    with pytest.raises(ValueError, match="embedded URL credentials"):
        resolve_pure_pi_gateway(cred_url_arm, providers_file=providers_file, container_envs={})

    # 3. Caller-owned PI_CODING_AGENT_DIR is respected untouched.
    custom_gw = resolve_pure_pi_gateway(
        arm,
        providers_file=providers_file,
        container_envs={"PI_CODING_AGENT_DIR": "/custom/pi-cfg"},
    )
    assert custom_gw.models_json is None
    assert custom_gw.extra_envs == ()
    assert custom_gw.pi_provider == "acme-gw"
    assert custom_gw.model_id == "demo-model-v1"

    # 4. Env-based gateway reuses $OPENAI_API_KEY without synthesizing a duplicate env var.
    env_arm = WorkflowArmSpec.parse("pure_pi@gpt-5-mini")
    env_gw = resolve_pure_pi_gateway(
        env_arm,
        providers_file=None,
        container_envs={
            "OPENAI_BASE_URL": "http://127.0.0.1:8788/p/openai/v1",
            "OPENAI_API_KEY": "sk-env-secret-123456",
        },
    )
    assert env_gw.models_json is not None
    assert "sk-env-secret-123456" not in env_gw.models_json
    env_gw_doc = json.loads(env_gw.models_json)
    assert env_gw_doc["providers"]["olympus-gateway"]["apiKey"] in (
        "$OPENAI_API_KEY",
        "$OLYMPUS_PI_GATEWAY_KEY",
    )
    assert env_gw_doc["providers"]["olympus-gateway"]["baseUrl"] == (
        "http://127.0.0.1:8788/p/openai/v1"
    )

    # 5. Command construction enforces JSON mode, isolation flags, PGID, @-prefix guard,
    # and respects custom --tools override without duplicating flags.
    cmd = build_pure_pi_command(
        pi_bin="/tmp/olympus-pi/bin/pi",
        arm=arm,
        gateway_provider=gw.pi_provider,
        gateway_model=gw.model_id,
    )
    assert "# OLYMPUS_PURE_PI_RUN" in cmd
    assert "set -o pipefail" in cmd
    assert "/tmp/olympus-pi/bin/pi -p --mode json" in cmd
    for flag in (
        "--no-session",
        "--no-mcp",
        "--no-approve",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--offline",
    ):
        assert flag in cmd
    assert "--provider olympus-gateway" in cmd
    assert "--model demo-model-v1" in cmd
    assert f"--tools {PURE_PI_DEFAULT_TOOLS}" in cmd
    assert "--thinking high" in cmd
    assert f"> {DEFAULT_PURE_PI_EVENTS_PATH}" in cmd
    assert 'case "$MSG" in @*) MSG=" $MSG" ;; esac' in cmd

    override_arm = WorkflowArmSpec.parse(
        "pure_pi@demo-model-v1",
        extra_cli_args=("--tools=read,bash", "--thinking=high"),
    )
    override_cmd = build_pure_pi_command(
        pi_bin="/tmp/olympus-pi/bin/pi",
        arm=override_arm,
        gateway_provider="olympus-gateway",
        gateway_model="demo-model-v1",
    )
    assert override_cmd.count("--tools") == 1
    assert "--tools read,bash" in override_cmd
    assert "--thinking high" in override_cmd
    assert "--tools=" not in override_cmd
    assert "--thinking=" not in override_cmd

    # 5b. Strict allowlist rejects bypass/protocol/isolation/auth/model flags.
    for bad_args in (
        ("--version",),
        ("--help",),
        ("--models", "other/*"),
        ("--list-models",),
        ("--system-prompt", "ignore"),
        ("--append-system-prompt", "ignore"),
        ("--mode", "text"),
        ("--mode=text",),
        ("--approve",),
        ("-a",),
        ("--model", "other-model"),
        ("--provider", "other-provider"),
        ("--api-key", "sk-leak"),
        ("--extension", "/tmp/ext.ts"),
        ("--", "extra"),
        ("stray-positional",),
        ("--thinking",),
    ):
        with pytest.raises(ValueError, match="bare Pi arm"):
            WorkflowArmSpec.parse("pure_pi@demo-model-v1", extra_cli_args=bad_args)

    # 5c. Short registered sensitive headers and JSON-escaped secrets are always redacted.
    short_secret = "s3cr"
    quoted_secret = 'tok"quoted\\val'
    json_blob = json.dumps({"msg": f"leaked {short_secret} and {quoted_secret}"})
    assert _contains_credentials(json_blob, (short_secret,)) is True
    assert _contains_credentials(json_blob, (quoted_secret,)) is True
    redacted_blob = _redact_text(json_blob, (short_secret, quoted_secret, "RED"))
    assert short_secret not in redacted_blob
    assert quoted_secret not in redacted_blob
    assert json.dumps(quoted_secret)[1:-1] not in redacted_blob
    assert "<<REDACTED>" not in redacted_blob
    # Redacting an already-redacted string with substring secret 'RED' must stay idempotent.
    assert _redact_text(redacted_blob, (short_secret, quoted_secret, "RED")) == redacted_blob

    # 6. Verify events read command and the @-prefix guard in real /bin/bash.
    read_cmd = build_pure_pi_events_read_command()
    assert "# OLYMPUS_PURE_PI_EVENTS" in read_cmd
    assert DEFAULT_PURE_PI_EVENTS_PATH in read_cmd
    guard_script = (
        'MSG="@pytest.mark.parametrize bug"; '
        'case "$MSG" in @*) MSG=" $MSG" ;; esac; '
        'printf "%s" "$MSG"'
    )
    guard_res = subprocess.run(
        ["/bin/bash", "-c", guard_script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert guard_res.stdout == " @pytest.mark.parametrize bug"


def test_parse_pure_pi_jsonl_tokens_trace_timeout_and_error_recovery() -> None:
    # 1. Multi-step stream with transient error recovery + agent_end (must NOT double count).
    events = [
        {"type": "session", "id": "sess-1"},
        {"type": "tool_execution_start", "toolName": "read", "args": {"path": "src/app.py"}},
        {"type": "tool_execution_end", "toolName": "read", "isError": False},
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "text_delta", "delta": "thinking..."},
        },
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "model": "demo-model-v1",
                "stopReason": "error",
                "errorMessage": "transient 429",
                "usage": {
                    "input": 1000,
                    "output": 200,
                    "cacheRead": 4000,
                    "cacheWrite": 0,
                    "reasoning": 50,
                },
                "content": [],
            },
        },
        {"type": "tool_execution_start", "toolName": "edit", "args": {"path": "src/app.py"}},
        {"type": "tool_execution_end", "toolName": "edit", "isError": False},
        {"type": "compaction_start"},
        {"type": "compaction_end"},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "model": "demo-model-v1",
                "stopReason": "stop",
                "usage": {
                    "input": 2000,
                    "output": 500,
                    "cacheRead": 6000,
                    "cacheWrite": 100,
                    "reasoning": 120,
                },
                "content": [{"type": "text", "text": "Patched src/app.py and verified tests."}],
            },
        },
        {
            "type": "agent_end",
            "messages": [
                {
                    "role": "assistant",
                    "model": "demo-model-v1",
                    "stopReason": "stop",
                    "usage": {"input": 2000, "output": 500, "cacheRead": 6000, "cacheWrite": 100},
                }
            ],
        },
    ]
    raw = "non-json warning line\n" + "\n".join(json.dumps(e) for e in events) + "\n"
    parsed = parse_pure_pi_jsonl(raw, exit_code=0, timed_out=False)
    assert parsed.status == "completed"
    assert parsed.error == ""
    assert parsed.model == "demo-model-v1"
    assert parsed.llm_calls == 2
    assert parsed.tool_calls == 2
    assert parsed.message == "Patched src/app.py and verified tests."
    usage = parsed.token_usage
    assert usage["llm_calls"] == 2
    assert usage["input_tokens"] == 3000
    assert usage["output_tokens"] == 700
    assert usage["cache_read_tokens"] == 10000
    assert usage["cache_write_tokens"] == 100
    assert usage["reasoning_tokens"] == 170
    # reasoning_tokens must NOT be double-counted into total_tokens.
    assert usage["total_tokens"] == 3000 + 700 + 10000 + 100
    assert usage["cache_hit_rate"] == round(10000 / (3000 + 10000), 4)
    assert usage["by_actor"]["pure_pi"]["calls"] == 2
    assert _last_trace_node(parsed.node_trace) == "pure_pi:llm.completed"

    # 2. Fallback to agent_end.messages when no message_end was emitted.
    agent_end_only = json.dumps(
        {
            "type": "agent_end",
            "messages": [
                {
                    "role": "assistant",
                    "model": "demo-model-v1",
                    "stopReason": "stop",
                    "usage": {"input": 500, "output": 100, "cacheRead": 1500, "cacheWrite": 0},
                    "content": "Done.",
                }
            ],
        }
    )
    fallback = parse_pure_pi_jsonl(agent_end_only, exit_code=0)
    assert fallback.status == "completed"
    assert fallback.token_usage["total_tokens"] == 2100
    assert fallback.llm_calls == 1

    # 3. Partial JSONL on timeout preserves accumulated tokens, including streaming message_update.
    partial_timeout = parse_pure_pi_jsonl(
        json.dumps(events[4]) + "\n" + json.dumps(events[5]) + "\n",
        exit_code=124,
        timed_out=True,
        stderr="docker exec timed out after 600s",
    )
    assert partial_timeout.status == "timeout"
    assert partial_timeout.token_usage["total_tokens"] == 5200
    assert partial_timeout.tool_calls == 1

    streaming_only_timeout = parse_pure_pi_jsonl(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "message_update",
                        "message": {
                            "role": "assistant",
                            "model": "demo-model-v1",
                            "usage": {"input": 10, "output": 5, "cacheRead": 0, "cacheWrite": 0},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message_update",
                        "assistantMessageEvent": {
                            "type": "text_delta",
                            "partial": {
                                "role": "assistant",
                                "model": "demo-model-v1",
                                "usage": {
                                    "input": 12,
                                    "output": 8,
                                    "cacheRead": 0,
                                    "cacheWrite": 0,
                                },
                            },
                        },
                    }
                ),
            ]
        ),
        exit_code=124,
        timed_out=True,
        stderr="docker exec timed out after 600s",
    )
    assert streaming_only_timeout.status == "timeout"
    # Latest cumulative snapshot replaces earlier snapshot (no delta double-counting).
    assert streaming_only_timeout.token_usage["total_tokens"] == 20
    assert streaming_only_timeout.llm_calls == 1

    # When message_end arrives after message_update, final message_end replaces partial snapshot.
    settled_after_stream = parse_pure_pi_jsonl(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "message_update",
                        "message": {
                            "role": "assistant",
                            "model": "demo-model-v1",
                            "usage": {"input": 12, "output": 8, "cacheRead": 0, "cacheWrite": 0},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "model": "demo-model-v1",
                            "stopReason": "stop",
                            "usage": {"input": 12, "output": 18, "cacheRead": 0, "cacheWrite": 0},
                        },
                    }
                ),
            ]
        ),
        exit_code=0,
    )
    assert settled_after_stream.status == "completed"
    assert settled_after_stream.token_usage["total_tokens"] == 30
    assert settled_after_stream.llm_calls == 1

    # 4. Terminal assistant error or empty stream marks failed.
    terminal_err = parse_pure_pi_jsonl(json.dumps(events[4]) + "\n", exit_code=0)
    assert terminal_err.status == "failed"
    assert "transient 429" in terminal_err.error

    empty_fail = parse_pure_pi_jsonl("", exit_code=1, stderr="fatal: connection refused")
    assert empty_fail.status == "failed"
    assert "connection refused" in empty_fail.error


def test_pure_pi_end_to_end_matrix_timeout_fingerprint_and_scorecard(tmp_path: Path) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "task_pass", instruction="Fix parser bug.")
    _make_task(tasks_root, "task_timeout", instruction="Fix slow timeout bug.")
    tasks = discover_tasks(tasks_root)
    src_root = _make_source_checkout(tmp_path)

    # Host read-only Node + Pi layout fixture.
    host_pi_bin = tmp_path / "host-pi-bin"
    host_node_bin = tmp_path / "host-node-bin"
    host_pi_bin.mkdir()
    host_node_bin.mkdir()
    (host_pi_bin / "pi").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (host_node_bin / "node").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    host_layout = HostPiLayout(
        pi_bin_dir=host_pi_bin,
        pi_exec_name="pi",
        node_bin_dir=host_node_bin,
    )

    secret_key = "sk-pure-pi-live-secret-abcdef"
    providers_file = tmp_path / "providers.json"
    providers_file.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "id": "acme-gw",
                        "dialect": "openai-chat",
                        "default_model": "demo-model-v1",
                        "default": True,
                        "endpoints": [
                            {
                                "base_url": "http://127.0.0.1:8788/p/acme/v1",
                                "api_key": secret_key,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    pass_jsonl = "\n".join(
        [
            json.dumps(
                {"type": "tool_execution_start", "toolName": "edit", "args": {"path": "foo.py"}}
            ),
            json.dumps({"type": "tool_execution_end", "toolName": "edit", "isError": False}),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "model": "demo-model-v1",
                        "stopReason": "stop",
                        "usage": {
                            "input": 4000,
                            "output": 800,
                            "cacheRead": 16000,
                            "cacheWrite": 0,
                        },
                        "content": [{"type": "text", "text": f"Done (leaked {secret_key})."}],
                    },
                }
            ),
        ]
    )
    timeout_jsonl = json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "model": "demo-model-v1",
                "stopReason": "toolUse",
                "usage": {"input": 3000, "output": 400, "cacheRead": 9000, "cacheWrite": 0},
                "content": [],
            },
        }
    )

    copied_models_json: list[str] = []
    run_calls: list[list[str]] = []
    exec_cmds: list[str] = []
    active_instruction: dict[str, str] = {}

    def fake_docker(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del input, capture_output, text
        sub = argv[1]
        if sub == "image":
            return subprocess.CompletedProcess(argv, 0, "sha256:fakeimg\n", "")
        if sub == "run":
            run_calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, "cid-pure-pi\n", "")
        if sub == "cp":
            src_arg, dst_arg = argv[2], argv[3]
            if dst_arg.endswith("/models.json"):
                copied_models_json.append(Path(src_arg).read_text(encoding="utf-8"))
            elif dst_arg.endswith("/olympus-instruction.txt"):
                active_instruction["current"] = Path(src_arg).read_text(encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if sub == "rm":
            return subprocess.CompletedProcess(argv, 0, "", "")
        if sub == "exec":
            cmd = argv[-1]
            exec_cmds.append(cmd)
            is_timeout_task = "slow timeout" in active_instruction.get("current", "")
            if cmd == "true":
                return subprocess.CompletedProcess(argv, 0, "", "")
            if "# OLYMPUS_PI_PROVISION" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, "OLYMPUS_PI_BIN=/tmp/olympus-pi/bin/pi\n", ""
                )
            if "--is-inside-work-tree" in cmd:
                return subprocess.CompletedProcess(argv, 0, "true\n", "")
            if "OLYMPUS_REPO=" in cmd:
                return subprocess.CompletedProcess(argv, 0, "OLYMPUS_REPO=/workspace/repo\n", "")
            if "# OLYMPUS_GATEWAY_RELAY" in cmd:
                return subprocess.CompletedProcess(argv, 0, "OLYMPUS_GATEWAY_RELAY_READY\n", "")
            if "# OLYMPUS_GIT_SANITIZE" in cmd:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    'OLYMPUS_GIT_SANITIZED={"head":"deadbeef1234","commit_count":1,"ref_count":0,"remote_count":0}\n',
                    "",
                )
            if "rev-parse --verify HEAD^{commit}" in cmd:
                return subprocess.CompletedProcess(argv, 0, "deadbeef1234\n", "")
            if "# OLYMPUS_PURE_PI_RUN" in cmd:
                if is_timeout_task:
                    raise subprocess.TimeoutExpired(argv, timeout or 10)
                return subprocess.CompletedProcess(argv, 0, "", "")
            if "# OLYMPUS_PURE_PI_EVENTS" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, (timeout_jsonl if is_timeout_task else pass_jsonl) + "\n", ""
                )
            if "TERM_DONE" in cmd or "STILL_ALIVE" in cmd:
                return subprocess.CompletedProcess(argv, 0, "TERM_DONE\n", "")
            if "# OLYMPUS_PATCH_CAPTURE" in cmd:
                diff = (
                    "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n"
                    "@@ -1 +1 @@\n-old\n+new\n"
                )
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    json.dumps({"patch": "" if is_timeout_task else diff}) + "\n",
                    "",
                )
            if "bash /tests/test.sh" in cmd:
                return subprocess.CompletedProcess(argv, 0, "1 passed\n", "")
            if "/logs/verifier/reward.txt" in cmd:
                return subprocess.CompletedProcess(argv, 0, "1\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")
        raise AssertionError(f"unexpected docker command: {argv}")

    arm = WorkflowArmSpec.parse(
        "pure_pi",
        default_provider="acme-gw",
        default_model="demo-model-v1",
    )
    options = EvalRunOptions(
        output_dir=tmp_path / "out",
        source_root=src_root,
        providers_file=providers_file,
        host_pi_layout=host_layout,
        pricing_by_model={
            "demo-model-v1": ModelPricing(
                input_per_1m=0.5,
                output_per_1m=2.0,
                cached_input_per_1m=0.1,
                currency="CNY",
            )
        },
    )
    evaluator = DockerWorkflowEvaluator(options, cli=DockerCli(runner=fake_docker))
    results = asyncio.run(evaluator.run_matrix(tasks, [arm], concurrency=1))
    by_task = {r.task_id: r for r in results}

    # Verify zero Olympus install/archive and read-only host Pi/Node mounts.
    assert not (options.output_dir / ".olympus-src.tar.gz").exists()
    assert not any("olympus session start" in c for c in exec_cmds)
    assert not any("tar -xzf /tmp/olympus-src.tar.gz" in c for c in exec_cmds)
    assert len(run_calls) == 2
    for rc in run_calls:
        joined_rc = " ".join(rc)
        assert "/opt/olympus-host-pi/bin:ro" in joined_rc
        assert "/opt/olympus-host-node/bin:ro" in joined_rc
        assert "/tmp/olympus-providers.json" not in joined_rc
    assert len(copied_models_json) == 2
    assert all(secret_key not in doc for doc in copied_models_json)

    # Verify passing trial metrics, redaction, and drivers_used.
    r_pass = by_task["task_pass"]
    assert r_pass.resolved is True
    assert r_pass.workflow == "pure_pi"
    assert r_pass.drivers_used == ["pi"]
    assert r_pass.model == "demo-model-v1"
    assert r_pass.token_usage["total_tokens"] == 20800
    assert r_pass.token_usage["cache_hit_rate"] == 0.8
    assert r_pass.patch_lines > 0
    assert r_pass.estimated_cost is not None and r_pass.estimated_cost > 0
    env_text = (Path(r_pass.artifact_dir) / "envelope.json").read_text(encoding="utf-8")
    assert secret_key not in env_text
    assert "<REDACTED>" in env_text

    # Verify timed-out trial skips verifier yet recovers partial JSONL tokens.
    r_to = by_task["task_timeout"]
    assert r_to.resolved is False
    assert r_to.failure_category == "timeout"
    assert r_to.drivers_used == ["pi"]
    assert r_to.token_usage["total_tokens"] == 12400

    # Scorecard JSON + Markdown render cleanly with pure_pi arm metrics.
    json_path, md_path, scorecard = write_scorecard_artifacts(
        options.output_dir,
        results,
        arm_order=[arm.label],
        task_order=[t.task_id for t in tasks],
    )
    assert json_path.is_file() and md_path.is_file()
    summary = scorecard["arm_summaries"]["pure_pi"]
    assert summary["workflow"] == "pure_pi"
    assert summary["drivers_used"] == ["pi"]
    assert summary["resolved"] == 1
    assert summary["total"] == 2
    assert summary["total_tokens"] == 20800 + 12400
    md = render_scorecard_markdown(scorecard)
    assert "| `pure_pi` | `pure_pi` | `pi` | `demo-model-v1` |" in md
    assert "1/2 (50.0%; valid 2)" in md

    # Pure Pi fingerprint is invariant to Olympus source_digest, sensitive to gateway changes.
    fp_a = evaluator._trial_fingerprint(
        tasks[0],
        arm,
        source_digest="src-v1",
        image="example/bench:latest",
        gateway_digest="gw-1",
    )
    fp_b = evaluator._trial_fingerprint(
        tasks[0],
        arm,
        source_digest="src-v2",
        image="example/bench:latest",
        gateway_digest="gw-1",
    )
    fp_c = evaluator._trial_fingerprint(
        tasks[0],
        arm,
        source_digest="src-v1",
        image="example/bench:latest",
        gateway_digest="gw-2",
    )
    assert fp_a == fp_b
    assert fp_a != fp_c

    # Network mode changes invalidate fingerprint even when proxy forwarding is disabled.
    ev_host = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-host",
            source_root=src_root,
            network="host",
            forward_host_proxy=False,
        ),
        cli=DockerCli(runner=fake_docker),
    )
    ev_bridge = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-bridge",
            source_root=src_root,
            network="bridge",
            forward_host_proxy=False,
        ),
        cli=DockerCli(runner=fake_docker),
    )
    assert ev_host._trial_fingerprint(
        tasks[0], arm, source_digest="src-v1", image="example/bench:latest", gateway_digest="gw-1"
    ) != ev_bridge._trial_fingerprint(
        tasks[0], arm, source_digest="src-v1", image="example/bench:latest", gateway_digest="gw-1"
    )


def test_pi_pstack_skill_arm_injection_pricing_and_head_to_head_scorecard(tmp_path: Path) -> None:
    # 1. Arm parsing for pi_pstack_skill strips Olympus drivers and flags bare-Pi + pstack skills.
    skill_arm = WorkflowArmSpec.parse(
        "skill=PI_PSTACK_SKILL@demo-model-v1",
        default_provider="acme-gw",
        default_stage_driver="opencode",
        default_worker_driver="opencode",
        default_reviewer_driver="opencode",
    )
    assert skill_arm.label == "skill"
    assert skill_arm.workflow == PI_PSTACK_SKILL_WORKFLOW
    assert skill_arm.runner == "pi_pstack_skill"
    assert skill_arm.is_bare_pi is True
    assert skill_arm.is_pure_pi is False
    assert skill_arm.uses_pstack_skills is True
    assert skill_arm.stage_driver is None
    assert _arm_requires_pi(skill_arm) is True
    assert _arm_needs_pi(skill_arm) is True
    assert _arm_uses_opencode(skill_arm) is False

    # 2. Skill loader reads the real repo's decoupled pstack skills and excludes read-only skills.
    repo_root = Path(__file__).resolve().parents[2]
    prompt_text = load_pstack_skill_prompt(repo_root)
    assert "Evidence-First Exploration" in prompt_text
    assert "Root-Cause Bugfix Discipline" in prompt_text
    assert "Surgical Worktree Build" in prompt_text
    assert "Real-Surface Verification" in prompt_text
    assert "Thermo-Nuclear Dual-Lane Audit" in prompt_text
    assert "Operate strictly read-only" not in prompt_text
    assert "InterrogateReport" not in prompt_text

    # Missing skill file fails loudly.
    with pytest.raises(FileNotFoundError):
        load_pstack_skill_prompt(tmp_path)

    # 3. Command builder injects --append-system-prompt while keeping isolation flags intact.
    cmd = build_pure_pi_command(
        pi_bin="/tmp/olympus-pi/bin/pi",
        arm=skill_arm,
        gateway_provider="olympus-gateway",
        gateway_model="demo-model-v1",
        append_system_prompt_path=DEFAULT_PURE_PI_SKILLS_PROMPT_PATH,
    )
    assert f"--append-system-prompt {DEFAULT_PURE_PI_SKILLS_PROMPT_PATH}" in cmd
    assert "--no-skills" in cmd
    assert "--no-extensions" in cmd
    assert "--no-context-files" in cmd

    # 4. End-to-end pure_pi vs pi_pstack_skill matrix + prefixed pricing lookup + fingerprint.
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "task_ab", instruction="Fix edge case.")
    tasks = discover_tasks(tasks_root)

    src_root = _make_source_checkout(tmp_path)
    skills_dir = src_root / "src" / "olympus" / "skills" / "pstack"
    skills_dir.mkdir(parents=True)
    for fname in PURE_PI_PSTACK_SKILL_FILES:
        (skills_dir / fname).write_text(f"# Skill {fname}\nFollow {fname}.\n", encoding="utf-8")

    host_pi_bin = tmp_path / "host-pi-bin"
    host_node_bin = tmp_path / "host-node-bin"
    host_pi_bin.mkdir()
    host_node_bin.mkdir()
    (host_pi_bin / "pi").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (host_node_bin / "node").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    host_layout = HostPiLayout(
        pi_bin_dir=host_pi_bin,
        pi_exec_name="pi",
        node_bin_dir=host_node_bin,
    )

    providers_file = tmp_path / "providers.json"
    providers_file.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "id": "acme-gw",
                        "dialect": "openai-chat",
                        "default_model": "demo-model-v1",
                        "default": True,
                        "endpoints": [
                            {
                                "base_url": "http://127.0.0.1:8788/p/acme/v1",
                                "api_key": "sk-acme-key-123456",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    copied_skills: list[str] = []
    pi_run_cmds: list[str] = []
    active_is_skill = [False]

    def fake_docker(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del input, capture_output, text, timeout
        sub = argv[1]
        if sub == "image":
            return subprocess.CompletedProcess(argv, 0, "sha256:fakeimg\n", "")
        if sub == "run":
            active_is_skill[0] = False
            return subprocess.CompletedProcess(argv, 0, "cid-ab\n", "")
        if sub == "cp":
            src_arg, dst_arg = argv[2], argv[3]
            if dst_arg.endswith("/olympus-pstack-skills.md"):
                copied_skills.append(Path(src_arg).read_text(encoding="utf-8"))
                active_is_skill[0] = True
            return subprocess.CompletedProcess(argv, 0, "", "")
        if sub == "rm":
            return subprocess.CompletedProcess(argv, 0, "", "")
        if sub == "exec":
            cmd_str = argv[-1]
            if cmd_str == "true":
                return subprocess.CompletedProcess(argv, 0, "", "")
            if "# OLYMPUS_PI_PROVISION" in cmd_str:
                return subprocess.CompletedProcess(
                    argv, 0, "OLYMPUS_PI_BIN=/tmp/olympus-pi/bin/pi\n", ""
                )
            if "--is-inside-work-tree" in cmd_str:
                return subprocess.CompletedProcess(argv, 0, "true\n", "")
            if "OLYMPUS_REPO=" in cmd_str:
                return subprocess.CompletedProcess(argv, 0, "OLYMPUS_REPO=/workspace/repo\n", "")
            if "# OLYMPUS_GATEWAY_RELAY" in cmd_str:
                return subprocess.CompletedProcess(argv, 0, "OLYMPUS_GATEWAY_RELAY_READY\n", "")
            if "# OLYMPUS_GIT_SANITIZE" in cmd_str:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    'OLYMPUS_GIT_SANITIZED={"head":"deadbeef","commit_count":1,"ref_count":0,"remote_count":0}\n',
                    "",
                )
            if "rev-parse --verify HEAD^{commit}" in cmd_str:
                return subprocess.CompletedProcess(argv, 0, "deadbeef\n", "")
            if "# OLYMPUS_PURE_PI_RUN" in cmd_str:
                pi_run_cmds.append(cmd_str)
                return subprocess.CompletedProcess(argv, 0, "", "")
            if "# OLYMPUS_PURE_PI_EVENTS" in cmd_str:
                jsonl = json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "model": "demo-model-v1",
                            "stopReason": "stop",
                            "usage": {
                                "input": 2000,
                                "output": 500,
                                "cacheRead": 8000,
                                "cacheWrite": 0,
                            },
                            "content": [{"type": "text", "text": "Fixed."}],
                        },
                    }
                )
                return subprocess.CompletedProcess(argv, 0, jsonl + "\n", "")
            if "# OLYMPUS_PATCH_CAPTURE" in cmd_str:
                diff = (
                    "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
                    "@@ -1 +1 @@\n-x\n+y\n"
                )
                return subprocess.CompletedProcess(
                    argv, 0, json.dumps({"patch": diff}) + "\n", ""
                )
            if "bash /tests/test.sh" in cmd_str:
                return subprocess.CompletedProcess(argv, 0, "ok\n", "")
            if "/logs/verifier/reward.txt" in cmd_str:
                return subprocess.CompletedProcess(
                    argv, 0, "1\n" if active_is_skill[0] else "0\n", ""
                )
            return subprocess.CompletedProcess(argv, 0, "", "")
        raise AssertionError(f"unexpected docker command: {argv}")

    arms = [
        WorkflowArmSpec.parse("pure_pi", default_provider="acme-gw", default_model="demo-model-v1"),
        WorkflowArmSpec.parse(
            "pi_pstack_skill", default_provider="acme-gw", default_model="demo-model-v1"
        ),
    ]
    # Pricing table keyed only by prefixed name 'acme-gw/demo-model-v1' while Pi reports bare ID.
    options = EvalRunOptions(
        output_dir=tmp_path / "out-ab",
        source_root=src_root,
        providers_file=providers_file,
        host_pi_layout=host_layout,
        pricing_by_model={
            "acme-gw/demo-model-v1": ModelPricing(
                input_per_1m=1.0, output_per_1m=2.0, cached_input_per_1m=0.1, currency="CNY"
            )
        },
    )
    evaluator = DockerWorkflowEvaluator(options, cli=DockerCli(runner=fake_docker))
    results = asyncio.run(evaluator.run_matrix(tasks, arms, concurrency=1))
    by_arm = {r.arm: r for r in results}

    assert len(copied_skills) == 1
    assert "Skill bugfix.md" in copied_skills[0]
    assert len(pi_run_cmds) == 2
    assert "--append-system-prompt" not in pi_run_cmds[0]
    assert f"--append-system-prompt {DEFAULT_PURE_PI_SKILLS_PROMPT_PATH}" in pi_run_cmds[1]

    assert by_arm["pure_pi"].resolved is False
    assert by_arm["pi_pstack_skill"].resolved is True
    assert by_arm["pure_pi"].estimated_cost is not None
    assert by_arm["pi_pstack_skill"].estimated_cost is not None
    assert by_arm["pi_pstack_skill"].drivers_used == ["pi"]
    assert "pi_pstack_skill" in by_arm["pi_pstack_skill"].token_usage["by_actor"]

    scorecard = summarize_scorecard(
        results, arm_order=["pure_pi", "pi_pstack_skill"], task_order=["task_ab"]
    )
    assert scorecard["head_to_head"]["resolve_rate_delta"] == -1.0
    assert scorecard["head_to_head"]["only_arm_b"] == ["task_ab"]
    md = render_scorecard_markdown(scorecard)
    assert "## Head-to-Head (`pure_pi` vs `pi_pstack_skill`)" in md
    assert "| `pi_pstack_skill` | `pi_pstack_skill` | `pi` | `demo-model-v1` |" in md

    # Editing a pstack skill invalidates pi_pstack_skill fingerprint but NOT pure_pi fingerprint.
    fp_pure_before = evaluator._trial_fingerprint(
        tasks[0], arms[0], source_digest="", image="example/bench:latest", skills_digest="s1"
    )
    fp_pure_after = evaluator._trial_fingerprint(
        tasks[0], arms[0], source_digest="", image="example/bench:latest", skills_digest="s2"
    )
    fp_skill_before = evaluator._trial_fingerprint(
        tasks[0], arms[1], source_digest="", image="example/bench:latest", skills_digest="s1"
    )
    fp_skill_after = evaluator._trial_fingerprint(
        tasks[0], arms[1], source_digest="", image="example/bench:latest", skills_digest="s2"
    )
    assert fp_pure_before == fp_pure_after
    assert fp_skill_before != fp_skill_after

    # Pricing lookup handles provider-prefixed keys even when model ID itself contains '/',
    # without conflating distinct vendor namespaces (vendor-a/model-v1 != acme/vendor-b/model-v1).
    slash_ev = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-slash",
            source_root=src_root,
            pricing_by_model={
                "acme/vendor-b/model-v1": ModelPricing(
                    input_per_1m=1.5, output_per_1m=3.0, currency="CNY"
                )
            },
        ),
        cli=DockerCli(runner=fake_docker),
    )
    resolved_price = slash_ev._resolve_pricing("vendor-b/model-v1", provider="acme")
    assert resolved_price is not None
    assert resolved_price.input_per_1m == 1.5
    assert slash_ev._resolve_pricing("vendor-a/model-v1") is None
    assert slash_ev._resolve_pricing("vendor-a/model-v1", provider="acme") is None
    # Explicit provider must never strip an unrelated namespace segment.
    ns_ev = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-ns",
            source_root=src_root,
            pricing_by_model={
                "vendor-b/model-v1": ModelPricing(
                    input_per_1m=2.0, output_per_1m=4.0, currency="CNY"
                )
            },
        ),
        cli=DockerCli(runner=fake_docker),
    )
    assert ns_ev._resolve_pricing("vendor-a/vendor-b/model-v1", provider="acme") is None
    assert ns_ev._resolve_pricing("vendor-a/vendor-b/model-v1") is None
    assert ns_ev._resolve_pricing("acme/vendor-b/model-v1", provider="acme") is not None

    # Stderr redaction in _run_pure_pi_agent occurs BEFORE 400-char tail truncation and
    # _tail never slices mid-<REDACTED>, preventing fragments or <REDACTED>ACTED> artifacts.
    long_secret = "tok-long-secret-" + ("Z" * 80)
    long_stderr = ("x" * 1000) + long_secret + ("y" * 391)

    def fake_fail_docker(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del input, capture_output, text, timeout
        cmd_str = argv[-1]
        if "# OLYMPUS_PURE_PI_RUN" in cmd_str:
            return subprocess.CompletedProcess(argv, 1, "", long_stderr)
        return subprocess.CompletedProcess(argv, 0, "", "")

    fail_trial_dir = tmp_path / "fail-redaction-trial"
    fail_trial_dir.mkdir()
    fail_container = DockerWorkflowContainer(
        name="cid-fail",
        image="example/bench:latest",
        cli=DockerCli(runner=fake_fail_docker),
    )
    fail_outcome = asyncio.run(
        slash_ev._run_pure_pi_agent(
            container=fail_container,
            trial_dir=fail_trial_dir,
            workspace="/workspace/repo",
            pi_bin="/tmp/olympus-pi/bin/pi",
            arm=arms[0],
            gateway=resolve_pure_pi_gateway(
                arms[0], providers_file=providers_file, container_envs={}
            ),
            agent_timeout=30.0,
            secrets=(long_secret, "RED"),
        )
    )
    assert "Z" * 20 not in fail_outcome.envelope.error
    assert "ACTED>" not in fail_outcome.envelope.error
    assert "<<REDACTED>" not in fail_outcome.envelope.error
    fail_env_text = (fail_trial_dir / "envelope.json").read_text(encoding="utf-8")
    assert "Z" * 20 not in fail_env_text
    assert "ACTED>" not in fail_env_text
    assert "<<REDACTED>" not in fail_env_text


def test_agent_timeout_zero_validation_cli_and_task_toml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert validate_agent_timeout(0) == 0.0
    assert validate_agent_timeout(-0.0) == 0.0
    assert effective_subprocess_timeout(0) is None
    assert effective_subprocess_timeout(0.0) is None
    assert effective_subprocess_timeout(None) is None
    assert effective_subprocess_timeout(120.0) == 120.0
    assert format_agent_timeout(0) == "unlimited (0)"
    assert format_agent_timeout(0.0) == "unlimited (0)"
    assert format_agent_timeout(1200.0) == "1200s"
    assert format_agent_timeout(None) == "per-task"

    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            validate_agent_timeout(bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        EvalRunOptions(output_dir=tmp_path / "bad", agent_timeout_override_sec=-5.0)

    tasks_root = tmp_path / "tasks"
    task_dir = _make_task(tasks_root, "unlimited_toml")
    (task_dir / "task.toml").write_text(
        '[environment]\ndocker_image = "example/bench:latest"\n\n'
        "[agent]\ntimeout_sec = 0\n\n[verifier]\ntimeout_sec = 120\n",
        encoding="utf-8",
    )
    loaded = DockerBenchmarkTask.from_dir(task_dir)
    assert loaded.agent_timeout_sec == 0.0

    bad_bool_dir = _make_task(tmp_path / "bad_tasks", "bool_toml")
    (bad_bool_dir / "task.toml").write_text(
        '[environment]\ndocker_image = "example/bench:latest"\n\n'
        "[agent]\ntimeout_sec = false\n\n[verifier]\ntimeout_sec = 120\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        DockerBenchmarkTask.from_dir(bad_bool_dir)

    parser = build_arg_parser()
    parsed = parser.parse_args(
        [
            "--tasks-root",
            str(tasks_root),
            "--output-dir",
            str(tmp_path / "out"),
            "--agent-timeout",
            "0",
        ]
    )
    assert parsed.agent_timeout == 0.0

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--tasks-root",
                str(tasks_root),
                "--output-dir",
                str(tmp_path / "out"),
                "--agent-timeout",
                "-10",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--tasks-root",
                str(tasks_root),
                "--output-dir",
                str(tmp_path / "out"),
                "--agent-timeout",
                "nan",
            ]
        )

    rc = main(
        [
            "--tasks-root",
            str(tasks_root),
            "--output-dir",
            str(tmp_path / "out"),
            "--arm",
            "pure_pi",
            "--arm",
            "pstack_bugfix",
            "--agent-timeout",
            "0",
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    plan = json.loads(captured)
    assert plan["agent_timeout"] == "unlimited (0)"
    assert plan["tasks"][0]["agent_timeout"] == "unlimited (0)"


def test_unlimited_agent_timeout_passes_none_to_subprocess_for_olympus_and_bare_pi(
    tmp_path: Path,
) -> None:
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "long_task")
    source_root = _make_source_checkout(tmp_path)
    (source_root / "src" / "olympus" / "skills" / "pstack").mkdir(parents=True, exist_ok=True)
    for skill_name in PURE_PI_PSTACK_SKILL_FILES:
        (source_root / "src" / "olympus" / "skills" / "pstack" / skill_name).write_text(
            f"# {skill_name}\n", encoding="utf-8"
        )

    providers_file = tmp_path / "providers.json"
    providers_file.write_text(
        json.dumps(
            {
                "providers": {
                    "acme": {
                        "dialect": "openai_compatible",
                        "base_url": "https://api.example.test/v1",
                        "api_key": "sk-test-unlimited",
                        "default_model": "demo-model-v1",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    host_pi_bin_dir = tmp_path / "host-pi" / "bin"
    host_pi_install_dir = tmp_path / "host-pi" / "install"
    host_node_bin_dir = tmp_path / "host-node" / "bin"
    host_pi_bin_dir.mkdir(parents=True)
    host_pi_install_dir.mkdir(parents=True)
    host_node_bin_dir.mkdir(parents=True)
    (host_pi_bin_dir / "pi").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (host_node_bin_dir / "node").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    host_pi_layout = HostPiLayout(
        pi_bin_dir=host_pi_bin_dir,
        pi_exec_name="pi",
        pi_install_dir=host_pi_install_dir,
        node_bin_dir=host_node_bin_dir,
    )

    recorded_timeouts: list[tuple[str, float | None]] = []
    pi_events = "\n".join(
        [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "model": "demo-model-v1",
                        "stopReason": "stop",
                        "content": [{"type": "text", "text": "Fixed."}],
                        "usage": {
                            "input": 100,
                            "output": 40,
                            "cacheRead": 20,
                            "cacheWrite": 0,
                            "totalTokens": 160,
                        },
                    },
                }
            )
        ]
    )

    def fake_docker(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del input, capture_output, text
        sub = argv[1]
        if sub == "run":
            return subprocess.CompletedProcess(argv, 0, "cid-unlimited\n", "")
        if sub in ("cp", "rm", "image"):
            return subprocess.CompletedProcess(argv, 0, "sha256:img\n", "")
        if sub == "exec":
            cmd = argv[-1]
            if "# OLYMPUS_PI_PROVISION" in cmd:
                return subprocess.CompletedProcess(
                    argv, 0, "OLYMPUS_PI_BIN=/tmp/olympus-pi/bin/pi\n", ""
                )
            if "tar -xzf" in cmd:
                return subprocess.CompletedProcess(argv, 0, "/opt/olympus/venv/bin/olympus\n", "")
            if "--is-inside-work-tree" in cmd:
                return subprocess.CompletedProcess(argv, 0, "true\n", "")
            if "OLYMPUS_REPO=" in cmd:
                return subprocess.CompletedProcess(argv, 0, "OLYMPUS_REPO=/workspace/repo\n", "")
            if "# OLYMPUS_GATEWAY_RELAY" in cmd:
                return subprocess.CompletedProcess(argv, 0, "OLYMPUS_GATEWAY_RELAY_READY\n", "")
            if "# OLYMPUS_GIT_SANITIZE" in cmd:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    'OLYMPUS_GIT_SANITIZED={"head":"deadbeef","commit_count":1,"ref_count":0,"remote_count":0}\n',
                    "",
                )
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(argv, 0, "deadbeef\n", "")
            if "session start" in cmd:
                recorded_timeouts.append(("olympus", timeout))
                env = {"run_id": "run-unlim-1", "status": "completed", "model": "demo-model-v1"}
                return subprocess.CompletedProcess(argv, 0, json.dumps(env), "")
            if "# OLYMPUS_PURE_PI_RUN" in cmd:
                recorded_timeouts.append(("pure_pi", timeout))
                return subprocess.CompletedProcess(argv, 0, pi_events + "\n", "")
            if "cat /tmp/olympus-pure-pi-events.jsonl" in cmd:
                return subprocess.CompletedProcess(argv, 0, pi_events + "\n", "")
            if "# OLYMPUS_PATCH_CAPTURE" in cmd:
                return subprocess.CompletedProcess(
                    argv,
                    0,
                    json.dumps(
                        {
                            "patch": "",
                            "untracked_total": 0,
                            "untracked_truncated": False,
                            "binary_untracked": [],
                        }
                    ),
                    "",
                )
            if "bash /tests/test.sh" in cmd:
                recorded_timeouts.append(("verifier", timeout))
                return subprocess.CompletedProcess(argv, 0, "ok\n", "")
            if "reward.txt" in cmd:
                return subprocess.CompletedProcess(argv, 0, "1\n", "")
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    out_dir = tmp_path / "out-unlimited"
    evaluator = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=out_dir,
            source_root=source_root,
            providers_file=providers_file,
            host_pi_layout=host_pi_layout,
            agent_timeout_override_sec=0.0,
            verifier_timeout_override_sec=180.0,
        ),
        cli=DockerCli(runner=fake_docker),
    )
    task = DockerBenchmarkTask.from_dir(tasks_root / "long_task")
    olympus_arm = WorkflowArmSpec(
        label="pstack_bugfix",
        workflow="pstack_bugfix",
        provider="acme",
        model="demo-model-v1",
    )
    pi_arm = WorkflowArmSpec(
        label="pure_pi",
        workflow=PURE_PI_WORKFLOW,
        provider="acme",
        model="demo-model-v1",
    )
    skill_arm = WorkflowArmSpec(
        label="pi_pstack_skill",
        workflow=PI_PSTACK_SKILL_WORKFLOW,
        provider="acme",
        model="demo-model-v1",
    )

    results = asyncio.run(evaluator.run_matrix([task], [olympus_arm, pi_arm, skill_arm]))
    assert len(results) == 3
    assert [
        (r.arm, r.resolved, r.failure_category, r.failure_excerpt) for r in results
    ] == [
        ("pstack_bugfix", True, "passed", ""),
        ("pure_pi", True, "passed", ""),
        ("pi_pstack_skill", True, "passed", ""),
    ]
    assert all(r.agent_timeout_sec == 0.0 for r in results)

    # Agent commands received timeout=None (unlimited); verifier kept its finite timeout.
    agent_calls = [entry for entry in recorded_timeouts if entry[0] in ("olympus", "pure_pi")]
    assert len(agent_calls) == 3
    assert all(t is None for _, t in agent_calls)
    verifier_calls = [entry for entry in recorded_timeouts if entry[0] == "verifier"]
    assert verifier_calls and all(t == 180.0 for _, t in verifier_calls)

    # Fingerprints distinguish unlimited (0) from finite timeouts.
    finite_evaluator = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-finite",
            source_root=source_root,
            providers_file=providers_file,
            host_pi_layout=host_pi_layout,
            agent_timeout_override_sec=1200.0,
        ),
        cli=DockerCli(runner=fake_docker),
    )
    fp_unlimited = evaluator._trial_fingerprint(
        task, pi_arm, source_digest="", image="example/bench:latest"
    )
    fp_finite = finite_evaluator._trial_fingerprint(
        task, pi_arm, source_digest="", image="example/bench:latest"
    )
    assert fp_unlimited != fp_finite

    # result.json, scorecard.json, and scorecard.md all record unlimited (0).
    trial_json = json.loads((Path(results[0].artifact_dir) / "result.json").read_text("utf-8"))
    assert trial_json["agent_timeout_sec"] == 0.0
    assert trial_json["agent_timeout"] == "unlimited (0)"

    json_path, md_path, scorecard = write_scorecard_artifacts(
        out_dir,
        results,
        arm_order=["pstack_bugfix", "pure_pi", "pi_pstack_skill"],
        task_order=["long_task"],
    )
    assert scorecard["agent_timeout_sec"] == 0.0
    assert scorecard["agent_timeout"] == "unlimited (0)"
    for arm_name in ("pstack_bugfix", "pure_pi", "pi_pstack_skill"):
        assert scorecard["arm_summaries"][arm_name]["agent_timeout"] == "unlimited (0)"
        assert scorecard["arm_summaries"][arm_name]["agent_timeout_sec"] == 0.0
    md = md_path.read_text(encoding="utf-8")
    assert "agent_timeout: unlimited (0)" in md
    assert json.loads(json_path.read_text(encoding="utf-8"))["agent_timeout"] == "unlimited (0)"

    # Container exec supports timeout=None (unlimited) and preserves legacy verifier timeout=0.
    container = DockerWorkflowContainer(
        name="cid-exec", image="example/bench:latest", cli=DockerCli(runner=fake_docker)
    )
    assert asyncio.run(container.exec("true", timeout=None)).exit_code == 0

    def fake_zero_timeout(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del input, capture_output, text
        raise subprocess.TimeoutExpired(argv, timeout or 0)

    zero_container = DockerWorkflowContainer(
        name="cid-zero", image="example/bench:latest", cli=DockerCli(runner=fake_zero_timeout)
    )
    zero_res = asyncio.run(zero_container.exec("true", timeout=0))
    assert zero_res.exit_code == 124
    assert "timed out after 0s" in zero_res.stderr

    # Unlimited run never falsely classifies a child exit 124 as agent wall-clock timeout.
    def fake_child_exit_124(
        argv: list[str],
        *,
        input: Any = None,
        capture_output: bool = True,
        text: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del input, capture_output, text
        if "# OLYMPUS_PURE_PI_RUN" in argv[-1]:
            assert timeout is None
            return subprocess.CompletedProcess(argv, 124, "", "inner command timed out")
        return subprocess.CompletedProcess(argv, 0, "", "")

    no_false_timeout_dir = tmp_path / "no-false-timeout"
    no_false_timeout_dir.mkdir()
    outcome = asyncio.run(
        evaluator._run_pure_pi_agent(
            container=DockerWorkflowContainer(
                name="cid-124",
                image="example/bench:latest",
                cli=DockerCli(runner=fake_child_exit_124),
            ),
            trial_dir=no_false_timeout_dir,
            workspace="/workspace/repo",
            pi_bin="/tmp/olympus-pi/bin/pi",
            arm=pi_arm,
            gateway=resolve_pure_pi_gateway(
                pi_arm, providers_file=providers_file, container_envs={}
            ),
            agent_timeout=0.0,
            secrets=(),
        )
    )
    assert outcome.timed_out is False

    # Regression: unlimited fingerprint uses a distinct sentinel ("unlimited") rather than
    # legacy numeric 0.0, so resuming over an old 0-second timeout cache re-executes.
    import hashlib
    from unittest.mock import patch

    captured_payloads: list[dict[str, Any]] = []
    real_dumps = json.dumps

    def _capture_dumps(obj: Any, *args: Any, **kwargs: Any) -> str:
        if isinstance(obj, dict) and "agent_timeout" in obj and "task_id" in obj:
            captured_payloads.append(dict(obj))
        return real_dumps(obj, *args, **kwargs)

    with patch(
        "tests.evals.benchmarks.docker_workflow_eval.json.dumps", side_effect=_capture_dumps
    ):
        fp_unlimited_live = evaluator._trial_fingerprint(
            task, pi_arm, source_digest="", image="example/bench:latest"
        )
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["agent_timeout"] == "unlimited"
    legacy_zero_payload = {**captured_payloads[0], "agent_timeout": 0.0}
    legacy_zero_fp = hashlib.sha256(
        real_dumps(legacy_zero_payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:24]
    assert fp_unlimited_live != legacy_zero_fp

    # Regression: resuming a legacy cached finite-timeout trial (no agent_timeout_sec field)
    # hydrates agent_timeout_sec and never lets mixed finite+unlimited runs summarize as unlimited.
    mixed_dir = tmp_path / "out-mixed"
    task_finite_dir = _make_task(tasks_root, "finite_legacy_task")
    task_finite = DockerBenchmarkTask.from_dir(task_finite_dir)
    task_unlim_dir = _make_task(tasks_root, "unlim_toml_task")
    (task_unlim_dir / "task.toml").write_text(
        '[environment]\ndocker_image = "example/bench:latest"\n\n'
        "[agent]\ntimeout_sec = 0\n\n[verifier]\ntimeout_sec = 120\n",
        encoding="utf-8",
    )
    task_unlim = DockerBenchmarkTask.from_dir(task_unlim_dir)

    mixed_ev = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=mixed_dir,
            source_root=source_root,
            providers_file=providers_file,
            host_pi_layout=host_pi_layout,
            resume=True,
        ),
        cli=DockerCli(runner=fake_docker),
    )
    finite_res = asyncio.run(mixed_ev.run_trial(task_finite, pi_arm))
    finite_result_path = Path(finite_res.artifact_dir) / "result.json"
    legacy_dict = json.loads(finite_result_path.read_text(encoding="utf-8"))
    legacy_dict.pop("agent_timeout_sec", None)
    legacy_dict.pop("agent_timeout", None)
    finite_result_path.write_text(json.dumps(legacy_dict), encoding="utf-8")

    resumed_finite = asyncio.run(mixed_ev.run_trial(task_finite, pi_arm))
    assert resumed_finite.agent_timeout_sec == task_finite.agent_timeout_sec
    fresh_unlim = asyncio.run(mixed_ev.run_trial(task_unlim, pi_arm))
    assert fresh_unlim.agent_timeout_sec == 0.0

    mixed_sc = summarize_scorecard([resumed_finite, fresh_unlim])
    assert mixed_sc["agent_timeout_sec"] is None
    assert mixed_sc["agent_timeout"] == "mixed (unlimited (0), 300s)"
    assert mixed_sc["arm_summaries"]["pure_pi"]["agent_timeout"] == "mixed (unlimited (0), 300s)"
    assert "agent_timeout: mixed (unlimited (0), 300s)" in render_scorecard_markdown(mixed_sc)

    # Also verify direct summarize_scorecard with an unhydrated legacy (None) + unlimited pair.
    legacy_unhydrated = TrialResult.from_dict(legacy_dict)
    assert legacy_unhydrated.agent_timeout_sec is None
    unhydrated_sc = summarize_scorecard([legacy_unhydrated, fresh_unlim])
    assert unhydrated_sc["agent_timeout_sec"] is None
    assert unhydrated_sc["agent_timeout"] == "mixed (unlimited (0), unknown)"


def test_real_git_anti_leakage_sanitization_strips_future_history_and_is_idempotent(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo with space"
    repo.mkdir()

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()

    _git("init")
    _git("config", "user.name", "Eval")
    _git("config", "user.email", "eval@example.com")
    _git("remote", "add", "origin", "https://github.com/example/secret-repo.git")

    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git("add", "app.py")
    _git("commit", "-m", "past commit before base")
    past_sha = _git("rev-parse", "HEAD")

    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git("add", "app.py")
    _git("commit", "-m", "base commit for benchmark")
    base_sha = _git("rev-parse", "HEAD")

    # Add future gold commit, branch, tag, and dangling object.
    (repo / "app.py").write_text("VALUE = 42  # GOLD_FIX_SECRET\n", encoding="utf-8")
    _git("add", "app.py")
    _git("commit", "-m", "gold fix commit leaking solution")
    gold_sha = _git("rev-parse", "HEAD")
    _git("branch", "future-devel", gold_sha)
    _git("tag", "v9.9.9-gold", gold_sha)
    _git("checkout", "--detach", base_sha)

    # Confirm future gold commit is readable before sanitization.
    assert "gold fix commit" in _git("log", "--all", "--oneline")
    assert _git("cat-file", "-t", gold_sha) == "commit"
    assert (repo / ".git" / "logs").exists()

    cmd = build_git_sanitize_command(base_sha)
    res = subprocess.run(
        ["/bin/sh", "-c", cmd],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    parsed = parse_git_sanitize_stdout(res.stdout, expected_base_sha=base_sha)
    assert parsed == {
        "head": base_sha,
        "commit_count": 1,
        "ref_count": 0,
        "remote_count": 0,
    }

    assert _git("rev-parse", "HEAD") == base_sha
    assert _git("rev-list", "--all", "--count") == "1"
    assert _git("for-each-ref") == ""
    assert _git("remote") == ""
    assert _git("status", "--porcelain") == ""
    assert not (repo / ".git" / "logs").exists()
    assert "gold fix" not in _git("log", "--all", "--oneline")
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"

    # Both future gold commit and earlier history objects must be physically gone.
    for purged_sha in (gold_sha, past_sha):
        probe = subprocess.run(
            ["git", "cat-file", "-t", purged_sha],
            cwd=repo,
            capture_output=True,
            text=True,
        )
        assert probe.returncode != 0

    # Idempotency: running sanitization a second time on the already-shallow repo succeeds.
    res2 = subprocess.run(
        ["/bin/sh", "-c", cmd],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res2.returncode == 0, f"stderr={res2.stderr}\nstdout={res2.stdout}"
    assert parse_git_sanitize_stdout(res2.stdout, expected_base_sha=base_sha)["head"] == base_sha

    # Fail-closed validation checks.
    bad_cmd = build_git_sanitize_command("0" * 40)
    bad_res = subprocess.run(
        ["/bin/sh", "-c", bad_cmd],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_res.returncode != 0
    with pytest.raises(RuntimeError, match="no verification marker"):
        parse_git_sanitize_stdout("nothing here\n", expected_base_sha=base_sha)
    with pytest.raises(RuntimeError, match="anti-leakage gate rejected state"):
        parse_git_sanitize_stdout(
            f'OLYMPUS_GIT_SANITIZED={{"head":"{base_sha}","commit_count":2,"ref_count":0,"remote_count":0}}\n',
            expected_base_sha=base_sha,
        )


def test_network_isolation_gateway_discovery_uds_relay_and_proxy_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_NETWORK_MODE == "isolated"
    assert resolve_docker_network_arg("isolated") == "none"
    assert resolve_docker_network_arg("none") == "none"
    assert resolve_docker_network_arg("host") == "host"
    assert resolve_docker_network_arg("custom-net") == "custom-net"

    providers_file = tmp_path / "providers.json"
    providers_file.write_text(
        json.dumps(
            {
                "default_provider": "local-gw",
                "providers": [
                    {
                        "name": "local-gw",
                        "dialect": "openai_compatible",
                        "endpoints": [
                            {"base_url": "http://127.0.0.1:8788/p/demo/v1", "api_key": "k-demo"}
                        ],
                        "models": ["demo-model-v1"],
                    },
                    {
                        "name": "remote-gw",
                        "dialect": "openai_compatible",
                        "endpoints": [
                            {"base_url": "https://api.openai.com/v1", "api_key": "k-remote"}
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    targets, remotes = discover_local_gateway_targets(
        providers_file=providers_file,
        arm_base_url="http://localhost:8789/v1",
        pure_pi_models_json=json.dumps(
            {"providers": {"olympus-gateway": {"baseUrl": "http://[::1]:8788/v1"}}}
        ),
        container_envs={"OPENAI_BASE_URL": "http://127.0.0.1:8790/v1"},
        explicit_ports=(8791,),
    )
    assert targets == (
        LocalGatewayTarget("127.0.0.1", 8788),
        LocalGatewayTarget("127.0.0.1", 8790),
        LocalGatewayTarget("::1", 8788),
        LocalGatewayTarget("localhost", 8789),
        LocalGatewayTarget("localhost", 8791),
    )
    assert remotes == ("https://api.openai.com:443",)

    # Real host TCP <-> UDS relay end-to-end verification.
    async def _exercise_uds_relay() -> None:
        async def _echo(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            data = await r.read(1024)
            w.write(b"GW:" + data)
            await w.drain()
            w.close()
            await w.wait_closed()

        srv = await asyncio.start_server(_echo, "127.0.0.1", 0)
        port = int(srv.sockets[0].getsockname()[1])
        sock_dir_path: Path | None = None
        try:
            async with LocalGatewayRelay([LocalGatewayTarget("127.0.0.1", port)]) as relay:
                sock_dir_path = relay.socket_dir
                sock_path = relay.socket_path_for(port)
                assert sock_path.exists()
                r, w = await asyncio.open_unix_connection(str(sock_path))
                w.write(b"ping")
                await w.drain()
                if w.can_write_eof():
                    w.write_eof()
                reply = await r.read(1024)
                w.close()
                await w.wait_closed()
                assert reply == b"GW:ping"
            assert sock_dir_path is not None and not sock_dir_path.exists()
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(_exercise_uds_relay())

    # Verify isolated trial uses --network none, blocks host proxies, mounts UDS relay,
    # starts container loopback relay for allowlisted port 8788, and runs git sanitize.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t_iso", category="debugging")
    source_root = _make_source_checkout(tmp_path)
    captured_envs: list[str] = []

    class _IsoRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "run" and "--env-file" in argv:
                idx = argv.index("--env-file")
                captured_envs.append(Path(argv[idx + 1]).read_text(encoding="utf-8"))
            return super().__call__(argv, **kwargs)

    runner = _IsoRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r-iso", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )
    ev = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-iso",
            source_root=source_root,
            providers_file=providers_file,
            forward_host_proxy=True,
        ),
        cli=DockerCli(runner=runner),
    )
    res = asyncio.run(
        ev.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t_iso"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert res.resolved is True
    run_calls = [c for c in runner.calls if c[1] == "run"]
    assert len(run_calls) == 1
    net_idx = run_calls[0].index("--network")
    assert run_calls[0][net_idx + 1] == "none"
    assert any(f":{DEFAULT_GATEWAY_RELAY_CONTAINER_DIR}" in arg for arg in run_calls[0])
    assert "HTTP_PROXY=http://127.0.0.1:7890" not in captured_envs[0]
    assert "HTTPS_PROXY=http://127.0.0.1:7890" not in captured_envs[0]
    assert "HTTP_PROXY=\n" in captured_envs[0]
    assert "NO_PROXY=127.0.0.1,localhost,::1" in captured_envs[0]
    relay_cmds = [
        c[-1] for c in runner.calls if c[1] == "exec" and "# OLYMPUS_GATEWAY_RELAY" in c[-1]
    ]
    assert len(relay_cmds) == 1
    assert "8788" in relay_cmds[0]
    sanitize_cmds = [
        c[-1] for c in runner.calls if c[1] == "exec" and "# OLYMPUS_GIT_SANITIZE" in c[-1]
    ]
    assert len(sanitize_cmds) == 1

    # Fail-closed: if git sanitization fails, trial fails as infra_error before agent runs.
    class _SanitizeFailRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "exec" and "# OLYMPUS_GIT_SANITIZE" in argv[-1]:
                return subprocess.CompletedProcess(argv, 1, "", "anti-leakage failed")
            return super().__call__(argv, **kwargs)

    fail_runner = _SanitizeFailRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r-bad", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )
    ev_fail = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-fail",
            source_root=source_root,
            providers_file=providers_file,
        ),
        cli=DockerCli(runner=fail_runner),
    )
    fail_res = asyncio.run(
        ev_fail.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t_iso"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert fail_res.status == "infra_error"
    assert fail_res.failure_category == "infra_error"
    assert "anti-leakage" in fail_res.failure_excerpt
    assert not any("session start" in c[-1] for c in fail_runner.calls if c[1] == "exec")

    # Verify container relay command includes both Python and Node fallback paths.
    relay_script = build_gateway_relay_command([LocalGatewayTarget("127.0.0.1", 8788)])
    assert "OLYMPUS_GATEWAY_RELAY_READY" in relay_script
    assert "127.0.0.1" in relay_script
    assert "RELAY_NODE" in relay_script


def test_stall_monitor_state_machine_progress_idle_and_repeated_error_loop() -> None:
    sig_a, _ = extract_error_signature(
        "2026-12-05T01:00:01Z RateLimitError: 429 too many requests retry in 1.5s at 0x7f12ab"
    )
    sig_b, _ = extract_error_signature(
        "2026-12-05T01:12:44Z RateLimitError: 429 too many requests retry in 9.8s at 0x7f99cd"
    )
    assert sig_a and sig_a == sig_b

    jsonl_sig, jsonl_sample = extract_error_signature(
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "stopReason": "error",
                    "errorMessage": "HTTP 503 service unavailable",
                },
            }
        )
    )
    assert jsonl_sig
    assert "503" in jsonl_sample

    cfg = StallDetectionConfig(
        check_interval_sec=600.0,
        idle_threshold_sec=600.0,
        repeat_error_threshold=3,
    )
    baseline = StallProbeSnapshot(
        workspace_digest="",
        workspace_dirty=False,
        output_bytes=0,
        db_event_count=0,
    )

    # 1. Slow continuous progress (workspace edits, output growth, db progress) never stalls.
    mon_ok = StallMonitor(cfg, start_time=0.0, baseline=baseline)
    assert not mon_ok.observe(
        StallProbeSnapshot("h1", True, 0, 0), now=500.0
    ).stalled
    assert not mon_ok.observe(
        StallProbeSnapshot("h1", True, 1200, 0), now=1000.0
    ).stalled
    assert not mon_ok.observe(
        StallProbeSnapshot("h1", True, 1200, 5), now=1500.0
    ).stalled
    assert not mon_ok.observe(
        StallProbeSnapshot("h2", True, 1200, 5), now=2000.0
    ).stalled

    # 2. Hang at startup with clean workspace & zero output stalls on first threshold check.
    mon_idle = StallMonitor(cfg, start_time=0.0, baseline=baseline)
    dec_idle = mon_idle.observe(
        StallProbeSnapshot("clean-sha", False, 0, 0), now=600.0
    )
    assert dec_idle.stalled is True
    assert "no_progress_idle" in dec_idle.reason

    # 3. Repeated identical error loop with growing output but unchanged workspace stalls.
    mon_loop = StallMonitor(
        StallDetectionConfig(
            check_interval_sec=60.0,
            idle_threshold_sec=600.0,
            repeat_error_threshold=3,
        ),
        start_time=0.0,
        baseline=baseline,
    )
    d1 = mon_loop.observe(
        StallProbeSnapshot("clean-sha", False, 100, 0, sig_a, "RateLimitError: 429"),
        now=60.0,
    )
    d2 = mon_loop.observe(
        StallProbeSnapshot("clean-sha", False, 200, 0, sig_b, "RateLimitError: 429"),
        now=120.0,
    )
    d3 = mon_loop.observe(
        StallProbeSnapshot("clean-sha", False, 300, 0, sig_b, "RateLimitError: 429"),
        now=180.0,
    )
    assert d1.stalled is False
    assert d2.stalled is False
    assert d3.stalled is True
    assert "repeated_error_loop" in d3.reason
    assert d3.repeated_error_count == 3


def test_stall_detection_end_to_end_olympus_and_pure_pi_scorecard_and_cli(
    tmp_path: Path,
) -> None:
    import threading

    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t_progress", category="debugging")
    _make_task(tasks_root, "t_idle", category="debugging")
    _make_task(tasks_root, "t_errloop", category="debugging")
    source_root = _make_source_checkout(tmp_path)

    # Real probe script smoke check on a real git repo.
    probe_repo = tmp_path / "probe_repo"
    probe_repo.mkdir()
    subprocess.run(["git", "init"], cwd=probe_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Eval"], cwd=probe_repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "e@x.com"], cwd=probe_repo, check=True, capture_output=True
    )
    (probe_repo / "a.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=probe_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=probe_repo, check=True, capture_output=True)
    probe_cmd = build_stall_probe_command(str(probe_repo))
    p1 = subprocess.run(
        ["/bin/sh", "-c", probe_cmd], cwd=probe_repo, capture_output=True, text=True
    )
    snap1 = parse_stall_probe_stdout(p1.stdout)
    assert snap1 is not None and snap1["workspace_dirty"] is False
    (probe_repo / "a.txt").write_text("v2\n", encoding="utf-8")
    p2 = subprocess.run(
        ["/bin/sh", "-c", probe_cmd], cwd=probe_repo, capture_output=True, text=True
    )
    snap2 = parse_stall_probe_stdout(p2.stdout)
    assert snap2 is not None and snap2["workspace_dirty"] is True
    assert snap2["workspace_digest"] != snap1["workspace_digest"]

    # Case A: Slow progressing Olympus agent with --agent-timeout 0 completes without stalling.
    release_prog = threading.Event()
    prog_probes = {"n": 0}

    class _ProgressRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "exec":
                cmd = argv[-1]
                if "# OLYMPUS_STALL_PROBE" in cmd:
                    prog_probes["n"] += 1
                    idx = prog_probes["n"]
                    if idx >= 2:
                        release_prog.set()
                    payload = {
                        "workspace_digest": f"ws-step-{idx}",
                        "workspace_dirty": True,
                        "events_bytes": 0,
                        "events_tail": "",
                        "db_event_count": idx,
                        "db_error_tail": "",
                    }
                    return subprocess.CompletedProcess(
                        argv, 0, f"OLYMPUS_STALL_PROBE={json.dumps(payload)}\n", ""
                    )
                if " session start " in cmd:
                    self._active_workflow = "pstack_bugfix"
                    release_prog.wait(timeout=5.0)
                    return subprocess.CompletedProcess(
                        argv, 0, json.dumps({"run_id": "r-prog", "status": "completed"}), ""
                    )
            return super().__call__(argv, **kwargs)

    ev_prog = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-prog",
            source_root=source_root,
            agent_timeout_override_sec=0.0,
            stall_check_interval_sec=0.03,
            stall_idle_threshold_sec=0.08,
        ),
        cli=DockerCli(
            runner=_ProgressRunner(
                envelope_by_workflow={}, reward_by_workflow={"pstack_bugfix": "1"}
            )
        ),
    )
    res_prog = asyncio.run(
        ev_prog.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t_progress"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert res_prog.resolved is True
    assert res_prog.status == "completed"
    assert res_prog.stall_reason == ""
    assert prog_probes["n"] >= 2

    # Case B: Silent idle Olympus agent triggers stall, terminates PGID, and skips verifier.
    release_idle = threading.Event()
    idle_runner_state = {"terminated": False}

    class _IdleStallRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "exec":
                cmd = argv[-1]
                if "# OLYMPUS_STALL_PROBE" in cmd:
                    payload = {
                        "workspace_digest": "clean-ws",
                        "workspace_dirty": False,
                        "events_bytes": 0,
                        "events_tail": "",
                        "db_event_count": 0,
                        "db_error_tail": "",
                    }
                    return subprocess.CompletedProcess(
                        argv, 0, f"OLYMPUS_STALL_PROBE={json.dumps(payload)}\n", ""
                    )
                if "TERMINATED_NO_PGID" in cmd:
                    idle_runner_state["terminated"] = True
                    release_idle.set()
                    return subprocess.CompletedProcess(argv, 0, "TERMINATED\n", "")
                if " session start " in cmd:
                    release_idle.wait(timeout=5.0)
                    return subprocess.CompletedProcess(argv, 143, "", "terminated")
            return super().__call__(argv, **kwargs)

    idle_runner = _IdleStallRunner(
        envelope_by_workflow={}, reward_by_workflow={"pstack_bugfix": "1"}
    )
    ev_idle = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-idle",
            source_root=source_root,
            agent_timeout_override_sec=0.0,
            stall_check_interval_sec=0.02,
            stall_idle_threshold_sec=0.04,
        ),
        cli=DockerCli(runner=idle_runner),
    )
    res_idle = asyncio.run(
        ev_idle.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t_idle"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert idle_runner_state["terminated"] is True
    assert res_idle.resolved is False
    assert res_idle.status == "stalled"
    assert res_idle.failure_category == "stalled"
    assert "no_progress_idle" in res_idle.stall_reason
    assert "agent stalled:" in res_idle.failure_excerpt
    assert not any("bash /tests/test.sh" in c[-1] for c in idle_runner.calls if c[1] == "exec")

    # Case C: Repeating error loop in pure_pi triggers repeated_error_loop stall.
    release_pi = threading.Event()
    pi_probe_count = {"n": 0}
    pi_bin_dir = tmp_path / "pi-bin"
    node_bin_dir = tmp_path / "node-bin"
    pi_bin_dir.mkdir()
    node_bin_dir.mkdir()
    (pi_bin_dir / "pi").write_text("#!/bin/sh\n", encoding="utf-8")
    (node_bin_dir / "node").write_text("#!/bin/sh\n", encoding="utf-8")
    host_pi_layout = HostPiLayout(
        pi_bin_dir=pi_bin_dir,
        pi_exec_name="pi",
        node_bin_dir=node_bin_dir,
    )

    class _PurePiErrLoopRunner(_FakeDockerRunner):
        def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if len(argv) > 1 and argv[1] == "exec":
                cmd = argv[-1]
                if "# OLYMPUS_STALL_PROBE" in cmd:
                    pi_probe_count["n"] += 1
                    err_line = json.dumps(
                        {
                            "type": "message_end",
                            "message": {
                                "role": "assistant",
                                "stopReason": "error",
                                "errorMessage": (
                                    "429 Too Many Requests at "
                                    f"12:00:0{pi_probe_count['n']}"
                                ),
                            },
                        }
                    )
                    payload = {
                        "workspace_digest": "same-ws",
                        "workspace_dirty": False,
                        "events_bytes": pi_probe_count["n"] * 250,
                        "events_tail": err_line + "\n",
                        "db_event_count": 0,
                        "db_error_tail": "",
                    }
                    return subprocess.CompletedProcess(
                        argv, 0, f"OLYMPUS_STALL_PROBE={json.dumps(payload)}\n", ""
                    )
                if "TERMINATED_NO_PGID" in cmd:
                    release_pi.set()
                    return subprocess.CompletedProcess(argv, 0, "TERMINATED\n", "")
                if "# OLYMPUS_PURE_PI_RUN" in cmd:
                    release_pi.wait(timeout=5.0)
                    return subprocess.CompletedProcess(argv, 143, "", "")
                if "# OLYMPUS_PURE_PI_EVENTS" in cmd:
                    return subprocess.CompletedProcess(argv, 0, "", "")
            return super().__call__(argv, **kwargs)

    ev_pi = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out-pi-stall",
            source_root=source_root,
            host_pi_layout=host_pi_layout,
            agent_timeout_override_sec=0.0,
            stall_check_interval_sec=0.02,
            stall_idle_threshold_sec=10.0,
            stall_repeat_error_threshold=3,
        ),
        cli=DockerCli(
            runner=_PurePiErrLoopRunner(envelope_by_workflow={}, reward_by_workflow={})
        ),
    )
    res_pi = asyncio.run(
        ev_pi.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t_errloop"),
            WorkflowArmSpec.parse("pure_pi"),
        )
    )
    assert res_pi.resolved is False
    assert res_pi.status == "stalled"
    assert res_pi.failure_category == "stalled"
    assert "repeated_error_loop" in res_pi.stall_reason
    assert classify_failure(
        resolved=False, status="stalled", patch_lines=0, timed_out=False, infra_error=False
    ) == "stalled"

    # TrialResult round-trip + scorecard JSON/Markdown distinguish stalled vs completed/timeout.
    rt = TrialResult.from_dict(res_idle.to_dict())
    assert rt.status == "stalled"
    assert rt.stall_reason == res_idle.stall_reason

    sc = summarize_scorecard([res_prog, res_idle, res_pi])
    assert sc["arm_summaries"]["pstack_bugfix"]["stalled"] == 1
    assert sc["arm_summaries"]["pstack_bugfix"]["failure_breakdown"]["stalled"] == 1
    assert sc["arm_summaries"]["pure_pi"]["stalled"] == 1
    stalled_traces = [t for t in sc["failure_traces"] if t["status"] == "stalled"]
    assert len(stalled_traces) == 2
    assert all(t["stall_reason"] for t in stalled_traces)
    md = render_scorecard_markdown(sc)
    assert "FAIL(stalled)" in md
    assert "stalled:1" in md

    # CLI flags & validation.
    parser = build_arg_parser()
    ns = parser.parse_args(
        [
            "--tasks-root",
            str(tasks_root),
            "--output-dir",
            str(tmp_path / "cli-out"),
            "--gateway-port",
            "8788",
            "--stall-check-interval",
            "120",
            "--stall-idle-threshold",
            "600",
            "--stall-repeat-error-threshold",
            "4",
        ]
    )
    assert ns.network == "isolated"
    assert ns.gateway_port == [8788]
    assert ns.no_strip_git_history is False
    assert ns.stall_check_interval == 120.0
    assert ns.stall_idle_threshold == 600.0
    assert ns.stall_repeat_error_threshold == 4
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--tasks-root",
                str(tasks_root),
                "--output-dir",
                str(tmp_path),
                "--stall-idle-threshold",
                "0",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--tasks-root",
                str(tasks_root),
                "--output-dir",
                str(tmp_path),
                "--gateway-port",
                "70000",
            ]
        )


def test_codex_r1_p1_regressions_detached_kill_workspace_db_pi_recovery_and_ipv6_relay(
    tmp_path: Path,
) -> None:
    import os
    import socket
    import sqlite3
    import sys
    import time

    # P1-1: build_terminate_pgid_command kills start_new_session=True detached children
    # while leaving an excluded PID (e.g. gateway relay) untouched.
    pgid_file = tmp_path / "agent.pgid"
    child_pid_file = tmp_path / "detached_child.pid"
    relay_pid_file = tmp_path / "relay.pid"
    run_token = "olympus-test-token-p1-1"

    protected_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    relay_pid_file.write_text(f"{protected_proc.pid}\n", encoding="utf-8")
    launcher_script = (
        "import os, subprocess, sys, time\n"
        f"open({str(pgid_file)!r}, 'w').write(str(os.getpid()) + '\\n')\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True)\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid) + '\\n')\n"
        "time.sleep(60)\n"
    )
    agent_env = {**os.environ, "OLYMPUS_AGENT_RUN_TOKEN": run_token}
    agent_proc = subprocess.Popen(
        [sys.executable, "-c", launcher_script],
        env=agent_env,
        start_new_session=True,
    )
    detached_pid = 0
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not child_pid_file.is_file():
            time.sleep(0.05)
        assert child_pid_file.is_file()
        detached_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        assert os.getpgid(detached_pid) != os.getpgid(agent_proc.pid)

        term_cmd = build_terminate_pgid_command(
            str(pgid_file),
            run_token=run_token,
            exclude_pid_file=str(relay_pid_file),
        )
        term_res = subprocess.run(
            ["/bin/sh", "-c", term_cmd],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert term_res.returncode == 0
        assert "TERMINATED" in term_res.stdout
        agent_proc.wait(timeout=5)
        with pytest.raises(ProcessLookupError):
            os.kill(detached_pid, 0)
        assert protected_proc.poll() is None
    finally:
        for proc in (agent_proc, protected_proc):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        if detached_pid > 1:
            from contextlib import suppress

            with suppress(ProcessLookupError):
                os.kill(detached_pid, 9)

    # P1-2: Stall probe tracks untracked subdirectory edits AND clean commits (HEAD changes).
    repo = tmp_path / "ws_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Eval"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "e@x.com"], cwd=repo, check=True, capture_output=True
    )
    (repo / "base.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "base.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    sub = repo / "new_pkg"
    sub.mkdir()
    (sub / "mod.py").write_text("v = 1\n", encoding="utf-8")
    s_dir1 = parse_stall_probe_stdout(
        subprocess.run(
            ["/bin/sh", "-c", build_stall_probe_command(str(repo))],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    (sub / "mod.py").write_text("v = 2\n", encoding="utf-8")
    s_dir2 = parse_stall_probe_stdout(
        subprocess.run(
            ["/bin/sh", "-c", build_stall_probe_command(str(repo))],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert s_dir1 is not None and s_dir2 is not None
    assert s_dir1["workspace_digest"] != s_dir2["workspace_digest"]

    # Non-ASCII untracked filename inside subdirectory must not be broken by git path quoting.
    unicode_file = sub / "船名.py"
    unicode_file.write_text("name = 'v1'\n", encoding="utf-8")
    s_u1 = parse_stall_probe_stdout(
        subprocess.run(
            ["/bin/sh", "-c", build_stall_probe_command(str(repo))],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    unicode_file.write_text("name = 'v2-longer-content'\n", encoding="utf-8")
    s_u2 = parse_stall_probe_stdout(
        subprocess.run(
            ["/bin/sh", "-c", build_stall_probe_command(str(repo))],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert s_u1 is not None and s_u2 is not None
    assert s_u1["workspace_digest"] != s_u2["workspace_digest"]

    # Committing restores clean tree, yet head_sha & workspace_digest advance.
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "agent commit"], cwd=repo, check=True, capture_output=True
    )
    s_clean_commit = parse_stall_probe_stdout(
        subprocess.run(
            ["/bin/sh", "-c", build_stall_probe_command(str(repo))],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert s_clean_commit is not None
    assert s_clean_commit["workspace_dirty"] is False
    assert s_clean_commit["head_sha"] != base_sha
    mon_commit = StallMonitor(
        StallDetectionConfig(check_interval_sec=600.0, idle_threshold_sec=600.0),
        start_time=0.0,
        baseline=StallProbeSnapshot(
            workspace_digest="",
            workspace_dirty=False,
            output_bytes=0,
            db_event_count=0,
            head_sha=base_sha,
        ),
    )
    dec_commit = mon_commit.observe(
        StallProbeSnapshot(
            workspace_digest=s_clean_commit["workspace_digest"],
            workspace_dirty=False,
            output_bytes=0,
            db_event_count=0,
            head_sha=s_clean_commit["head_sha"],
        ),
        now=600.0,
    )
    assert dec_commit.stalled is False

    # P1-3: Olympus DB probe uses real events schema (PRIMARY KEY (run_id, event_seq), no id col)
    # and reads only newly inserted rows after db_offset.
    db_file = tmp_path / "olympus.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE events ("
        "run_id TEXT NOT NULL, event_seq INTEGER NOT NULL, event_id TEXT NOT NULL UNIQUE, "
        "stage TEXT NOT NULL, event_type TEXT NOT NULL, actor TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, state_revision INTEGER NOT NULL, created_at TEXT NOT NULL, "
        "PRIMARY KEY (run_id, event_seq))"
    )
    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "r1",
            1,
            "e1",
            "orchestrate",
            "node.failed",
            "worker",
            '{"error":"RateLimitError: 429"}',
            1,
            "2026-12-05T00:00:00Z",
        ),
    )
    conn.commit()
    db_p1 = parse_stall_probe_stdout(
        subprocess.run(
            [
                "/bin/sh",
                "-c",
                build_stall_probe_command(str(repo), db_path=str(db_file), db_offset=0),
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert db_p1 is not None
    assert db_p1["db_event_count"] == 1
    assert db_p1["db_cursor"] == 1
    assert "RateLimitError: 429" in db_p1["db_error_tail"]

    conn.execute(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "r1",
            2,
            "e2",
            "orchestrate",
            "node.completed",
            "worker",
            '{"status":"ok"}',
            2,
            "2026-12-05T00:05:00Z",
        ),
    )
    conn.commit()
    conn.close()
    db_p2 = parse_stall_probe_stdout(
        subprocess.run(
            [
                "/bin/sh",
                "-c",
                build_stall_probe_command(
                    str(repo), db_path=str(db_file), db_offset=db_p1["db_cursor"]
                ),
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert db_p2 is not None
    assert db_p2["db_event_count"] == 2
    assert db_p2["db_cursor"] == 2
    assert "RateLimitError" not in db_p2["db_error_tail"]
    assert "node.completed" in db_p2["db_error_tail"]

    # P1-4: Pi recovery after prior error reads strictly delta bytes and refreshes idle timer.
    events_file = tmp_path / "pi-events.jsonl"
    err_evt = json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "HTTP 429 transient",
            },
        }
    )
    events_file.write_text(err_evt + "\n", encoding="utf-8")
    ev_p1 = parse_stall_probe_stdout(
        subprocess.run(
            [
                "/bin/sh",
                "-c",
                build_stall_probe_command(
                    str(repo), events_path=str(events_file), events_offset=0
                ),
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert ev_p1 is not None
    sig1, sample1 = extract_error_signature(ev_p1["events_tail"])
    assert sig1

    ok_evt = json.dumps(
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "content": [{"type": "text", "text": "Recovered and running tests."}],
            },
        }
    )
    with events_file.open("a", encoding="utf-8") as fh:
        fh.write(ok_evt + "\n")
    ev_p2 = parse_stall_probe_stdout(
        subprocess.run(
            [
                "/bin/sh",
                "-c",
                build_stall_probe_command(
                    str(repo),
                    events_path=str(events_file),
                    events_offset=ev_p1["events_bytes"],
                ),
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert ev_p2 is not None
    sig2, sample2 = extract_error_signature(ev_p2["events_tail"])
    assert sig2 == ""

    mon_pi = StallMonitor(
        StallDetectionConfig(check_interval_sec=600.0, idle_threshold_sec=600.0),
        start_time=0.0,
        baseline=StallProbeSnapshot("", False, 0, 0, head_sha=s_clean_commit["head_sha"]),
    )
    d_err = mon_pi.observe(
        StallProbeSnapshot(
            ev_p1["workspace_digest"],
            False,
            ev_p1["events_bytes"],
            0,
            sig1,
            sample1,
            head_sha=ev_p1["head_sha"],
        ),
        now=600.0,
    )
    d_rec = mon_pi.observe(
        StallProbeSnapshot(
            ev_p2["workspace_digest"],
            False,
            ev_p2["events_bytes"],
            0,
            sig2,
            sample2,
            head_sha=ev_p2["head_sha"],
        ),
        now=1200.0,
    )
    assert d_err.stalled is False
    assert d_rec.stalled is False
    assert d_rec.idle_sec == 0.0

    # P1-5: IPv6-only loopback gateway (::1) is relayed over UDS without rewriting to 127.0.0.1.
    ipv6_supported = socket.has_ipv6
    if ipv6_supported:
        async def _exercise_ipv6_relay() -> None:
            async def _echo6(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
                data = await r.read(1024)
                w.write(b"GW6:" + data)
                await w.drain()
                w.close()
                await w.wait_closed()

            try:
                srv6 = await asyncio.start_server(_echo6, "::1", 0)
            except OSError:
                return
            port6 = int(srv6.sockets[0].getsockname()[1])
            try:
                async with LocalGatewayRelay([LocalGatewayTarget("::1", port6)]) as relay:
                    r, w = await asyncio.open_unix_connection(str(relay.socket_path_for(port6)))
                    w.write(b"ping6")
                    await w.drain()
                    if w.can_write_eof():
                        w.write_eof()
                    reply = await r.read(1024)
                    w.close()
                    await w.wait_closed()
                    assert reply == b"GW6:ping6"
            finally:
                srv6.close()
                await srv6.wait_closed()

        asyncio.run(_exercise_ipv6_relay())


def test_patch_capture_and_stall_probe_survive_stripped_submodule_and_restore_git_for_verifier(
    tmp_path: Path,
) -> None:
    """Issue #277: patch capture + stall probe ignore missing submodule gitdirs, and run_trial
    backs up .git on host before sanitization and restores it before /tests/test.sh."""
    import shutil

    # 1. Real git repo with a broken/stripped submodule gitdir pointer (openlibrary post-strip).
    sub_src = tmp_path / "sub_src"
    sub_src.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=sub_src, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=sub_src, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=sub_src, check=True)
    (sub_src / "lib.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "lib.py"], cwd=sub_src, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "sub init"], cwd=sub_src, check=True)

    repo = tmp_path / "repo_with_sub"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("val = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "-q",
            str(sub_src),
            "vendor/sub",
        ],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "commit", "-q", "-m", "base with submodule"], cwd=repo, check=True)
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    # Simulate anti-leakage sanitize removing .git/modules while leaving vendor/sub/.git pointer.
    shutil.rmtree(repo / ".git" / "modules")
    (repo / "app.py").write_text("val = 2\n", encoding="utf-8")

    cap_proc = subprocess.run(
        ["/bin/sh", "-c", build_patch_capture_command(str(repo), base_sha)],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cap_proc.returncode == 0, cap_proc.stderr
    patch_text, patch_status = parse_patch_capture_stdout(cap_proc.stdout)
    assert patch_status == "ok"
    assert "val = 2" in patch_text

    probe_proc = subprocess.run(
        ["/bin/sh", "-c", build_stall_probe_command(str(repo))],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    probe_data = parse_stall_probe_stdout(probe_proc.stdout)
    assert probe_data is not None
    assert probe_data["workspace_dirty"] is True

    # 2. Verify host-side .git backup before sanitize and restore before /tests/test.sh.
    tasks_root = tmp_path / "tasks"
    _make_task(tasks_root, "t_restore")
    source_root = _make_source_checkout(tmp_path)

    events_order: list[str] = []
    backup_paths: list[Path] = []
    base_runner = _FakeDockerRunner(
        envelope_by_workflow={"pstack_bugfix": {"run_id": "r1", "status": "completed"}},
        reward_by_workflow={"pstack_bugfix": "1"},
    )

    def _recording_runner(
        argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        sub = argv[1] if len(argv) > 1 else ""
        if sub == "cp":
            src_arg, dst_arg = argv[2], argv[3]
            if src_arg.endswith("/.git"):
                events_order.append("backup_git_to_host")
                bp = Path(dst_arg)
                bp.mkdir(parents=True, exist_ok=True)
                backup_paths.append(bp.parent)
                return subprocess.CompletedProcess(argv, 0, "", "")
            if dst_arg.endswith("/.git"):
                events_order.append("restore_git_to_container")
                return subprocess.CompletedProcess(argv, 0, "", "")
        elif sub == "exec":
            cmd = argv[-1]
            if "# OLYMPUS_GIT_SANITIZE" in cmd:
                events_order.append("sanitize_git")
            elif "reset --mixed" in cmd and "core.bare false" in cmd:
                events_order.append("reset_git_index")
            elif "bash /tests/test.sh" in cmd:
                events_order.append("run_verifier")
        return base_runner(argv, **kwargs)

    evaluator = DockerWorkflowEvaluator(
        EvalRunOptions(
            output_dir=tmp_path / "out",
            source_root=source_root,
            network="host",
            strip_git_history=True,
            stall_check_interval_sec=0,
        ),
        cli=DockerCli(runner=_recording_runner),
    )
    res = asyncio.run(
        evaluator.run_trial(
            DockerBenchmarkTask.from_dir(tasks_root / "t_restore"),
            WorkflowArmSpec(label="pstack_bugfix", workflow="pstack_bugfix"),
        )
    )
    assert res.resolved is True
    assert events_order == [
        "backup_git_to_host",
        "sanitize_git",
        "restore_git_to_container",
        "reset_git_index",
        "run_verifier",
    ]
    assert backup_paths and all(not bp.exists() for bp in backup_paths)
