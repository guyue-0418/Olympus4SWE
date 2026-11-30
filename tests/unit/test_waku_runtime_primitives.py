"""Unit tests for Waku runtime primitives: hooks, receipts, and manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from olympus.core.contracts import (
    AcceptanceCheck,
    CheckKind,
    ReviewVerdict,
    TaskNode,
    TaskStatus,
)
from olympus.harness.hooks import default_write_scope_hook
from olympus.harness.receipt import RECEIPT_KEYS, build_turn_receipt
from olympus.stages.orchestrate import _write_manifest_md


def test_default_write_scope_hook_matches_globs_and_denies_empty_scope(tmp_path: Path) -> None:
    hook = default_write_scope_hook(["src/waitlist/*", "docs/"], workspace_root=tmp_path)

    assert hook("read_file", {"path": str(tmp_path / "anything.txt")}) == (True, "")
    assert hook("glob_files", {"pattern": "**/*.py"}) == (True, "")
    assert hook("grep_files", {"pattern": "class"}) == (True, "")
    assert hook("run_bash", {"command": "ls"}) == (True, "")
    assert hook("write_file", {"path": str(tmp_path / "src/waitlist/a.py")}) == (True, "")
    # Relative paths are normalized by stripping the leading ./
    assert hook("edit_file", {"path": "./src/waitlist/a.py"}) == (True, "")
    # "docs/" is normalized to "docs/*"
    assert hook("write_file", {"path": str(tmp_path / "docs/readme.md")}) == (True, "")

    allowed, reason = hook("write_file", {"path": str(tmp_path / "src/other.py")})
    assert allowed is False
    assert "outside authorized write_scope" in reason

    # Absolute paths escaping the workspace stay rejected
    assert hook("write_file", {"path": "/etc/passwd"})[0] is False

    exact = default_write_scope_hook(["src/waitlist/waitlist.py"], workspace_root=tmp_path)
    assert exact("write_file", {"path": "src/waitlist/waitlist.py"}) == (True, "")
    assert exact("write_file", {"path": "src/waitlist/other.py"})[0] is False

    empty = default_write_scope_hook([], workspace_root=tmp_path)
    assert empty("read_file", {"path": str(tmp_path)}) == (True, "")
    assert empty("write_file", {"path": str(tmp_path / "x.py")}) == (
        False,
        "No write_scope authorized for this worker.",
    )


def test_build_turn_receipt_aggregates_sanitizes_and_collapses() -> None:
    events: list[dict[str, Any]] = [
        {"kind": "llm", "input_tokens": 5700, "output_tokens": 120},
        {"kind": "step_start", "step": 1},
        {"kind": "tool_end", "tool": "read_file", "is_error": False, "duration_ms": 3},
        {"kind": "tool_end", "tool": "read_file", "is_error": True, "duration_ms": 4},
        {"kind": "pre_tool_blocked", "tool": "bad tool name!!", "reason": "nope"},
        {"kind": "tool_end", "tool": "run_bash", "duration_ms": 9},
        {"kind": "tool_end", "tool": "run_bash", "duration_ms": 10},
        {"kind": "tool_end", "tool": "read_file", "output": "SECRET_TOOL_OUTPUT"},
        {"kind": "llm", "calls": 2, "input_tokens": 300, "output_tokens": 30},
    ]

    receipt = build_turn_receipt(
        turn_id="turn-abc",
        actor="hephaestus:T1",
        task_id="T1",
        events=events,
        diff_lines=(12, 3),
        checks_passed=2,
        checks_total=3,
    )

    assert tuple(receipt) == RECEIPT_KEYS
    assert receipt["llm"] == {
        "calls": 3,
        "input_tokens": 6000,
        "output_tokens": 150,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 6150,
    }
    assert receipt["tools"][2] == {"tool": "unknown", "status": "denied", "duration_ms": 0}
    assert receipt["artifacts"] == {
        "diff_added": 12,
        "diff_removed": 3,
        "checks_passed": 2,
        "checks_total": 3,
    }
    assert receipt["one_line"] == (
        "hephaestus:T1 · 3 calls · 6.0k in / 150 out"
        " | read_file ×2 · unknown · run_bash ×2 · read_file | diff +12/-3"
    )
    assert "SECRET_TOOL_OUTPUT" not in json.dumps(receipt)


def test_build_turn_receipt_formats_token_thresholds_publicly() -> None:
    def one_line(input_tokens: int, output_tokens: int) -> str:
        return build_turn_receipt(
            turn_id="turn-k",
            actor="align:proposer",
            events=[
                {"kind": "llm", "input_tokens": input_tokens, "output_tokens": output_tokens}
            ],
        )["one_line"]

    assert one_line(0, 999) == "align:proposer · 1 calls · 0 in / 999 out"
    assert one_line(2000, 5700) == "align:proposer · 1 calls · 2.0k in / 5.7k out"


def test_write_manifest_md_captures_outcome_and_diff(tmp_path: Path) -> None:
    task = TaskNode(
        task_id="T1",
        title="Implement waitlist",
        objective="Add waitlist.py with a bounded queue",
        write_scope=["waitlist.py"],
        acceptance_checks=[
            AcceptanceCheck(
                id="C1",
                kind=CheckKind.COMMAND,
                description="Run tests",
                command="python3 -c 'pass'",
            )
        ],
        status=TaskStatus.VERIFYING,
        attempt=2,
        review_cycle=1,
    )
    checks = [
        AcceptanceCheck(
            id="C1",
            kind=CheckKind.COMMAND,
            description="Run tests",
            command="python3 -c 'pass'",
            passed=False,
        )
    ]
    verdict = ReviewVerdict(
        task_id="T1",
        attempt=2,
        passed=False,
        summary="Missing overflow guard",
    )
    receipt = build_turn_receipt(
        turn_id="turn-abc",
        actor="hephaestus:T1",
        task_id="T1",
        events=[{"kind": "llm", "input_tokens": 1000, "output_tokens": 50}],
    )
    diff_text = (
        "--- /dev/null\n"
        "+++ b/waitlist.py\n"
        "import queue\n"
        "QUEUE = queue.Queue\n"
    )
    art_dir = tmp_path / "attempt-2"
    art_dir.mkdir()

    manifest_path = _write_manifest_md(
        art_dir=art_dir,
        task=task,
        diff_text=diff_text,
        checks=checks,
        verdict=verdict,
        receipt=receipt,
    )

    assert manifest_path == art_dir / "MANIFEST.md"
    text = manifest_path.read_text(encoding="utf-8")
    assert "# MANIFEST — T1 (attempt 2)" in text
    assert "Outcome: rejected" in text
    assert "Checks: 0/1 passed" in text
    assert "Diff: +2/-0 lines" in text
    assert "Missing overflow guard" in text
    assert "hephaestus:T1 · 1 calls · 1.0k in / 50 out" in text
    assert "C1 (command): not passed — Run tests" in text
