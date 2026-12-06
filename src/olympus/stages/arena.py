"""Cohesive Arena stage implementing the ``arena_race`` composite primitive.

Primitive:
- ``arena_race`` (Athena + Hephaestus): synthesize/validate an ``ArenaRubric``
  (3-6 criteria), spawn ``N >= 2`` isolated git worktrees from ``base_ref``,
  execute candidate builds concurrently across configured ``role_drivers`` with
  ``DiffGate`` + ``clean_ephemeral_artifacts`` + safe verification, run an
  independent cold-start Judge (``role: arena_judge``) to produce ``ArenaVerdict``,
  promote the winner's diff into the run's craft sandbox, optionally apply scoped
  ``graft_items`` verified by ``DiffGate``, and guarantee cleanup of all temporary
  candidate worktrees in ``finally:`` on both success and failure.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import fnmatch
import glob
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from olympus.core.contracts import (
    ArchitectSketch,
    ArenaCandidateResult,
    ArenaGraftItem,
    ArenaRubric,
    ArenaRubricCriterion,
    ArenaVerdict,
    BudgetLedger,
    BudgetPolicy,
    CandidateShape,
    EvidenceBrief,
)
from olympus.core.store import RunStore
from olympus.harness.diff_gate import run_diff_gate
from olympus.harness.driver import (
    ActiveTurnHandle,
    AgentDriver,
    DriverRegistry,
    DriverTurnRequest,
    ExecutionDriversConfig,
    TurnOutcome,
    default_driver_factories,
    resolve_driver_spec,
)
from olympus.harness.parsing import TurnCancelledError, parse_model_json, strip_schema_meta_keys
from olympus.harness.structured import (
    StructuredTurnError,
    _is_non_retryable_stop_reason,
    _settle_turn_usage,
    _validation_prompt,
)
from olympus.harness.worktree import (
    SandboxBaseline,
    SandboxHandle,
    _safe_label,
    capture_sandbox_diff,
    clean_ephemeral_artifacts,
    collect_sandbox_changes,
    create_sandbox,
    is_git_repo,
    remove_sandbox,
    save_sandbox_baseline,
    snapshot_sandbox_state,
)
from olympus.providers.base import LLMProvider
from olympus.stages.common import default_artifacts_root, format_workspace_inventory
from olympus.stages.craft import (
    CraftPause,
    CraftStage,
    _compose_system_prompt,
    _parse_sandboxed_repro_argv,
    _run_argv_command,
    _run_sandbox_command,
    _SandboxIsolationUnavailableError,
    _trim_output,
    _validate_substantive_command,
)
from olympus.tools.aci import WorkspacePolicy, WorkspaceToolkit

_MAX_CANDIDATE_DIFF_CHARS = 40_000
_MAX_GRAFT_DIFF_CHARS = 24_000
_RUBRIC_MAX_STEPS_WITHOUT_EVIDENCE = 4
_RUBRIC_MAX_STEPS_WITH_EVIDENCE = 2
_VERIFICATION_FLAG_VALUE_ARGS = frozenset(
    {
        "-k",
        "-m",
        "-o",
        "-p",
        "-c",
        "-W",
        "-n",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--maxfail",
        "--junitxml",
        "--override-ini",
        "--log-level",
    }
)
_UNITTEST_DISCOVER_FLAG_VALUE_ARGS = frozenset(
    {
        "-s",
        "-t",
        "-p",
        "--start-directory",
        "--top-level-directory",
        "--pattern",
    }
)

_DEFAULT_STRATEGY_HINTS: tuple[str, ...] = (
    "Direct spec-faithful implementation: match every documented public interface, "
    "parameter default, return type, warning/exception contract, and codebase convention "
    "cleanly and minimally; write and run targeted verification checks covering every "
    "documented API behavior before cleaning up temporary scratch scripts.",
    "Edge-case & adversarial self-test hardening: independently analyze tricky corner cases "
    "(empty/missing/NaN/nested inputs, warning messages, reproducibility, backwards "
    "compatibility, and multi-module interactions), implement defensively around every "
    "documented invariant, and run comprehensive verification checks before cleaning up "
    "temporary scratch scripts.",
    "Clean structural decomposition: prioritize crisp module boundaries, clear "
    "invariants, readability, and long-term maintainability with thorough verification.",
    "Performance & ergonomics focus: prioritize low overhead, clean ergonomics, "
    "and cohesive data flow.",
)


def _strategy_hint_for_index(idx: int) -> str:
    return _DEFAULT_STRATEGY_HINTS[(idx - 1) % len(_DEFAULT_STRATEGY_HINTS)]


def _normalize_max_steps(max_steps: int | None) -> int | None:
    """Normalize an optional step budget; ``None`` or ``<= 0`` is uncapped."""
    if max_steps is None or max_steps <= 0:
        return None
    return int(max_steps)


def _format_constraints_block(constraints: Sequence[str]) -> str:
    cleaned = [item.strip() for item in constraints if item.strip()]
    if not cleaned:
        return ""
    return "\nConstraints:\n- " + "\n- ".join(cleaned)


def _worktree_boundary_instruction(worktree_path: Path, host_root: Path) -> str:
    return (
        f" Active isolated git worktree: `{worktree_path}`. Perform ALL file edits "
        "and test commands inside this worktree; NEVER modify files under the host checkout "
        f"`{host_root}` directly even if the task description mentions its path."
    )


def _remap_host_workspace_paths(text: str, host_root: Path, target_root: Path) -> str:
    """Rewrite literal host workspace path references to the isolated worktree root."""
    if not text:
        return text
    resolved_host = host_root.resolve()
    resolved_target = target_root.resolve()
    if resolved_host == resolved_target:
        return text
    target_str = str(target_root).rstrip("/\\") or str(target_root)
    target_prefixes: list[str] = []
    for root in (target_root, resolved_target):
        raw = str(root).rstrip("/\\")
        if raw and raw not in ("/", "\\") and raw not in target_prefixes:
            target_prefixes.append(raw)
    candidates: list[str] = []
    for root in (host_root, resolved_host):
        raw = str(root).rstrip("/\\")
        if raw and raw not in ("/", "\\") and raw not in candidates:
            candidates.append(raw)
    if not candidates:
        return text
    target_set = set(target_prefixes)
    all_prefixes = sorted(
        dict.fromkeys([*target_prefixes, *candidates]),
        key=len,
        reverse=True,
    )
    pattern = re.compile(
        r"(?<![A-Za-z0-9_.\-/\\])("
        + "|".join(re.escape(item) for item in all_prefixes)
        + r")(?=(?:[/\\]|[^A-Za-z0-9_.\-]|$))"
    )
    return pattern.sub(
        lambda match: match.group(0) if match.group(1) in target_set else target_str,
        text,
    )


def _blind_presentation_order(
    candidates: Sequence[ArenaCandidateResult],
    *,
    run_id: str,
    rubric_hash: str,
) -> list[ArenaCandidateResult]:
    """Deterministically permute candidate order per run/rubric to reduce position bias."""
    return sorted(
        candidates,
        key=lambda cand: hashlib.sha256(
            f"{run_id}:{rubric_hash}:{cand.candidate_id}".encode()
        ).hexdigest(),
    )


def _has_substantive_diff(diff_text: str) -> bool:
    """Return True when ``diff_text`` contains a real patch (not empty or worktree sentinel)."""
    stripped = diff_text.strip()
    return bool(stripped) and stripped != "(no changes)"


def _detect_identical_eligible_diffs(
    eligible_ids: Sequence[str],
    candidate_diffs: Mapping[str, str],
) -> bool:
    """Return True when >=2 eligible candidates converged on the exact same non-empty diff."""
    if len(eligible_ids) < 2:
        return False
    normalized = [candidate_diffs.get(cid, "").strip() for cid in eligible_ids]
    return all(_has_substantive_diff(item) for item in normalized) and len(set(normalized)) == 1


def _effective_promoted_write_scope(
    base_scope: Sequence[str],
    changed_paths: Sequence[str],
    *,
    strict_scope: bool,
) -> list[str]:
    """Expand promoted sketch scope with literal DiffGate-approved paths when strict_scope=False."""
    if strict_scope:
        return list(base_scope)
    escaped_paths = [glob.escape(path) for path in changed_paths]
    return list(dict.fromkeys([*base_scope, *escaped_paths]))


class _RaceHandleGroup:
    """Thread-safe ActiveTurnHandle tracker that cleanly cancels sibling candidates on abort."""

    def __init__(
        self,
        upstream: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> None:
        self._upstream = upstream
        self._lock = threading.Lock()
        self._active: dict[int, ActiveTurnHandle] = {}
        self._abort_reason: str | None = None

    @property
    def aborted(self) -> bool:
        with self._lock:
            return self._abort_reason is not None

    def register(self, handle: ActiveTurnHandle) -> None:
        cancel_reason: str | None = None
        with self._lock:
            if self._abort_reason is not None:
                cancel_reason = self._abort_reason
            else:
                self._active[id(handle)] = handle
        if self._upstream is not None:
            self._upstream(handle)
        if cancel_reason is not None:
            with contextlib.suppress(Exception):
                handle.cancel(reason=cancel_reason)

    def unregister(self, handle: ActiveTurnHandle) -> None:
        with self._lock:
            self._active.pop(id(handle), None)

    def abort(self, reason: str) -> None:
        with self._lock:
            if self._abort_reason is None:
                self._abort_reason = reason
            handles = tuple(self._active.values())
            self._active.clear()
        for handle in handles:
            with contextlib.suppress(Exception):
                handle.cancel(reason=reason)


def _summarize_diff(changed_paths: Sequence[str], diff_text: str) -> str:
    if not changed_paths:
        return "No files changed."
    added = sum(
        1
        for line in diff_text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )
    removed = sum(
        1
        for line in diff_text.splitlines()
        if line.startswith("-") and not line.startswith("---")
    )
    preview = ", ".join(changed_paths[:6])
    suffix = f" (+{len(changed_paths) - 6} more)" if len(changed_paths) > 6 else ""
    return f"{len(changed_paths)} file(s) changed ({preview}{suffix}); +{added}/-{removed} lines."


def _normalize_write_scope(paths: Sequence[str], workspace_root: Path) -> list[str]:
    """Convert any workspace-prefixed absolute paths in write_scope to repo-relative POSIX paths."""
    ws = workspace_root.resolve()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        cleaned = raw.strip()
        if not cleaned:
            continue
        candidate = Path(cleaned)
        if candidate.is_absolute():
            resolved = candidate.resolve(strict=False)
            if resolved == ws:
                cleaned = "."
            elif resolved.is_relative_to(ws):
                cleaned = resolved.relative_to(ws).as_posix()
        else:
            cleaned = cleaned.replace("\\", "/")
            while cleaned.startswith("./") and len(cleaned) > 2:
                cleaned = cleaned[2:]
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def _normalize_verification_command(raw_cmd: str, workspace_root: Path) -> str:
    """Convert workspace-prefixed absolute path arguments in a command to repo-relative POSIX."""
    cleaned = raw_cmd.strip()
    if not cleaned:
        return cleaned
    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        return cleaned
    if not tokens:
        return cleaned
    ws_resolved = workspace_root.resolve()
    ws_raw = workspace_root

    def _relativize_value(val: str) -> tuple[str, bool]:
        path_part, sep, suffix = val.partition("::")
        if not path_part:
            return val, False
        cand = Path(path_part)
        if not cand.is_absolute():
            return val, False
        for base in (ws_resolved, ws_raw):
            resolved_cand = cand.resolve(strict=False)
            resolved_base = base.resolve(strict=False)
            if resolved_cand == resolved_base:
                return f".{sep}{suffix}" if sep else ".", True
            if resolved_cand.is_relative_to(resolved_base):
                rel = resolved_cand.relative_to(resolved_base).as_posix()
                return f"{rel}{sep}{suffix}" if sep else rel, True
        return val, False

    changed = False
    new_tokens: list[str] = []
    for idx, tok in enumerate(tokens):
        if idx == 0:
            new_tokens.append(tok)
            continue
        if tok.startswith("-") and "=" in tok:
            flag, eq, val = tok.partition("=")
            rel_val, did_change = _relativize_value(val)
            if did_change:
                changed = True
                new_tokens.append(f"{flag}{eq}{rel_val}")
            else:
                new_tokens.append(tok)
            continue
        rel_tok, did_change = _relativize_value(tok)
        if did_change:
            changed = True
            new_tokens.append(rel_tok)
        else:
            new_tokens.append(tok)
    return shlex.join(new_tokens) if changed else cleaned


def _missing_verification_targets(
    argv: Sequence[str],
    *,
    workspace_root: Path,
    write_scope: Sequence[str],
) -> list[str]:
    """Return explicit repo-relative .py test targets in ``argv`` absent from disk & write_scope."""
    normalized_scope = _normalize_write_scope(write_scope, workspace_root)

    def _in_write_scope(rel_path: str) -> bool:
        for entry in normalized_scope:
            cleaned = entry.rstrip("/")
            if not cleaned or cleaned == ".":
                return True
            if rel_path == cleaned or rel_path.startswith(f"{cleaned}/"):
                return True
            if fnmatch.fnmatchcase(rel_path, entry):
                return True
        return False

    is_unittest_discover = "unittest" in argv[:3] and "discover" in argv[:4]
    flag_value_args = (
        _VERIFICATION_FLAG_VALUE_ARGS | _UNITTEST_DISCOVER_FLAG_VALUE_ARGS
        if is_unittest_discover
        else _VERIFICATION_FLAG_VALUE_ARGS
    )
    missing: list[str] = []
    skip_next = False
    for tok in argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in flag_value_args:
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        file_part = tok.split("::", 1)[0].replace("\\", "/")
        while file_part.startswith("./") and len(file_part) > 2:
            file_part = file_part[2:]
        if not file_part.endswith(".py"):
            continue
        if _in_write_scope(file_part):
            continue
        target = workspace_root / file_part
        if not target.exists():
            missing.append(file_part)
    return missing


def _discover_existing_test_paths(
    toolkit: WorkspaceToolkit,
    *,
    scope_paths: Sequence[str] = (),
    evidence: EvidenceBrief | None = None,
    max_files: int = 20,
) -> list[str]:
    """Deterministically sample existing repository test files for rubric grounding."""
    all_files, _ = toolkit.list_relative_files(max_files=5000)
    test_files: list[str] = []
    for rel in all_files:
        norm = rel.replace("\\", "/")
        parts = norm.split("/")
        name = parts[-1]
        if not name.endswith(".py"):
            continue
        if name.startswith("test_") or name.endswith("_test.py"):
            test_files.append(norm)
    if not test_files:
        return []
    hint_tokens: set[str] = set()
    raw_hints: list[str] = list(scope_paths)
    if evidence is not None:
        raw_hints.extend(evidence.candidate_files)
    for item in raw_hints:
        for seg in re.split(r"[/\\._-]+", item.lower()):
            if len(seg) >= 3 and seg not in {"test", "tests", "src", "py"}:
                hint_tokens.add(seg)

    def _score(path: str) -> tuple[int, int, str]:
        lower = path.lower()
        overlap = sum(1 for tok in hint_tokens if tok in lower)
        return (-overlap, path.count("/"), path)

    test_files.sort(key=_score)
    return test_files[:max_files]


def _extract_python_test_runner(raw_cmd: str) -> list[str] | None:
    """Extract a clean allowlisted Python test runner prefix without target-specific flags."""
    try:
        tokens = shlex.split(raw_cmd)
    except ValueError:
        return None
    if not tokens:
        return None
    bin_name = Path(tokens[0]).name.lower()
    if bin_name == "pytest":
        return [tokens[0], "-q"]
    if bin_name == "uv" and len(tokens) >= 3 and tokens[1] == "run":
        idx = 2
        while idx < len(tokens) and tokens[idx] in {
            "--no-sync",
            "--frozen",
            "--offline",
            "--quiet",
        }:
            idx += 1
        if idx < len(tokens) and Path(tokens[idx]).name.lower() == "pytest":
            return [*tokens[: idx + 1], "-q"]
        return None
    if (
        re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", bin_name)
        and len(tokens) >= 3
        and tokens[1] == "-m"
    ):
        mod = tokens[2].lower()
        if mod == "pytest":
            return [tokens[0], "-m", "pytest", "-q"]
        if mod == "unittest":
            return [tokens[0], "-m", "unittest"]
    return None


def _test_file_uses_unittest(path: Path) -> bool:
    """Return True when ``path`` appears to contain unittest.TestCase tests."""
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            head = handle.read(16_384)
    except OSError:
        return False
    return bool(re.search(r"\bTestCase\b|\bimport\s+unittest\b|\bfrom\s+unittest\b", head))


def _is_unittest_prefix(prefix: Sequence[str]) -> bool:
    return len(prefix) >= 3 and prefix[1] == "-m" and prefix[2].lower() == "unittest"


def _build_existing_test_command(
    test_path: str,
    *,
    workspace_root: Path,
    preferred_commands: Sequence[str] = (),
) -> str | None:
    """Build an allowlisted runner command compatible with an existing repo-relative test file."""
    uses_unittest = _test_file_uses_unittest(workspace_root / test_path)
    preferred_pytest: list[list[str]] = []
    preferred_unittest: list[list[str]] = []
    for raw_cmd in preferred_commands:
        extracted = _extract_python_test_runner(raw_cmd)
        if extracted is None:
            continue
        if _is_unittest_prefix(extracted):
            preferred_unittest.append(extracted)
        else:
            preferred_pytest.append(extracted)

    pytest_defaults: list[list[str]] = [["pytest", "-q"]]
    if importlib.util.find_spec("pytest") is not None:
        pytest_defaults.append([sys.executable, "-m", "pytest", "-q"])
    unittest_defaults: list[list[str]] = [[sys.executable, "-m", "unittest"]]

    if uses_unittest:
        raw_preferred = [
            extracted
            for raw_cmd in preferred_commands
            if (extracted := _extract_python_test_runner(raw_cmd)) is not None
        ]
        ordered_candidates = [*raw_preferred, *pytest_defaults, *unittest_defaults]
    else:
        ordered_candidates = [
            *preferred_pytest,
            *pytest_defaults,
            *preferred_unittest,
            *unittest_defaults,
        ]

    prefixes: list[list[str]] = []
    seen_prefixes: set[tuple[str, ...]] = set()
    for candidate_prefix in ordered_candidates:
        key = tuple(candidate_prefix)
        if key not in seen_prefixes:
            seen_prefixes.add(key)
            prefixes.append(candidate_prefix)

    unresolved_fallback: str | None = None
    for prefix in prefixes:
        cmd = shlex.join([*prefix, test_path])
        if _validate_substantive_command(cmd) is not None:
            continue
        argv, argv_issue = _parse_sandboxed_repro_argv(
            cmd,
            host_root=workspace_root,
            sandbox_root=workspace_root,
        )
        if argv_issue is not None or argv is None:
            continue
        if _missing_verification_targets(argv, workspace_root=workspace_root, write_scope=()):
            continue
        if "/" in argv[0] or "\\" in argv[0]:
            return cmd
        if unresolved_fallback is None:
            unresolved_fallback = cmd
    return unresolved_fallback


def _filter_allowed_verification_plan(
    commands: Sequence[str],
    *,
    workspace_root: Path,
    write_scope: Sequence[str] | None = None,
) -> list[str]:
    """Normalize and keep sandbox-allowed test/check runner commands when >=1 valid exists.

    If zero commands pass the sandboxed runner allowlist (and optional existing-target check),
    return the normalized list so downstream verification still fails closed.
    """
    normalized_all: list[str] = []
    valid: list[str] = []
    seen: set[str] = set()
    for raw in commands:
        cleaned = _normalize_verification_command(raw, workspace_root)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        normalized_all.append(cleaned)
        if _validate_substantive_command(cleaned) is not None:
            continue
        argv, issue = _parse_sandboxed_repro_argv(
            cleaned,
            host_root=workspace_root,
            sandbox_root=workspace_root,
        )
        if issue is not None or argv is None:
            continue
        if write_scope is not None and _missing_verification_targets(
            argv, workspace_root=workspace_root, write_scope=write_scope
        ):
            continue
        valid.append(cleaned)
    return valid if valid else normalized_all


def _is_cancelled_stop_reason(stop_reason: str) -> bool:
    normalized = stop_reason.strip().lower()
    return any(token in normalized for token in ("cancel", "interrupt", "abort"))


_FATAL_VERIFICATION_OUTPUT_RE = re.compile(
    r"(?:^|\n)\s*(?:SyntaxError|IndentationError|TabError)(?:\s*:|\s*$)"
    r"|Failed to import test module:"
    r"|unittest\.loader\._FailedTest"
    r"|ERROR collecting "
)
_UNITTEST_LOADER_IMPORT_ERR_RE = re.compile(
    r"unittest[\\/](?:main|loader)\.py.*?(?:ImportError|ModuleNotFoundError)\s*:",
    re.DOTALL,
)


@dataclass(frozen=True)
class _CommandOutcome:
    command: str
    exit_code: int | None
    fatal: bool


def _is_fatal_verification_exit_code(code: int | None) -> bool:
    """Return True for syntax/collection/usage/crash/timeout/rejection verification codes."""
    return code is None or code < 0 or code in (2, 3, 4, 126, 127)


def _is_fatal_command_outcome(code: int | None, output: str) -> bool:
    """Return True when a command failed with a fatal exit code or syntax/import load crash."""
    if code == 0:
        return False
    if _is_fatal_verification_exit_code(code):
        return True
    if _FATAL_VERIFICATION_OUTPUT_RE.search(output):
        return True
    return bool(
        "Ran " not in output and _UNITTEST_LOADER_IMPORT_ERR_RE.search(output)
    )


def _degraded_graft_regressed(
    winner_outcomes: Sequence[_CommandOutcome],
    graft_outcomes: Sequence[_CommandOutcome],
) -> str | None:
    """Return a regression reason if any rubric command regressed under degraded verification."""
    if len(winner_outcomes) != len(graft_outcomes):
        return (
            "verification command count mismatch "
            f"(winner={len(winner_outcomes)}, graft={len(graft_outcomes)})"
        )
    for w_out, g_out in zip(winner_outcomes, graft_outcomes, strict=True):
        if w_out.exit_code == 0 and g_out.exit_code != 0:
            return (
                f"command `{g_out.command}` regressed from pass (exit=0) "
                f"to failure (exit={g_out.exit_code})"
            )
        if not w_out.fatal and g_out.fatal:
            return (
                f"command `{g_out.command}` introduced fatal error "
                f"(winner exit={w_out.exit_code}, graft exit={g_out.exit_code})"
            )
    return None


def _validate_bare_criteria_items(items: Sequence[Any]) -> list[ArenaRubricCriterion] | None:
    """Validate a bare list of ArenaRubricCriterion dicts, deduplicating and capping to 3..6."""
    if len(items) < 3:
        return None
    deduped: list[ArenaRubricCriterion] = []
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return None
        try:
            criterion = ArenaRubricCriterion.model_validate(strip_schema_meta_keys(item))
        except ValidationError:
            return None
        if criterion.criterion_id not in seen_ids:
            seen_ids.add(criterion.criterion_id)
            deduped.append(criterion)
    if len(deduped) < 3:
        return None
    return deduped[:6]


def _extract_bare_rubric_criteria(raw_content: str) -> list[ArenaRubricCriterion] | None:
    """Extract a top-level bare JSON array of valid ArenaRubricCriterion objects from model text."""
    decoder = json.JSONDecoder()
    array_candidates: list[list[Any]] = []
    idx = 0
    length = len(raw_content)
    while idx < length:
        ch = raw_content[idx]
        if ch in ("{", "["):
            try:
                obj, end = decoder.raw_decode(raw_content, idx)
            except json.JSONDecodeError:
                idx += 1
                continue
            if isinstance(obj, list):
                array_candidates.append(obj)
            idx = max(end, idx + 1)
            continue
        idx += 1
    for candidate_list in reversed(array_candidates):
        criteria = _validate_bare_criteria_items(candidate_list)
        if criteria is not None:
            return criteria
    return None


def _is_missing_list_field(mapping: Mapping[str, Any], key: str) -> bool:
    return key not in mapping or mapping[key] is None or mapping[key] == []


def _recover_rubric_from_raw(
    raw_content: str,
    *,
    write_scope: Sequence[str] | None,
    verification_plan: Sequence[str] | None,
) -> tuple[ArenaRubric, bool] | None:
    """Recover an ArenaRubric from a bare criteria array or partial object missing defaults.

    Only missing/empty ``write_scope`` or ``verification_plan`` keys are filled with defaults;
    malformed non-empty values are preserved so Pydantic validation still fails closed.
    Returns ``(rubric, used_fallback_verification_plan)`` when recovery succeeds, else ``None``.
    """
    clean_scope = [item.strip() for item in (write_scope or ()) if item.strip()]
    clean_plan = [item.strip() for item in (verification_plan or ()) if item.strip()]

    bare_criteria = _extract_bare_rubric_criteria(raw_content)
    if bare_criteria is not None:
        if not clean_scope or not clean_plan:
            return None
        return (
            ArenaRubric(
                criteria=bare_criteria,
                write_scope=clean_scope,
                verification_plan=clean_plan,
                summary=(
                    "Recovered ArenaRubric from bare criteria array with deterministic "
                    "scope/verification defaults."
                ),
            ),
            True,
        )

    decoder = json.JSONDecoder()
    dict_candidates: list[dict[str, Any]] = []
    idx = 0
    length = len(raw_content)
    while idx < length:
        ch = raw_content[idx]
        if ch in ("{", "["):
            try:
                obj, end = decoder.raw_decode(raw_content, idx)
            except json.JSONDecodeError:
                idx += 1
                continue
            if isinstance(obj, dict):
                dict_candidates.append(obj)
            idx = max(end, idx + 1)
            continue
        idx += 1

    for raw_dict in reversed(dict_candidates):
        cleaned = strip_schema_meta_keys(raw_dict)
        if not isinstance(cleaned, dict):
            continue
        raw_criteria = cleaned.get("criteria")
        if not isinstance(raw_criteria, list):
            continue
        criteria = _validate_bare_criteria_items(raw_criteria)
        if criteria is None:
            continue
        payload = dict(cleaned)
        payload["criteria"] = [c.model_dump(mode="json") for c in criteria]
        if _is_missing_list_field(payload, "write_scope"):
            if not clean_scope:
                continue
            payload["write_scope"] = clean_scope
        used_fallback_plan = False
        if _is_missing_list_field(payload, "verification_plan"):
            if not clean_plan:
                continue
            payload["verification_plan"] = clean_plan
            used_fallback_plan = True
        try:
            return ArenaRubric.model_validate(payload), used_fallback_plan
        except ValidationError:
            continue
    return None


def _parse_arena_model_json[T: BaseModel](raw_content: str, model_cls: type[T]) -> T:
    """Parse ``model_cls`` from model text, recovering a top-level object after stray arrays."""
    try:
        return parse_model_json(raw_content, model_cls)
    except (json.JSONDecodeError, ValidationError) as primary_exc:
        decoder = json.JSONDecoder()
        candidates: list[str] = []
        idx = 0
        length = len(raw_content)
        while idx < length:
            ch = raw_content[idx]
            if ch in ("{", "["):
                try:
                    obj, end = decoder.raw_decode(raw_content, idx)
                except json.JSONDecodeError:
                    idx += 1
                    continue
                if isinstance(obj, dict):
                    candidates.append(raw_content[idx:end])
                idx = max(end, idx + 1)
                continue
            idx += 1
        for candidate_json in reversed(candidates):
            try:
                return parse_model_json(candidate_json, model_cls)
            except (json.JSONDecodeError, ValidationError):
                continue
        raise primary_exc


def _planned_sandbox_handle(
    repo_root: Path,
    *,
    label: str,
    sandbox_root: Path | None,
    is_git_worktree: bool,
) -> SandboxHandle:
    """Compute the deterministic SandboxHandle before creation so partial failures clean up."""
    root = repo_root.resolve()
    safe_label = _safe_label(label)
    sandbox_dir = (
        sandbox_root.resolve() / safe_label
        if sandbox_root is not None
        else root / ".olympus" / "sandboxes" / safe_label
    )
    return SandboxHandle(
        repo_root=root,
        workspace_path=sandbox_dir,
        base_commit=None,
        is_git_worktree=is_git_worktree,
    )


def _resolve_git_base_commit(repo_root: Path, base_ref: str | None) -> str | None:
    """Lock ``base_ref`` (including default ``HEAD``) to one immutable commit SHA up front.

    Fail closed when an explicit ``base_ref`` is requested on a non-git directory or
    when the target ref cannot be resolved to a commit.
    """
    explicit_ref = base_ref.strip() if base_ref is not None and base_ref.strip() else None
    if not is_git_repo(repo_root):
        if explicit_ref is not None:
            raise ValueError(
                f"Explicit base_ref {explicit_ref!r} cannot be resolved because "
                f"{repo_root} is not a git repository"
            )
        return None
    target_ref = explicit_ref or "HEAD"
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", f"{target_ref}^{{commit}}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if proc.returncode != 0:
        if explicit_ref is None:
            return None
        detail = (proc.stderr or proc.stdout).strip() or f"unknown ref {target_ref!r}"
        raise ValueError(f"Invalid base_ref {target_ref!r}: {detail}")
    return proc.stdout.strip()


def _mirror_sandbox_changes(
    *,
    source_handle: SandboxHandle,
    target_handle: SandboxHandle,
    base_baseline: SandboxBaseline,
    allowed_write_scope: Sequence[str],
    forbidden_globs: Sequence[str],
    node_name: str,
    strict_scope: bool = True,
) -> list[str]:
    """Transactionally mirror ``source_handle`` changes onto ``target_handle`` with rollback.

    Covers edits, additions, deletions, symlinks, and file mode bits across the union of
    paths changed in either ``source_handle`` or ``target_handle`` relative to ``base_baseline``.
    On any ``OSError``, restores every touched file/mode/symlink and removes created dirs.
    """
    source_changed = collect_sandbox_changes(source_handle, base_baseline)
    target_changed = collect_sandbox_changes(target_handle, base_baseline)
    union_paths = sorted(set(source_changed) | set(target_changed))
    policy = WorkspacePolicy(
        allowed_write_scope=list(allowed_write_scope),
        forbidden_write_scope=list(forbidden_globs),
    )
    src_root = source_handle.workspace_path.resolve()
    dst_root = target_handle.workspace_path.resolve()

    copy_plan: list[tuple[Path, Path, str | None]] = []
    delete_plan: list[Path] = []
    for rel in union_paths:
        if policy.forbidden_match(rel) is not None or (
            strict_scope and not policy.allows_relative_path(rel)
        ):
            raise CraftPause(
                node_name,
                f"Refusing to commit graft change outside write_scope: {rel}",
                route="blocked",
                pause_kind="blocked",
            )
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise CraftPause(
                node_name,
                f"Refusing to commit unsafe relative graft path: {rel}",
                route="blocked",
                pause_kind="blocked",
            )
        src = src_root / rel_path
        dst = dst_root / rel_path
        parent_resolved = dst.parent.resolve(strict=False)
        if parent_resolved != dst_root and not parent_resolved.is_relative_to(dst_root):
            raise CraftPause(
                node_name,
                f"Refusing to commit graft path escaping sandbox root: {rel}",
                route="blocked",
                pause_kind="blocked",
            )
        if not src.exists() and not src.is_symlink():
            if dst.exists() and not dst.is_symlink() and dst.is_dir():
                raise CraftPause(
                    node_name,
                    f"Refusing to delete directory via graft commit: {rel}",
                    route="blocked",
                    pause_kind="blocked",
                )
            delete_plan.append(dst)
            continue
        link_target: str | None = None
        if src.is_symlink():
            link_target = os.readlink(src)
            resolved_target = (dst.parent / link_target).resolve(strict=False)
            if resolved_target != dst_root and not resolved_target.is_relative_to(dst_root):
                raise CraftPause(
                    node_name,
                    f"Refusing to commit graft symlink escaping sandbox root: "
                    f"{rel} -> {link_target}",
                    route="blocked",
                    pause_kind="blocked",
                )
        elif src.is_dir() or not src.is_file():
            raise CraftPause(
                node_name,
                f"Refusing to commit non-regular graft path: {rel}",
                route="blocked",
                pause_kind="blocked",
            )
        if dst.exists() and not dst.is_symlink() and dst.is_dir():
            raise CraftPause(
                node_name,
                f"Refusing to overwrite directory via graft commit: {rel}",
                route="blocked",
                pause_kind="blocked",
            )
        copy_plan.append((src, dst, link_target))

    backups: list[tuple[Path, str, tuple[bytes, int] | str | None]] = []
    created_dirs: list[Path] = []
    created_dir_set: set[Path] = set()
    removed_dirs: list[tuple[Path, int]] = []
    removed_dir_set: set[Path] = set()
    try:
        for target in delete_plan:
            if target.is_symlink():
                backups.append((target, "symlink", os.readlink(target)))
                target.unlink()
            elif target.is_file():
                mode = stat.S_IMODE(target.stat().st_mode)
                backups.append((target, "file", (target.read_bytes(), mode)))
                target.unlink()
            parent = target.parent
            while parent != dst_root and parent.is_relative_to(dst_root):
                try:
                    parent_mode = stat.S_IMODE(parent.stat().st_mode)
                    parent.rmdir()
                except OSError:
                    break
                if parent not in removed_dir_set:
                    removed_dirs.append((parent, parent_mode))
                    removed_dir_set.add(parent)
                parent = parent.parent
        for src, dst, link_target in copy_plan:
            missing_parents: list[Path] = []
            cur_parent = dst.parent
            while cur_parent != dst_root and not cur_parent.exists():
                missing_parents.append(cur_parent)
                cur_parent = cur_parent.parent
            for missing_dir in reversed(missing_parents):
                missing_dir.mkdir()
                if missing_dir not in removed_dir_set and missing_dir not in created_dir_set:
                    created_dirs.append(missing_dir)
                    created_dir_set.add(missing_dir)
            if dst.is_symlink():
                backups.append((dst, "symlink", os.readlink(dst)))
                dst.unlink()
            elif dst.is_file():
                mode = stat.S_IMODE(dst.stat().st_mode)
                backups.append((dst, "file", (dst.read_bytes(), mode)))
            else:
                backups.append((dst, "missing", None))
            if link_target is not None:
                if dst.is_file() or dst.is_symlink():
                    dst.unlink()
                os.symlink(link_target, dst)
            else:
                shutil.copy2(src, dst)
    except OSError as exc:
        # Recreate removed directories shallow-to-deep first so nested files can be restored.
        for dir_path, _saved_mode in sorted(
            removed_dirs, key=lambda item: len(item[0].parts)
        ):
            with contextlib.suppress(OSError):
                dir_path.mkdir(parents=True, exist_ok=True)
        for path, kind, saved in reversed(backups):
            try:
                if kind == "missing":
                    if path.is_symlink() or path.is_file():
                        path.unlink(missing_ok=True)
                elif kind == "symlink" and isinstance(saved, str):
                    if path.is_symlink() or path.is_file():
                        path.unlink(missing_ok=True)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(saved, path)
                elif kind == "file" and isinstance(saved, tuple):
                    data, saved_mode = saved
                    if path.is_symlink():
                        path.unlink(missing_ok=True)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    os.chmod(path, saved_mode)
            except OSError:
                pass
        # Only remove directories that genuinely did not exist before mirroring started.
        for directory in sorted(created_dirs, key=lambda item: len(item.parts), reverse=True):
            if directory in removed_dir_set:
                continue
            with contextlib.suppress(OSError):
                directory.rmdir()
        # Restore original modes on removed directories deep-to-shallow (after file writes).
        for dir_path, saved_mode in sorted(
            removed_dirs, key=lambda item: len(item[0].parts), reverse=True
        ):
            with contextlib.suppress(OSError):
                os.chmod(dir_path, saved_mode)
        raise CraftPause(
            node_name,
            f"Transactional graft commit failed and winner sandbox was rolled back: {exc}",
            route="blocked",
            pause_kind="blocked",
        ) from exc
    return source_changed


class ArenaStage:
    """Deterministic multi-worktree competition, rubric judging, and grafting stage."""

    def __init__(
        self,
        *,
        store: RunStore,
        workspace_root: Path,
        provider: LLMProvider,
        artifacts_root: Path | None = None,
        sandbox_root: Path | None = None,
        execution_drivers: ExecutionDriversConfig | None = None,
        driver_registry: DriverRegistry | None = None,
        model_provider: Callable[[str], LLMProvider] | None = None,
        on_driver_handle: Callable[[ActiveTurnHandle], None] | None = None,
        command_runner: Callable[..., tuple[int | None, str]] = _run_sandbox_command,
        allow_unsandboxed_repro: bool | None = None,
    ) -> None:
        self.store = store
        self.workspace_root = Path(workspace_root).resolve()
        self.provider = provider
        self.artifacts_root = (
            Path(artifacts_root).resolve()
            if artifacts_root is not None
            else default_artifacts_root(store, self.workspace_root)
        )
        self.sandbox_root = Path(sandbox_root).resolve() if sandbox_root is not None else None
        self.execution_drivers = execution_drivers or ExecutionDriversConfig.resolve()
        self.driver_registry = driver_registry or DriverRegistry()
        self.model_provider = model_provider
        self.on_driver_handle = on_driver_handle
        self._run_command = command_runner
        self._allow_unsandboxed_repro = (
            allow_unsandboxed_repro
            if allow_unsandboxed_repro is not None
            else os.environ.get("OLYMPUS_ALLOW_UNSANDBOXED_REPRO") == "1"
        )
        self._store_lock = threading.Lock()
        self._craft = CraftStage(
            store=self.store,
            workspace_root=self.workspace_root,
            provider=self.provider,
            artifacts_root=self.artifacts_root,
            sandbox_root=self.sandbox_root,
            execution_drivers=self.execution_drivers,
            driver_registry=self.driver_registry,
            model_provider=self.model_provider,
            on_driver_handle=self.on_driver_handle,
            command_runner=self._run_command,
            allow_unsandboxed_repro=self._allow_unsandboxed_repro,
        )

    # ------------------------------------------------------------------ paths & audit helpers

    def _arena_dir(self, run_id: str) -> Path:
        path = self.artifacts_root / run_id / "arena"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _append_event(
        self,
        *,
        run_id: str,
        event_type: str,
        actor: str,
        payload: Mapping[str, Any],
    ) -> None:
        with self._store_lock:
            self.store.append_event(
                run_id=run_id,
                stage="arena",
                event_type=event_type,
                actor=actor,
                payload=dict(payload),
            )

    def _provider_for_model(self, model: str | None) -> LLMProvider:
        if model and self.model_provider is not None:
            return self.model_provider(model)
        return self.provider

    def _resolve_role_driver_spec(self, role: str) -> tuple[str, str]:
        normalized = role.strip().lower()
        if normalized in self.execution_drivers.role_drivers:
            raw_spec = self.execution_drivers.role_drivers[normalized]
        elif (
            normalized.startswith("arena_runner_")
            and "arena_runner" in self.execution_drivers.role_drivers
        ):
            raw_spec = self.execution_drivers.role_drivers["arena_runner"]
        else:
            raw_spec = self.execution_drivers.resolve_driver_for_role(normalized)
        resolved_spec = resolve_driver_spec(raw_spec, provider=self.provider)
        return normalized, resolved_spec

    def _resolve_role_driver(
        self,
        *,
        run_id: str,
        node_name: str,
        role: str,
        cold_start: bool = True,
    ) -> tuple[AgentDriver, str | None, str]:
        normalized, resolved_spec = self._resolve_role_driver_spec(role)
        self._append_event(
            run_id=run_id,
            event_type="arena.role_dispatched",
            actor=f"arena:{normalized}",
            payload={
                "node": node_name,
                "role": normalized,
                "driver_spec": resolved_spec,
                "cold_start": cold_start,
            },
        )
        registry = self.driver_registry.with_factories(
            default_driver_factories(
                store=self.store,
                run_id=run_id,
                provider=self.provider,
                execution_drivers=self.execution_drivers,
                model_provider=self.model_provider,
            )
        )
        driver, ext_model = registry.resolve_external(resolved_spec)
        return driver, ext_model, resolved_spec

    def _run_structured[T: BaseModel](
        self,
        *,
        run_id: str,
        node_name: str,
        role: str,
        actor: str,
        workspace_path: Path,
        system_prompt: str,
        user_prompt: str,
        model_cls: type[T],
        max_steps: int | None,
        trace_name: str,
        disable_tools: bool = False,
        max_retries: int = 1,
        validation_header: str = "[VALIDATION FAILED]",
        validation_instruction: str = "Fix all violations and return valid JSON.",
        transform: Callable[[T], T] | None = None,
        validator: Callable[[T], Sequence[str]] | None = None,
        parse_error_feedback: (
            Callable[[str, Exception], tuple[list[str], str] | None] | None
        ) = None,
        on_parse_exhausted: Callable[[Sequence[str], Exception], T | None] | None = None,
        on_validation_exhausted: Callable[[T, list[str]], T | None] | None = None,
    ) -> tuple[T, str]:
        driver, driver_model, resolved_spec = self._resolve_role_driver(
            run_id=run_id,
            node_name=node_name,
            role=role,
            cold_start=True,
        )
        trace_path = self._arena_dir(run_id) / f"{trace_name}.jsonl"
        prompt = user_prompt
        turn_max_steps = _normalize_max_steps(max_steps)
        turn_disable_tools = disable_tools
        disable_tools_supported = True
        synthesized_after_cap = False
        retries_used = 0
        attempt = 0
        raw_outputs: list[str] = []
        while True:
            attempt += 1
            snap = self.store.get_run(run_id)
            ledger = snap.get("budget_ledger")
            policy = snap.get("budget_policy")
            if (
                isinstance(ledger, BudgetLedger)
                and isinstance(policy, BudgetPolicy)
                and not ledger.can_reserve(policy)
            ):
                raise StructuredTurnError(
                    f"{driver.name} driver stopped before attempt {attempt} for "
                    f"{model_cls.__name__}: budget_exhausted"
                )
            outcome = driver.run_turn(
                DriverTurnRequest(
                    workspace_path=workspace_path,
                    env_root=workspace_path,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    actor=actor,
                    read_only=True,
                    disable_tools=turn_disable_tools,
                    max_steps=turn_max_steps,
                    trace_path=trace_path,
                    model=driver_model,
                )
            )
            _settle_turn_usage(
                driver=driver,
                outcome=outcome,
                store=self.store,
                run_id=run_id,
                actor=actor,
                attempt=attempt,
            )
            if not outcome.completed:
                if (
                    not disable_tools
                    and turn_disable_tools
                    and disable_tools_supported
                    and outcome.steps_taken == 0
                    and outcome.total_output_tokens == 0
                    and not _is_non_retryable_stop_reason(outcome.stop_reason)
                ):
                    disable_tools_supported = False
                    turn_disable_tools = False
                    continue
                if outcome.stop_reason == "max_steps_exceeded" and not synthesized_after_cap:
                    synthesized_after_cap = True
                    prompt = _validation_prompt(
                        user_prompt,
                        "[STEP LIMIT REACHED]",
                        ["exploration reached the step budget before returning JSON"],
                        "Tools are disabled. Synthesize and return ONLY a single raw JSON object "
                        f"conforming to {model_cls.__name__} from the observed workspace context.",
                        previous_output=outcome.final_content,
                    )
                    turn_disable_tools = True if disable_tools else disable_tools_supported
                    turn_max_steps = 2
                    continue
                raise StructuredTurnError(
                    f"{driver.name} driver stopped before returning {model_cls.__name__}: "
                    f"{outcome.stop_reason}"
                )
            raw_outputs.append(outcome.final_content)
            try:
                candidate = _parse_arena_model_json(outcome.final_content, model_cls)
            except (json.JSONDecodeError, ValidationError) as exc:
                if retries_used < max_retries:
                    retries_used += 1
                    feedback = (
                        parse_error_feedback(outcome.final_content, exc)
                        if parse_error_feedback is not None
                        else None
                    )
                    if feedback is not None:
                        errors, instruction = feedback
                    else:
                        errors = [f"output is not valid {model_cls.__name__} JSON: {exc}"]
                        instruction = (
                            "Do NOT call any tools. Fix ONLY the JSON/schema errors in the "
                            "previous draft and output a single raw JSON object."
                        )
                    prompt = _validation_prompt(
                        user_prompt,
                        validation_header,
                        errors,
                        instruction,
                        previous_output=outcome.final_content,
                    )
                    turn_disable_tools = True if disable_tools else disable_tools_supported
                    turn_max_steps = 2
                    continue
                recovered = (
                    on_parse_exhausted(raw_outputs, exc)
                    if on_parse_exhausted is not None
                    else None
                )
                if recovered is None:
                    raise CraftPause(
                        node_name,
                        f"{model_cls.__name__} failed structured JSON parsing from {driver.name}: "
                        f"{exc}",
                        route="blocked",
                        pause_kind="blocked",
                    ) from exc
                candidate = recovered
            if transform is not None:
                candidate = transform(candidate)
            violations = list(validator(candidate)) if validator is not None else []
            if not violations:
                return candidate, resolved_spec
            if retries_used < max_retries:
                retries_used += 1
                prompt = _validation_prompt(
                    user_prompt,
                    validation_header,
                    violations,
                    validation_instruction,
                    previous_output=candidate.model_dump_json(indent=2),
                )
                turn_disable_tools = True if disable_tools else disable_tools_supported
                turn_max_steps = 2
                continue
            if on_validation_exhausted is not None:
                degraded_candidate = on_validation_exhausted(candidate, violations)
                if degraded_candidate is not None:
                    return degraded_candidate, resolved_spec
            raise CraftPause(
                node_name,
                f"{model_cls.__name__} failed deterministic validation: {'; '.join(violations)}",
                route="blocked",
                pause_kind="blocked",
            )

    def _run_worker_turn(
        self,
        *,
        run_id: str,
        node_name: str,
        role: str,
        actor: str,
        workspace_path: Path,
        write_scope: Sequence[str],
        forbidden_globs: Sequence[str],
        strict_scope: bool,
        system_prompt: str,
        user_prompt: str,
        max_steps: int | None,
        trace_name: str,
        handle_group: _RaceHandleGroup | None = None,
    ) -> tuple[TurnOutcome, str]:
        active_driver, driver_model, resolved_spec = self._resolve_role_driver(
            run_id=run_id,
            node_name=node_name,
            role=role,
            cold_start=True,
        )
        trace_path = self._arena_dir(run_id) / f"{trace_name}.jsonl"
        request = DriverTurnRequest(
            workspace_path=workspace_path,
            env_root=self.workspace_root,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            actor=actor,
            read_only=False,
            strict_scope=strict_scope,
            write_scope=list(write_scope),
            forbidden_globs=list(forbidden_globs),
            max_steps=_normalize_max_steps(max_steps),
            trace_path=trace_path,
            model=driver_model,
        )
        turn_handles: list[ActiveTurnHandle] = []
        if handle_group is not None:

            def _on_handle(handle: ActiveTurnHandle) -> None:
                turn_handles.append(handle)
                handle_group.register(handle)

            on_handle_cb: Callable[[ActiveTurnHandle], None] | None = _on_handle
        else:
            on_handle_cb = self.on_driver_handle
        try:
            outcome = active_driver.run_turn(request, on_handle=on_handle_cb)
        finally:
            if handle_group is not None:
                for handle in turn_handles:
                    handle_group.unregister(handle)
        return outcome, resolved_spec

    # ------------------------------------------------------------------ safe verification

    def _verify_candidate_sandbox(
        self,
        *,
        handle: SandboxHandle,
        commands: Sequence[str],
        timeout_s: int,
        node_name: str,
    ) -> tuple[bool, int | None, str, list[_CommandOutcome]]:
        """Run rubric verification commands using CraftStage's sandboxed read-only primitives."""
        if not commands:
            return False, None, "No verification commands configured.", []
        excerpts: list[str] = []
        outcomes: list[_CommandOutcome] = []
        first_fail_code: int | None = None
        has_fatal_failure = False
        first_fatal_code: int | None = None
        all_passed = True
        for raw_cmd in commands:
            cmd_issue = _validate_substantive_command(raw_cmd)
            if cmd_issue is not None:
                all_passed = False
                has_fatal_failure = True
                outcomes.append(_CommandOutcome(command=raw_cmd, exit_code=None, fatal=True))
                excerpts.append(f"[{raw_cmd}] rejected: {cmd_issue}")
                continue
            argv, argv_issue = _parse_sandboxed_repro_argv(
                raw_cmd,
                host_root=self.workspace_root,
                sandbox_root=handle.workspace_path,
            )
            if argv_issue is not None or argv is None:
                all_passed = False
                has_fatal_failure = True
                outcomes.append(_CommandOutcome(command=raw_cmd, exit_code=None, fatal=True))
                excerpts.append(f"[{raw_cmd}] rejected: {argv_issue}")
                continue
            if self._run_command is _run_sandbox_command:
                try:
                    code, output = _run_argv_command(
                        argv,
                        cwd=handle.workspace_path,
                        timeout_s=timeout_s,
                        host_root=self.workspace_root,
                        require_fs_isolation=not self._allow_unsandboxed_repro,
                        trim=False,
                    )
                except _SandboxIsolationUnavailableError as exc:
                    raise CraftPause(
                        node_name,
                        str(exc),
                        route="blocked",
                        pause_kind="blocked",
                    ) from exc
            else:
                code, output = self._run_command(
                    raw_cmd,
                    cwd=handle.workspace_path,
                    timeout_s=timeout_s,
                )
            is_fatal = _is_fatal_command_outcome(code, output)
            outcomes.append(_CommandOutcome(command=raw_cmd, exit_code=code, fatal=is_fatal))
            if code != 0:
                all_passed = False
                if first_fail_code is None:
                    first_fail_code = code
                if is_fatal:
                    if not has_fatal_failure:
                        first_fatal_code = code
                    has_fatal_failure = True
            excerpts.append(f"[{raw_cmd}] exit={code}\n{output}")
        if all_passed:
            exit_code: int | None = 0
        elif has_fatal_failure:
            exit_code = first_fatal_code
        else:
            exit_code = first_fail_code
        return all_passed, exit_code, _trim_output("\n\n".join(excerpts)), outcomes

    # ------------------------------------------------------------------ rubric synthesis

    def _resolve_rubric(
        self,
        *,
        run_id: str,
        raw_input: str,
        state: Mapping[str, Any],
        evidence: EvidenceBrief | None,
        constraints: Sequence[str],
        scope_paths: Sequence[str],
        node_name: str,
        skill_refs: Sequence[str],
        max_steps: int | None,
        strict_scope: bool = True,
    ) -> tuple[ArenaRubric, bool]:
        existing = state.get("arena_rubric")
        if existing is not None:
            rubric = (
                existing
                if isinstance(existing, ArenaRubric)
                else ArenaRubric.model_validate(existing)
            )
            updates: dict[str, Any] = {}
            rel_scope = _normalize_write_scope(rubric.write_scope, self.workspace_root)
            if rel_scope and rel_scope != rubric.write_scope:
                updates["write_scope"] = rel_scope
            norm_plan = [
                _normalize_verification_command(cmd, self.workspace_root)
                for cmd in rubric.verification_plan
                if cmd.strip()
            ]
            if norm_plan and norm_plan != rubric.verification_plan:
                updates["verification_plan"] = norm_plan
            return (rubric.model_copy(update=updates) if updates else rubric), False

        toolkit = WorkspaceToolkit(
            self.workspace_root, read_only=True, env_root=self.workspace_root
        )
        inventory = format_workspace_inventory(toolkit, scope_paths=scope_paths)
        existing_tests = _discover_existing_test_paths(
            toolkit,
            scope_paths=scope_paths,
            evidence=evidence,
        )
        tests_block = (
            "\nExisting repository test files (sample): " + ", ".join(existing_tests)
            if existing_tests
            else "\nExisting repository test files (sample): (none detected)"
        )
        evidence_block = (
            json.dumps(evidence.model_dump(mode="json"), ensure_ascii=False, indent=2)
            if evidence is not None
            else "(no prior EvidenceBrief)"
        )
        constraints_block = _format_constraints_block(constraints)
        system_prompt = _compose_system_prompt(
            "You are Athena (Arena Rubric Architect). Produce ONLY a single top-level "
            "ArenaRubric JSON object with required keys `criteria` (3 to 6 distinct weighted "
            "criterion objects), `write_scope` (non-empty tight repo-relative paths, NEVER "
            "absolute paths like '/testbed/...', e.g. ['src/app.py']), `verification_plan` "
            "(1 to 3 concrete executable verification commands), and `summary` (string). "
            "NEVER return a bare JSON array `[...]` of criteria. Every verification_plan "
            "command MUST ONLY invoke an allowlisted test/check runner directly (`pytest`, "
            "`python -m unittest`, `python -m pytest`, `ruff check`, `mypy`, `go test`, "
            "`cargo test`, `npm test`, `pnpm test`) with repo-relative paths ONLY (NEVER host "
            "absolute paths like '/testbed/...'), NO shell metacharacters (`;`, `&&`, `|`, `>`), "
            "NO `git`, NO `py_compile`, and NO inline code flags (`-c`, `-e`, `--eval`). Every "
            "`.py` test path in verification_plan MUST already exist in the repository (pick "
            "fast, relevant existing tests from the repository test list to guard against "
            "regressions) unless that exact file is listed in write_scope. Start your response "
            "directly with `{` and end with `}` (no prose, no markdown fences, and no bare JSON "
            "arrays).",
            skill_refs,
        )
        user_prompt = (
            f"Goal:\n{raw_input}\n\n{inventory}{tests_block}{constraints_block}\n\n"
            f"EvidenceBrief:\n{evidence_block}\n\n"
            f"Return JSON matching schema:\n"
            f"{json.dumps(ArenaRubric.model_json_schema(), ensure_ascii=False)}"
        )

        def _normalize_rubric(candidate: ArenaRubric) -> ArenaRubric:
            updates: dict[str, Any] = {}
            rel_scope = _normalize_write_scope(candidate.write_scope, self.workspace_root)
            effective_scope = rel_scope if rel_scope else candidate.write_scope
            if rel_scope and rel_scope != candidate.write_scope:
                updates["write_scope"] = rel_scope
            filtered_plan = _filter_allowed_verification_plan(
                candidate.verification_plan,
                workspace_root=self.workspace_root,
                write_scope=(
                    effective_scope if self._run_command is _run_sandbox_command else None
                ),
            )
            if filtered_plan and filtered_plan != candidate.verification_plan:
                updates["verification_plan"] = filtered_plan
            return candidate.model_copy(update=updates) if updates else candidate

        def _validate_rubric(candidate: ArenaRubric) -> list[str]:
            if self._run_command is not _run_sandbox_command:
                return []
            issues: list[str] = []
            for raw_cmd in candidate.verification_plan:
                cmd_issue = _validate_substantive_command(raw_cmd)
                if cmd_issue is not None:
                    issues.append(f"verification_plan command {raw_cmd!r} rejected: {cmd_issue}")
                    continue
                argv, argv_issue = _parse_sandboxed_repro_argv(
                    raw_cmd,
                    host_root=self.workspace_root,
                    sandbox_root=self.workspace_root,
                )
                if argv_issue is not None or argv is None:
                    issues.append(f"verification_plan command {raw_cmd!r} rejected: {argv_issue}")
                    continue
                missing_targets = _missing_verification_targets(
                    argv,
                    workspace_root=self.workspace_root,
                    write_scope=candidate.write_scope,
                )
                if missing_targets:
                    sample_hint = (
                        f" Existing test files: {', '.join(existing_tests[:8])}."
                        if existing_tests
                        else ""
                    )
                    issues.append(
                        f"verification_plan command {raw_cmd!r} references non-existent "
                        f"path(s) {missing_targets} not in write_scope.{sample_hint}"
                    )
            return issues

        raw_fallback_scope: list[str] = list(scope_paths)
        if evidence is not None:
            raw_fallback_scope.extend(evidence.candidate_files)
        fallback_write_scope = [
            path
            for path in _normalize_write_scope(raw_fallback_scope, self.workspace_root)
            if not Path(path).is_absolute() and ".." not in Path(path).parts
        ]
        if not fallback_write_scope and not strict_scope:
            fallback_write_scope = ["."]
        fallback_existing_cmd = (
            _build_existing_test_command(existing_tests[0], workspace_root=self.workspace_root)
            if existing_tests
            else None
        )
        rubric_verification_degraded = False

        def _rubric_parse_feedback(
            raw_content: str, exc: Exception
        ) -> tuple[list[str], str] | None:
            if (
                _extract_bare_rubric_criteria(raw_content) is not None
                or raw_content.lstrip().startswith("[")
            ):
                return (
                    [
                        "output was a bare JSON array `[...]` instead of a top-level "
                        f"ArenaRubric JSON object `{{...}}`: {exc}"
                    ],
                    'Do NOT call any tools. Wrap your criteria list inside a single top-level '
                    'JSON object with keys {"criteria": [...], "write_scope": [...], '
                    '"verification_plan": [...], "summary": "..."} and output ONLY that JSON '
                    "object.",
                )
            return None

        def _recover_on_parse_exhausted(
            raw_outputs: Sequence[str],
            _exc: Exception,
        ) -> ArenaRubric | None:
            nonlocal rubric_verification_degraded
            fallback_plan: list[str] | None
            if fallback_existing_cmd is not None:
                fallback_plan = [fallback_existing_cmd]
                degraded_placeholder = False
            elif not strict_scope:
                fallback_plan = [shlex.join([sys.executable, "-m", "unittest", "discover"])]
                degraded_placeholder = True
            else:
                fallback_plan = None
                degraded_placeholder = False
            if not fallback_write_scope and not fallback_plan:
                return None
            for raw_text in reversed(raw_outputs):
                recovered = _recover_rubric_from_raw(
                    raw_text,
                    write_scope=fallback_write_scope or None,
                    verification_plan=fallback_plan,
                )
                if recovered is not None:
                    rubric_obj, used_fallback_plan = recovered
                    if used_fallback_plan:
                        rubric_verification_degraded = degraded_placeholder
                    return rubric_obj
            return None

        def _degrade_missing_tests_on_exhausted(
            candidate: ArenaRubric,
            _violations: list[str],
        ) -> ArenaRubric | None:
            nonlocal rubric_verification_degraded
            if self._run_command is not _run_sandbox_command:
                return None
            # Never bypass security/allowlist violations; only degrade missing test targets.
            has_missing_target = False
            for raw_cmd in candidate.verification_plan:
                if _validate_substantive_command(raw_cmd) is not None:
                    return None
                argv, argv_issue = _parse_sandboxed_repro_argv(
                    raw_cmd,
                    host_root=self.workspace_root,
                    sandbox_root=self.workspace_root,
                )
                if argv_issue is not None or argv is None:
                    return None
                if _missing_verification_targets(
                    argv,
                    workspace_root=self.workspace_root,
                    write_scope=candidate.write_scope,
                ):
                    has_missing_target = True
            if not has_missing_target:
                return None
            if existing_tests:
                existing_cmd = _build_existing_test_command(
                    existing_tests[0],
                    workspace_root=self.workspace_root,
                    preferred_commands=candidate.verification_plan,
                )
                if existing_cmd is not None:
                    rubric_verification_degraded = False
                    return candidate.model_copy(update={"verification_plan": [existing_cmd]})
            rubric_verification_degraded = True
            return candidate

        rubric_disable_tools = evidence is not None
        if rubric_disable_tools:
            rubric_max_steps: int | None = _RUBRIC_MAX_STEPS_WITH_EVIDENCE
        elif max_steps is None:
            rubric_max_steps = _RUBRIC_MAX_STEPS_WITHOUT_EVIDENCE
        else:
            rubric_max_steps = min(max_steps, _RUBRIC_MAX_STEPS_WITHOUT_EVIDENCE)

        rubric, _ = self._run_structured(
            run_id=run_id,
            node_name=node_name,
            role="architect",
            actor="athena:arena_rubric",
            workspace_path=self.workspace_root,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_cls=ArenaRubric,
            max_steps=rubric_max_steps,
            trace_name="rubric",
            disable_tools=rubric_disable_tools,
            max_retries=1,
            validation_header="[RUBRIC VERIFICATION PLAN INVALID]",
            validation_instruction=(
                "Replace rejected verification_plan commands with concrete allowlisted "
                "repo-relative test/check commands referencing ONLY existing test files "
                "(or files in write_scope), with NO absolute host paths and NO `python -c`, "
                "and return valid ArenaRubric JSON."
            ),
            transform=_normalize_rubric,
            validator=_validate_rubric,
            parse_error_feedback=_rubric_parse_feedback,
            on_parse_exhausted=_recover_on_parse_exhausted,
            on_validation_exhausted=(
                None if strict_scope else _degrade_missing_tests_on_exhausted
            ),
        )
        return _normalize_rubric(rubric), rubric_verification_degraded

    # ------------------------------------------------------------------ candidate execution

    def _execute_candidate(
        self,
        *,
        run_id: str,
        node_name: str,
        candidate_id: str,
        candidate_role: str,
        strategy_hint: str,
        handle: SandboxHandle,
        baseline: SandboxBaseline,
        raw_input: str,
        constraints: Sequence[str],
        evidence: EvidenceBrief | None,
        rubric: ArenaRubric,
        skill_refs: Sequence[str],
        strict_scope: bool,
        max_steps: int | None,
        verify_timeout_s: int,
        verification_commands: Sequence[str] | None = None,
        handle_group: _RaceHandleGroup | None = None,
    ) -> tuple[ArenaCandidateResult, str, list[_CommandOutcome]]:
        remapped_input = _remap_host_workspace_paths(
            raw_input, self.workspace_root, handle.workspace_path
        )
        remapped_constraints = [
            _remap_host_workspace_paths(item, self.workspace_root, handle.workspace_path)
            for item in constraints
        ]
        evidence_block = (
            _remap_host_workspace_paths(
                json.dumps(evidence.model_dump(mode="json"), ensure_ascii=False, indent=2),
                self.workspace_root,
                handle.workspace_path,
            )
            if evidence is not None
            else "(none)"
        )
        constraints_block = _format_constraints_block(remapped_constraints)
        scope_policy_note = (
            "strictly within write_scope"
            if strict_scope
            else "respecting forbidden_globs (keep edits focused; write_scope is initial guidance)"
        )
        worktree_boundary = _worktree_boundary_instruction(
            handle.workspace_path, self.workspace_root
        )
        system_prompt = _compose_system_prompt(
            f"You are Hephaestus (Arena Candidate {candidate_id}). Implement a complete, "
            f"self-contained solution inside your isolated git worktree {scope_policy_note}. "
            "Check every documented interface signature, default argument, return format, "
            "exception/warning contract, and edge case in the Goal. Write and run thorough "
            "self-verification checks inside your worktree (deleting any ad-hoc scratch test "
            "scripts outside the repository test suite before finishing), run the verification "
            "commands below to confirm zero regressions, and leave zero temporary artifacts. "
            "Once your implementation and checks are complete, stop calling tools immediately "
            "and return a concise plain-text summary (never run repeated echo/status commands)."
            f"{worktree_boundary}",
            skill_refs,
        )
        scope_label = (
            "Authorized write_scope (relative to worktree root)"
            if strict_scope
            else "Suggested write_scope (advisory; keep edits focused and respect forbidden_globs)"
        )
        active_verification_commands = (
            list(rubric.verification_plan)
            if verification_commands is None
            else list(verification_commands)
        )
        # Keep private judge rubric criteria/weights withheld from candidates (t3-pstack arena
        # contract: candidates see only the task, grounding, scope constraints, and checks).
        user_prompt = (
            f"Isolated Worktree Root (ALL reads, edits, and commands MUST stay inside this "
            f"directory; NEVER edit `{self.workspace_root}`): {handle.workspace_path}\n"
            f"Candidate ID: {candidate_id}\n"
            f"Architectural Strategy Focus: {strategy_hint}\n\n"
            f"Goal:\n{remapped_input}{constraints_block}\n\n"
            f"EvidenceBrief:\n{evidence_block}\n\n"
            f"{scope_label}: {json.dumps(rubric.write_scope)}\n"
            f"Forbidden globs: {json.dumps(rubric.forbidden_globs)}\n"
            f"Verification commands: {json.dumps(active_verification_commands)}"
        )

        _, driver_spec = self._resolve_role_driver_spec(candidate_role)
        cleanup_scope: Sequence[str] | None = rubric.write_scope if strict_scope else None
        diff_text = ""
        command_outcomes: list[_CommandOutcome] = []
        try:
            if handle_group is not None and handle_group.aborted:
                raise TurnCancelledError("Arena race aborted before candidate turn started.")
            outcome, driver_spec = self._run_worker_turn(
                run_id=run_id,
                node_name=node_name,
                role=candidate_role,
                actor=f"hephaestus:{candidate_id}",
                workspace_path=handle.workspace_path,
                write_scope=rubric.write_scope,
                forbidden_globs=rubric.forbidden_globs,
                strict_scope=strict_scope,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_steps=max_steps,
                trace_name=f"candidate_{candidate_id}",
                handle_group=handle_group,
            )
            if _is_cancelled_stop_reason(outcome.stop_reason):
                result = ArenaCandidateResult(
                    candidate_id=candidate_id,
                    role=candidate_role,
                    driver_spec=driver_spec,
                    strategy_hint=strategy_hint,
                    changed_paths=[],
                    diff_summary="Candidate execution cancelled.",
                    diff_bytes=0,
                    diff_gate_passed=False,
                    diff_gate_error="",
                    verification_passed=False,
                    verification_exit_code=None,
                    verification_excerpt="",
                    status="cancelled",
                    worktree_status="active",
                    error=f"Candidate turn cancelled (stop_reason={outcome.stop_reason!r})",
                )
            elif not outcome.completed:
                result = ArenaCandidateResult(
                    candidate_id=candidate_id,
                    role=candidate_role,
                    driver_spec=driver_spec,
                    strategy_hint=strategy_hint,
                    changed_paths=[],
                    diff_summary="Candidate execution did not complete.",
                    diff_bytes=0,
                    diff_gate_passed=False,
                    diff_gate_error="",
                    verification_passed=False,
                    verification_exit_code=None,
                    verification_excerpt="",
                    status="failed",
                    worktree_status="active",
                    error=f"Candidate turn incomplete (stop_reason={outcome.stop_reason!r})",
                )
            else:
                clean_ephemeral_artifacts(handle, baseline, write_scope=cleanup_scope)
                gate_result = run_diff_gate(
                    handle,
                    baseline,
                    allowed_write_scope=rubric.write_scope,
                    forbidden_globs=rubric.forbidden_globs,
                    strict_scope=strict_scope,
                )
                diff_text = capture_sandbox_diff(handle, baseline)
                changed_paths = list(gate_result.changed_paths)
                if gate_result.rejected:
                    result = ArenaCandidateResult(
                        candidate_id=candidate_id,
                        role=candidate_role,
                        driver_spec=driver_spec,
                        strategy_hint=strategy_hint,
                        changed_paths=changed_paths,
                        diff_summary=_summarize_diff(changed_paths, diff_text),
                        diff_bytes=len(diff_text.encode("utf-8")),
                        diff_gate_passed=False,
                        diff_gate_error=gate_result.rejection_message(),
                        verification_passed=False,
                        verification_exit_code=None,
                        verification_excerpt="",
                        status="rejected",
                        worktree_status="active",
                        error=gate_result.rejection_message(),
                    )
                elif not changed_paths:
                    diff_text = ""
                    result = ArenaCandidateResult(
                        candidate_id=candidate_id,
                        role=candidate_role,
                        driver_spec=driver_spec,
                        strategy_hint=strategy_hint,
                        changed_paths=[],
                        diff_summary="No files changed (empty candidate diff).",
                        diff_bytes=0,
                        diff_gate_passed=True,
                        diff_gate_error="",
                        verification_passed=False,
                        verification_exit_code=None,
                        verification_excerpt="",
                        status="failed",
                        worktree_status="active",
                        error="Candidate produced zero workspace changes.",
                    )
                else:
                    if handle_group is not None and handle_group.aborted:
                        raise TurnCancelledError(
                            "Arena race aborted before candidate verification started."
                        )
                    verified, exit_code, excerpt, command_outcomes = self._verify_candidate_sandbox(
                        handle=handle,
                        commands=active_verification_commands,
                        timeout_s=verify_timeout_s,
                        node_name=node_name,
                    )
                    clean_ephemeral_artifacts(handle, baseline, write_scope=cleanup_scope)
                    post_gate = run_diff_gate(
                        handle,
                        baseline,
                        allowed_write_scope=rubric.write_scope,
                        forbidden_globs=rubric.forbidden_globs,
                        strict_scope=strict_scope,
                    )
                    diff_text = capture_sandbox_diff(handle, baseline)
                    changed_paths = list(post_gate.changed_paths)
                    if post_gate.rejected:
                        result = ArenaCandidateResult(
                            candidate_id=candidate_id,
                            role=candidate_role,
                            driver_spec=driver_spec,
                            strategy_hint=strategy_hint,
                            changed_paths=changed_paths,
                            diff_summary=_summarize_diff(changed_paths, diff_text),
                            diff_bytes=len(diff_text.encode("utf-8")),
                            diff_gate_passed=False,
                            diff_gate_error=post_gate.rejection_message(),
                            verification_passed=False,
                            verification_exit_code=exit_code,
                            verification_excerpt=excerpt,
                            status="rejected",
                            worktree_status="active",
                            error=post_gate.rejection_message(),
                        )
                    elif not changed_paths:
                        diff_text = ""
                        result = ArenaCandidateResult(
                            candidate_id=candidate_id,
                            role=candidate_role,
                            driver_spec=driver_spec,
                            strategy_hint=strategy_hint,
                            changed_paths=[],
                            diff_summary="No files changed after verification.",
                            diff_bytes=0,
                            diff_gate_passed=True,
                            diff_gate_error="",
                            verification_passed=False,
                            verification_exit_code=exit_code,
                            verification_excerpt=excerpt,
                            status="failed",
                            worktree_status="active",
                            error="Candidate left zero workspace changes after verification.",
                        )
                    else:
                        result = ArenaCandidateResult(
                            candidate_id=candidate_id,
                            role=candidate_role,
                            driver_spec=driver_spec,
                            strategy_hint=strategy_hint,
                            changed_paths=changed_paths,
                            diff_summary=_summarize_diff(changed_paths, diff_text),
                            diff_bytes=len(diff_text.encode("utf-8")),
                            diff_gate_passed=True,
                            diff_gate_error="",
                            verification_passed=verified,
                            verification_exit_code=exit_code,
                            verification_excerpt=excerpt,
                            status="completed",
                            worktree_status="active",
                            error="",
                        )
        except CraftPause:
            raise
        except (
            TurnCancelledError,
            concurrent.futures.CancelledError,
            asyncio.CancelledError,
        ) as exc:
            result = ArenaCandidateResult(
                candidate_id=candidate_id,
                role=candidate_role,
                driver_spec=driver_spec,
                strategy_hint=strategy_hint,
                changed_paths=[],
                diff_summary="Candidate execution cancelled.",
                diff_bytes=0,
                diff_gate_passed=False,
                diff_gate_error="",
                verification_passed=False,
                verification_exit_code=None,
                verification_excerpt="",
                status="cancelled",
                worktree_status="active",
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:  # noqa: BLE001 - isolate one candidate failure from peers
            result = ArenaCandidateResult(
                candidate_id=candidate_id,
                role=candidate_role,
                driver_spec=driver_spec,
                strategy_hint=strategy_hint,
                changed_paths=[],
                diff_summary="Candidate execution failed.",
                diff_bytes=0,
                diff_gate_passed=False,
                diff_gate_error="",
                verification_passed=False,
                verification_exit_code=None,
                verification_excerpt="",
                status="failed",
                worktree_status="active",
                error=f"{type(exc).__name__}: {exc}",
            )

        arena_dir = self._arena_dir(run_id)
        (arena_dir / f"{candidate_id}.patch").write_text(diff_text, encoding="utf-8")
        self._append_event(
            run_id=run_id,
            event_type="arena.candidate_completed",
            actor=f"hephaestus:{candidate_id}",
            payload={
                "candidate_id": result.candidate_id,
                "role": result.role,
                "driver_spec": result.driver_spec,
                "status": result.status,
                "diff_gate_passed": result.diff_gate_passed,
                "verification_passed": result.verification_passed,
                "verification_exit_code": result.verification_exit_code,
                "changed_paths": result.changed_paths,
                "diff_bytes": result.diff_bytes,
                "error": result.error,
            },
        )
        return result, diff_text, command_outcomes

    # ------------------------------------------------------------------ judge & graft

    def _run_judge(
        self,
        *,
        run_id: str,
        node_name: str,
        raw_input: str,
        rubric: ArenaRubric,
        candidates: Sequence[ArenaCandidateResult],
        candidate_diffs: Mapping[str, str],
        eligible_ids: Sequence[str],
        skill_refs: Sequence[str],
        max_steps: int | None,
        max_graft_items: int,
        verification_degraded: bool = False,
    ) -> ArenaVerdict:
        criteria_ids = [item.criterion_id for item in rubric.criteria]
        candidate_ids = [item.candidate_id for item in candidates]
        presented_candidates = _blind_presentation_order(
            candidates,
            run_id=run_id,
            rubric_hash=rubric.content_hash,
        )
        identical_eligible = _detect_identical_eligible_diffs(eligible_ids, candidate_diffs)
        dossier_parts: list[str] = []
        for cand in presented_candidates:
            raw_patch = candidate_diffs.get(cand.candidate_id, "")
            patch = _trim_output(raw_patch, _MAX_CANDIDATE_DIFF_CHARS)
            truncation_note = (
                f"\n[diff truncated to {_MAX_CANDIDATE_DIFF_CHARS} of {len(raw_patch)} chars]"
                if len(raw_patch) > _MAX_CANDIDATE_DIFF_CHARS
                else ""
            )
            failure_lines: list[str] = []
            if cand.diff_gate_error:
                failure_lines.append(f"diff_gate_error={cand.diff_gate_error}")
            elif cand.error:
                failure_lines.append(f"error={cand.error}")
            failure_block = ("\n" + "\n".join(failure_lines)) if failure_lines else ""
            # Blind judging: omit role, driver_spec, and strategy_hint to prevent author/model bias.
            dossier_parts.append(
                f"=== Candidate {cand.candidate_id} ===\n"
                f"status={cand.status} "
                f"diff_gate_passed={cand.diff_gate_passed} "
                f"verification_passed={cand.verification_passed} "
                f"verification_exit_code={cand.verification_exit_code}\n"
                f"changed_paths={json.dumps(cand.changed_paths)}\n"
                f"summary={cand.diff_summary}{failure_block}\n"
                f"verification_excerpt:\n{cand.verification_excerpt or '(none)'}\n"
                f"diff:{truncation_note}\n```diff\n{patch}\n```"
            )
        consensus_note = (
            "Note: All eligible candidates converged on an identical diff; prefer "
            "convergence_mode='single_winner' with empty graft_items unless a distinct "
            "non-winning candidate has a concrete diff worth grafting.\n\n"
            if identical_eligible
            else ""
        )
        degraded_note = (
            "IMPORTANT: None of the candidates exited 0 on the pre-generated rubric "
            "verification_plan commands, so all DiffGate-passing candidates with substantive "
            "diffs are eligible for blind selection. Inspect each candidate's real diff and "
            "verification_excerpt carefully, choose the candidate closest to full spec "
            "correctness, and propose concrete graft_items if a non-winning candidate fixes "
            "bugs or edge cases present in the winner.\n\n"
            if verification_degraded
            else ""
        )
        winner_eligibility_rule = (
            "select one eligible winner (must have passed DiffGate and produced real changes)"
            if verification_degraded
            else "select one eligible winner (must have passed DiffGate, produced real "
            "changes, and passed verification)"
        )
        system_prompt = _compose_system_prompt(
            "You are Athena (Independent Cold-Start Blind Arena Judge). You have ZERO builder "
            "conversation history, and candidate models, roles, and strategy hints are withheld "
            "for blind evaluation. Judge strictly from the real diffs, verification results, "
            "and DiffGate status (ignore candidate IDs and presentation order). Audit each "
            "candidate line-by-line against EVERY explicit interface signature, parameter "
            "default, return type, warning/exception contract, and edge case in the Goal; "
            "prioritize functional spec completeness and edge-case correctness over superficial "
            "brevity. Score every candidate objectively from 0.0 to 10.0 on every rubric "
            f"criterion, {winner_eligibility_rule}, and specify up to {max_graft_items} concrete "
            "graft_items from non-winning candidates (with non-empty diffs) whenever a "
            "non-winner concretely satisfies a spec requirement or edge case that the winner "
            "missed (otherwise leave graft_items empty). Start your response directly with `{` "
            "and end with `}` (no prose, no markdown fences, and no JSON arrays). Return ONLY "
            "valid ArenaVerdict JSON.",
            skill_refs,
        )
        rubric_json = json.dumps(rubric.model_dump(mode="json"), ensure_ascii=False, indent=2)
        eligible_label = (
            "Eligible winner_id choices (completed, non-empty diff, DiffGate passed; "
            "rubric verification_plan degraded)"
            if verification_degraded
            else "Eligible winner_id choices (completed, non-empty diff, DiffGate passed, "
            "verification passed)"
        )
        user_prompt = (
            f"Goal:\n{raw_input}\n\n"
            f"ArenaRubric:\n{rubric_json}\n\n"
            f"Required candidate IDs in `scores`: {json.dumps(candidate_ids)}\n"
            f"Required criterion IDs per candidate: {json.dumps(criteria_ids)}\n"
            f"{eligible_label}: {json.dumps(list(eligible_ids))}\n\n"
            f"{degraded_note}{consensus_note}"
            + "\n\n".join(dossier_parts)
            + "\n\nReturn JSON matching schema:\n"
            + json.dumps(ArenaVerdict.model_json_schema(), ensure_ascii=False)
        )

        def _judge_validation_errors(candidate_verdict: ArenaVerdict) -> list[str]:
            errors: list[str] = []
            try:
                candidate_verdict.validate_against(
                    rubric,
                    candidate_ids,
                    eligible_winner_ids=eligible_ids,
                    max_graft_items=max_graft_items,
                )
            except ValueError as exc:
                errors.append(str(exc))
            for item in candidate_verdict.graft_items:
                if not _has_substantive_diff(candidate_diffs.get(item.source_candidate_id, "")):
                    errors.append(
                        f"ArenaGraftItem.source_candidate_id {item.source_candidate_id!r} "
                        "has an empty diff and cannot be grafted"
                    )
            return errors

        verdict, judge_spec = self._run_structured(
            run_id=run_id,
            node_name=node_name,
            role="arena_judge",
            actor="athena:arena_judge",
            workspace_path=self.workspace_root,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_cls=ArenaVerdict,
            max_steps=max_steps,
            trace_name="judge",
            disable_tools=True,
            max_retries=1,
            validation_header="[ARENA VERDICT INVALID]",
            validation_instruction=(
                "Fix all verdict validation violations (exact candidate IDs, exact rubric "
                "criterion IDs, eligible winner_id, max_graft_items limit, and non-empty "
                "graft source diffs) and return valid ArenaVerdict JSON."
            ),
            validator=_judge_validation_errors,
            on_validation_exhausted=lambda candidate_verdict, _errs: candidate_verdict,
        )
        verdict = verdict.model_copy(
            update={"judge_driver": judge_spec, "cold_start": True}
        )
        validation_errors = _judge_validation_errors(verdict)
        if validation_errors:
            raise CraftPause(
                node_name,
                f"Arena judge verdict failed deterministic validation: "
                f"{'; '.join(validation_errors)}",
                route="blocked",
                pause_kind="blocked",
            )

        arena_dir = self._arena_dir(run_id)
        (arena_dir / "verdict.json").write_text(
            json.dumps(verdict.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._append_event(
            run_id=run_id,
            event_type="arena.judged",
            actor="athena:arena_judge",
            payload={
                "verdict_id": verdict.verdict_id,
                "winner_id": verdict.winner_id,
                "convergence_mode": verdict.convergence_mode,
                "presentation_order": [cand.candidate_id for cand in presented_candidates],
                "identical_eligible_diffs": identical_eligible,
                "scores": verdict.scores,
                "weighted_totals": verdict.weighted_totals(rubric),
                "graft_count": len(verdict.graft_items),
                "judge_driver": verdict.judge_driver,
                "cold_start": verdict.cold_start,
                "rationale": verdict.rationale,
            },
        )
        return verdict

    def _apply_graft_turn(
        self,
        *,
        run_id: str,
        node_name: str,
        raw_input: str,
        constraints: Sequence[str],
        rubric: ArenaRubric,
        sketch: ArchitectSketch,
        verdict: ArenaVerdict,
        winner_handle: SandboxHandle,
        winner_baseline: SandboxBaseline,
        craft_handle: SandboxHandle,
        craft_baseline: SandboxBaseline,
        candidate_diffs: Mapping[str, str],
        created_handles: list[tuple[str, SandboxHandle]],
        resolved_base_sha: str | None,
        sandbox_source_root: Path,
        skill_refs: Sequence[str],
        strict_scope: bool,
        max_steps: int | None,
        verify_timeout_s: int,
        max_graft_items: int,
        verification_degraded: bool = False,
        winner_outcomes: Sequence[_CommandOutcome] = (),
        verification_commands: Sequence[str] | None = None,
    ) -> tuple[str, list[str], list[ArenaGraftItem], bool]:
        if len(verdict.graft_items) > max_graft_items:
            raise CraftPause(
                node_name,
                f"ArenaVerdict proposed {len(verdict.graft_items)} graft_items, exceeding "
                f"max_graft_items={max_graft_items}",
                route="blocked",
                pause_kind="blocked",
            )
        active_grafts = list(verdict.graft_items)
        if not active_grafts:
            diff = capture_sandbox_diff(craft_handle, craft_baseline)
            changed = collect_sandbox_changes(craft_handle, craft_baseline)
            self._append_event(
                run_id=run_id,
                event_type="arena.grafted",
                actor="hephaestus:arena_graft",
                payload={
                    "skipped": True,
                    "winner_id": verdict.winner_id,
                    "graft_items": [],
                    "changed_paths": changed,
                    "diff_bytes": len(diff.encode("utf-8")),
                },
            )
            return diff, changed, [], verification_degraded

        def _fallback_to_winner(
            reason: str,
        ) -> tuple[str, list[str], list[ArenaGraftItem], bool]:
            pristine_diff = capture_sandbox_diff(craft_handle, craft_baseline)
            pristine_changed = collect_sandbox_changes(craft_handle, craft_baseline)
            self._append_event(
                run_id=run_id,
                event_type="arena.grafted",
                actor="hephaestus:arena_graft",
                payload={
                    "skipped": False,
                    "fallback_to_winner": True,
                    "graft_error": _trim_output(reason, 1000),
                    "winner_id": verdict.winner_id,
                    "graft_items": [],
                    "changed_paths": pristine_changed,
                    "diff_bytes": len(pristine_diff.encode("utf-8")),
                },
            )
            return pristine_diff, pristine_changed, [], verification_degraded

        # Run graft in an isolated staging worktree initialized from the winner so any error,
        # cancellation, DiffGate violation, or verification regression leaves craft_handle intact.
        graft_label = f"{run_id}-arena-graft"
        planned_graft = _planned_sandbox_handle(
            self.workspace_root,
            label=graft_label,
            sandbox_root=self.sandbox_root,
            is_git_worktree=resolved_base_sha is not None,
        )
        created_handles.append(("graft", planned_graft))
        graft_idx = len(created_handles) - 1
        try:
            graft_handle = self._create_arena_sandbox(
                label=graft_label,
                resolved_base_sha=resolved_base_sha,
                sandbox_source_root=sandbox_source_root,
            )
            created_handles[graft_idx] = ("graft", graft_handle)
            graft_baseline = snapshot_sandbox_state(graft_handle)
            save_sandbox_baseline(graft_handle, graft_baseline)

            graft_promoter = CraftStage(
                store=self.store,
                workspace_root=graft_handle.workspace_path,
                provider=self.provider,
                artifacts_root=self.artifacts_root,
                sandbox_root=self.sandbox_root,
                execution_drivers=self.execution_drivers,
                driver_registry=self.driver_registry,
                model_provider=self.model_provider,
                on_driver_handle=self.on_driver_handle,
                command_runner=self._run_command,
                allow_unsandboxed_repro=self._allow_unsandboxed_repro,
            )
            graft_promoter._promote_sandbox_to_workspace(
                winner_handle,
                winner_baseline,
                sketch,
                node_name=node_name,
            )
        except (
            TurnCancelledError,
            concurrent.futures.CancelledError,
            asyncio.CancelledError,
        ) as exc:
            raise CraftPause(
                node_name,
                f"Arena graft setup cancelled; winner craft sandbox preserved untouched: {exc}",
                route="blocked",
                pause_kind="blocked",
            ) from exc
        except CraftPause:
            raise
        except OSError as exc:
            raise CraftPause(
                node_name,
                f"Arena graft staging I/O failed ({type(exc).__name__}: {exc}); "
                "winner craft sandbox preserved untouched.",
                route="blocked",
                pause_kind="blocked",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - preserve winner sandbox on graft setup failure
            return _fallback_to_winner(
                f"Arena graft staging failed ({type(exc).__name__}: {exc}); "
                "winner craft sandbox preserved untouched."
            )

        winner_diff = capture_sandbox_diff(graft_handle, graft_baseline)
        source_blocks: list[str] = []
        seen_sources: set[str] = set()
        for item in active_grafts:
            if item.source_candidate_id in seen_sources:
                continue
            seen_sources.add(item.source_candidate_id)
            src_patch = _trim_output(
                candidate_diffs.get(item.source_candidate_id, ""),
                _MAX_GRAFT_DIFF_CHARS,
            )
            source_blocks.append(
                f"--- Source candidate {item.source_candidate_id} diff ---\n"
                f"```diff\n{src_patch}\n```"
            )
        graft_plan = _remap_host_workspace_paths(
            json.dumps(
                [item.model_dump(mode="json") for item in active_grafts],
                ensure_ascii=False,
                indent=2,
            ),
            self.workspace_root,
            graft_handle.workspace_path,
        )
        remapped_input = _remap_host_workspace_paths(
            raw_input, self.workspace_root, graft_handle.workspace_path
        )
        remapped_constraints = [
            _remap_host_workspace_paths(item, self.workspace_root, graft_handle.workspace_path)
            for item in constraints
        ]
        constraints_block = _format_constraints_block(remapped_constraints)
        worktree_boundary = _worktree_boundary_instruction(
            graft_handle.workspace_path, self.workspace_root
        )
        scope_note = (
            "without touching files outside write_scope"
            if strict_scope
            else "respecting forbidden_globs and keeping edits focused on the graft items"
        )
        system_prompt = _compose_system_prompt(
            "You are Hephaestus (Arena Graft Surgeon). The winning candidate's diff is "
            "already checked out in this sandbox. Apply ONLY the specified graft_items "
            f"from non-winning candidates cleanly without regressing the winner and {scope_note}."
            f"{worktree_boundary}",
            skill_refs,
        )
        scope_label = (
            "Authorized write_scope"
            if strict_scope
            else "Suggested write_scope (advisory; respect forbidden_globs)"
        )
        active_verification_commands = (
            list(rubric.verification_plan)
            if verification_commands is None
            else list(verification_commands)
        )
        user_prompt = (
            f"Sandbox Root (ALL reads, edits, and commands MUST stay inside this directory; "
            f"NEVER edit `{self.workspace_root}`): {graft_handle.workspace_path}\n"
            f"Winning candidate: {verdict.winner_id}\n\n"
            f"Goal:\n{remapped_input}{constraints_block}\n\n"
            f"{scope_label}: {json.dumps(sketch.write_scope)}\n"
            f"Forbidden globs: {json.dumps(rubric.forbidden_globs)}\n"
            f"Verification commands: {json.dumps(active_verification_commands)}\n\n"
            f"Graft items to apply:\n{graft_plan}\n\n"
            f"Current winning diff:\n```diff\n"
            f"{_trim_output(winner_diff, _MAX_GRAFT_DIFF_CHARS)}\n```\n\n"
            + "\n\n".join(source_blocks)
        )

        try:
            graft_outcome, _ = self._run_worker_turn(
                run_id=run_id,
                node_name=node_name,
                role="builder",
                actor="hephaestus:arena_graft",
                workspace_path=graft_handle.workspace_path,
                write_scope=sketch.write_scope,
                forbidden_globs=rubric.forbidden_globs,
                strict_scope=strict_scope,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_steps=max_steps,
                trace_name="graft",
            )
        except (
            TurnCancelledError,
            concurrent.futures.CancelledError,
            asyncio.CancelledError,
        ) as exc:
            raise CraftPause(
                node_name,
                f"Arena graft turn cancelled; winner craft sandbox preserved untouched: {exc}",
                route="blocked",
                pause_kind="blocked",
            ) from exc
        except CraftPause:
            raise
        except OSError as exc:
            raise CraftPause(
                node_name,
                f"Arena graft persistence failed ({type(exc).__name__}: {exc}); "
                "winner craft sandbox preserved untouched.",
                route="blocked",
                pause_kind="blocked",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - preserve winner sandbox on graft failure
            return _fallback_to_winner(
                f"Arena graft turn failed ({type(exc).__name__}: {exc}); "
                "winner craft sandbox preserved untouched."
            )

        if _is_cancelled_stop_reason(graft_outcome.stop_reason):
            raise CraftPause(
                node_name,
                f"Arena graft turn cancelled (stop_reason={graft_outcome.stop_reason!r}); "
                "winner craft sandbox preserved untouched.",
                route="blocked",
                pause_kind="blocked",
            )
        if not graft_outcome.completed:
            return _fallback_to_winner(
                f"Arena graft turn did not complete (stop_reason={graft_outcome.stop_reason!r}); "
                "winner craft sandbox preserved untouched."
            )

        cleanup_scope: Sequence[str] | None = sketch.write_scope if strict_scope else None
        clean_ephemeral_artifacts(graft_handle, graft_baseline, write_scope=cleanup_scope)
        gate_result = run_diff_gate(
            graft_handle,
            graft_baseline,
            allowed_write_scope=sketch.write_scope,
            forbidden_globs=rubric.forbidden_globs,
            strict_scope=strict_scope,
        )
        if gate_result.rejected:
            raise CraftPause(
                node_name,
                gate_result.rejection_message(),
                route="blocked",
                pause_kind="blocked",
            )
        verified, exit_code, excerpt, graft_outcomes = self._verify_candidate_sandbox(
            handle=graft_handle,
            commands=active_verification_commands,
            timeout_s=verify_timeout_s,
            node_name=node_name,
        )
        graft_still_degraded = verification_degraded
        if verified and exit_code == 0:
            graft_still_degraded = False
        elif not verification_degraded:
            return _fallback_to_winner(
                f"Arena graft failed verification (exit={exit_code}); "
                f"winner craft sandbox preserved untouched.\n{excerpt}"
            )
        else:
            # In degraded-verification mode, compare per-command outcomes and reject grafts that
            # regress any passing check or introduce a fatal syntax/import/collection error.
            regression = _degraded_graft_regressed(winner_outcomes, graft_outcomes)
            if regression is not None:
                return _fallback_to_winner(
                    f"Arena graft regressed degraded verification ({regression}); "
                    f"winner craft sandbox preserved untouched.\n{excerpt}"
                )
        clean_ephemeral_artifacts(graft_handle, graft_baseline, write_scope=cleanup_scope)
        post_gate = run_diff_gate(
            graft_handle,
            graft_baseline,
            allowed_write_scope=sketch.write_scope,
            forbidden_globs=rubric.forbidden_globs,
            strict_scope=strict_scope,
        )
        if post_gate.rejected:
            raise CraftPause(
                node_name,
                post_gate.rejection_message(),
                route="blocked",
                pause_kind="blocked",
            )
        if not post_gate.changed_paths:
            return _fallback_to_winner(
                "Arena graft reverted all winner changes; "
                "winner craft sandbox preserved untouched."
            )

        # Persist grafted.patch BEFORE mutating craft_handle so an artifact write failure
        # never leaves uncommitted graft changes in the winning craft sandbox.
        grafted_diff = capture_sandbox_diff(graft_handle, graft_baseline)
        patch_path = self._arena_dir(run_id) / "grafted.patch"
        try:
            patch_path.write_text(grafted_diff, encoding="utf-8")
        except OSError as exc:
            raise CraftPause(
                node_name,
                f"Failed to persist grafted.patch ({exc}); "
                "winner craft sandbox preserved untouched.",
                route="blocked",
                pause_kind="blocked",
            ) from exc

        # Graft passed DiffGate + verification + artifact write: transactionally commit.
        try:
            changed = _mirror_sandbox_changes(
                source_handle=graft_handle,
                target_handle=craft_handle,
                base_baseline=craft_baseline,
                allowed_write_scope=sketch.write_scope,
                forbidden_globs=rubric.forbidden_globs,
                node_name=node_name,
                strict_scope=strict_scope,
            )
        except BaseException:
            with contextlib.suppress(OSError):
                patch_path.unlink(missing_ok=True)
            raise
        self._append_event(
            run_id=run_id,
            event_type="arena.grafted",
            actor="hephaestus:arena_graft",
            payload={
                "skipped": False,
                "winner_id": verdict.winner_id,
                "graft_items": [item.model_dump(mode="json") for item in active_grafts],
                "changed_paths": changed,
                "diff_bytes": len(grafted_diff.encode("utf-8")),
                "verification_degraded": graft_still_degraded,
            },
        )
        return grafted_diff, changed, active_grafts, graft_still_degraded

    # ------------------------------------------------------------------ main composite primitive

    def _create_arena_sandbox(
        self,
        *,
        label: str,
        resolved_base_sha: str | None,
        sandbox_source_root: Path,
    ) -> SandboxHandle:
        """Create a sandbox locked to ``resolved_base_sha`` or a frozen snapshot directory."""
        if resolved_base_sha is not None:
            return create_sandbox(
                self.workspace_root,
                label=label,
                reuse=False,
                sandbox_root=self.sandbox_root,
                base_ref=resolved_base_sha,
            )
        effective_sandbox_root = (
            self.sandbox_root
            if self.sandbox_root is not None
            else (self.workspace_root / ".olympus" / "sandboxes")
        )
        copied = create_sandbox(
            sandbox_source_root,
            label=label,
            reuse=False,
            sandbox_root=effective_sandbox_root,
            base_ref=None,
            force_copy=True,
        )
        return SandboxHandle(
            repo_root=self.workspace_root,
            workspace_path=copied.workspace_path,
            base_commit=None,
            is_git_worktree=False,
        )

    def arena_race(
        self,
        *,
        run_id: str,
        raw_input: str,
        state: Mapping[str, Any],
        constraints: Sequence[str] = (),
        scope_paths: Sequence[str] = (),
        node_name: str = "arena_race",
        skill_refs: Sequence[str] = (),
        num_candidates: int = 2,
        candidate_roles: Sequence[str] | None = None,
        base_ref: str | None = None,
        strict_scope: bool = True,
        max_steps: int | None = None,
        verify_timeout_s: int = 120,
        max_graft_items: int = 2,
    ) -> dict[str, Any]:
        """Execute a full multi-worktree Arena competition, rubric judge, and graft."""
        if num_candidates < 2:
            raise ValueError(f"arena_race requires num_candidates >= 2, got {num_candidates}")
        effective_max_steps = _normalize_max_steps(max_steps)

        resolved_roles = (
            [r.strip() for r in candidate_roles if r.strip()]
            if candidate_roles
            else [f"arena_runner_{idx}" for idx in range(1, num_candidates + 1)]
        )
        if len(resolved_roles) < num_candidates:
            for idx in range(len(resolved_roles) + 1, num_candidates + 1):
                resolved_roles.append(f"arena_runner_{idx}")
        resolved_roles = resolved_roles[:num_candidates]

        effective_base_ref = (
            base_ref
            if base_ref is not None
            else (str(state["base_ref"]) if isinstance(state.get("base_ref"), str) else None)
        )
        try:
            resolved_base_sha = _resolve_git_base_commit(self.workspace_root, effective_base_ref)
        except ValueError as exc:
            raise CraftPause(
                node_name,
                str(exc),
                route="blocked",
                pause_kind="blocked",
            ) from exc

        evidence = self._craft._hydrate_model(run_id, state, "evidence_brief", EvidenceBrief)
        rubric, rubric_verification_degraded = self._resolve_rubric(
            run_id=run_id,
            raw_input=raw_input,
            state=state,
            evidence=evidence,
            constraints=constraints,
            scope_paths=scope_paths,
            node_name=node_name,
            skill_refs=skill_refs,
            max_steps=effective_max_steps,
            strict_scope=strict_scope,
        )
        effective_verification_commands: tuple[str, ...] = (
            () if rubric_verification_degraded else tuple(rubric.verification_plan)
        )
        arena_dir = self._arena_dir(run_id)
        for stale_name in ("candidates.json", "summary.json"):
            with contextlib.suppress(OSError):
                (arena_dir / stale_name).unlink(missing_ok=True)
        for stale_cand in arena_dir.glob("cand_*.json"):
            with contextlib.suppress(OSError):
                stale_cand.unlink(missing_ok=True)
        (arena_dir / "rubric.json").write_text(
            json.dumps(rubric.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._append_event(
            run_id=run_id,
            event_type="arena.started",
            actor="athena:arena",
            payload={
                "rubric_id": rubric.rubric_id,
                "criteria_ids": [item.criterion_id for item in rubric.criteria],
                "num_candidates": num_candidates,
                "candidate_roles": resolved_roles,
                "base_ref": effective_base_ref or "HEAD",
                "resolved_base_commit": resolved_base_sha,
                "write_scope": list(rubric.write_scope),
                "strict_scope": strict_scope,
                "max_steps": effective_max_steps,
                "verification_plan_degraded": rubric_verification_degraded,
            },
        )

        # Spawn all temporary candidate worktrees sequentially up front to avoid git lock races.
        candidate_slots: list[tuple[str, str, str, SandboxHandle, SandboxBaseline]] = []
        created_handles: list[tuple[str, SandboxHandle]] = []
        cleanup_statuses: dict[str, Literal["active", "cleaned", "cleanup_failed"]] = {}
        cleanup_errors: list[str] = []
        candidate_results: dict[str, ArenaCandidateResult] = {}
        candidate_diffs: dict[str, str] = {}
        candidate_outcomes: dict[str, list[_CommandOutcome]] = {}
        sandbox_source_root = self.workspace_root

        try:
            # When no commit SHA exists (unborn-HEAD git repo or non-git workspace), freeze one
            # immutable baseline snapshot directory so every candidate and craft sandbox sees the
            # exact same initial tree even if the host repo creates a commit mid-race.
            if resolved_base_sha is None:
                base_label = f"{run_id}-arena-base"
                planned_base = _planned_sandbox_handle(
                    self.workspace_root,
                    label=base_label,
                    sandbox_root=self.sandbox_root,
                    is_git_worktree=False,
                )
                created_handles.append(("base_snapshot", planned_base))
                base_dir = planned_base.workspace_path
                if base_dir.exists():
                    shutil.rmtree(base_dir)
                base_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(
                    self.workspace_root,
                    base_dir,
                    symlinks=True,
                    ignore=shutil.ignore_patterns(".git", ".venv", ".olympus", "__pycache__"),
                )
                sandbox_source_root = base_dir

            for idx in range(1, num_candidates + 1):
                cid = f"cand_{idx}"
                role = resolved_roles[idx - 1]
                hint = _strategy_hint_for_index(idx)
                label = f"{run_id}-arena-{cid}"
                # Register the target path BEFORE creation so mid-creation failures still clean up.
                planned = _planned_sandbox_handle(
                    self.workspace_root,
                    label=label,
                    sandbox_root=self.sandbox_root,
                    is_git_worktree=resolved_base_sha is not None,
                )
                created_handles.append((cid, planned))
                handle_idx = len(created_handles) - 1
                handle = self._create_arena_sandbox(
                    label=label,
                    resolved_base_sha=resolved_base_sha,
                    sandbox_source_root=sandbox_source_root,
                )
                created_handles[handle_idx] = (cid, handle)
                baseline = snapshot_sandbox_state(handle)
                save_sandbox_baseline(handle, baseline)
                candidate_slots.append((cid, role, hint, handle, baseline))

            # Execute candidate builds concurrently in their isolated worktrees, cancelling
            # any active siblings cleanly before teardown if a fatal error aborts the race.
            handle_group = _RaceHandleGroup(self.on_driver_handle)
            pool = ThreadPoolExecutor(max_workers=num_candidates)
            future_to_cid: dict[
                concurrent.futures.Future[
                    tuple[ArenaCandidateResult, str, list[_CommandOutcome]]
                ],
                str,
            ] = {}
            try:
                try:
                    for cid, role, hint, handle, baseline in candidate_slots:
                        future = pool.submit(
                            self._execute_candidate,
                            run_id=run_id,
                            node_name=node_name,
                            candidate_id=cid,
                            candidate_role=role,
                            strategy_hint=hint,
                            handle=handle,
                            baseline=baseline,
                            raw_input=raw_input,
                            constraints=constraints,
                            evidence=evidence,
                            rubric=rubric,
                            skill_refs=skill_refs,
                            strict_scope=strict_scope,
                            max_steps=effective_max_steps,
                            verify_timeout_s=verify_timeout_s,
                            verification_commands=effective_verification_commands,
                            handle_group=handle_group,
                        )
                        future_to_cid[future] = cid
                    for future in as_completed(future_to_cid):
                        cid = future_to_cid[future]
                        res, diff_text, cmd_outcomes = future.result()
                        candidate_results[cid] = res
                        candidate_diffs[cid] = diff_text
                        candidate_outcomes[cid] = cmd_outcomes
                except BaseException as exc:
                    handle_group.abort(f"arena_race_aborted:{type(exc).__name__}")
                    for pending in future_to_cid:
                        pending.cancel()
                    raise
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

            ordered_results = [candidate_results[cid] for cid, *_ in candidate_slots]
            verified_eligible_ids = [
                cand.candidate_id
                for cand in ordered_results
                if cand.status == "completed"
                and cand.diff_gate_passed
                and cand.verification_passed
                and cand.verification_exit_code == 0
                and bool(cand.changed_paths)
            ]
            verification_degraded = False
            if verified_eligible_ids:
                eligible_ids = verified_eligible_ids
            elif not strict_scope:
                eligible_ids = [
                    cand.candidate_id
                    for cand in ordered_results
                    if cand.status == "completed"
                    and cand.diff_gate_passed
                    and bool(cand.changed_paths)
                ]
                verification_degraded = bool(eligible_ids)
            else:
                eligible_ids = []
            if not eligible_ids:
                details = "; ".join(
                    f"{cand.candidate_id}={cand.status} "
                    f"(diff_gate={cand.diff_gate_passed}, "
                    f"verified={cand.verification_passed}, "
                    f"exit={cand.verification_exit_code}, "
                    f"{cand.error or 'no details'})"
                    for cand in ordered_results
                )
                raise CraftPause(
                    node_name,
                    f"No eligible arena candidates passed DiffGate and verification: {details}",
                    route="blocked",
                    pause_kind="blocked",
                )

            verdict = self._run_judge(
                run_id=run_id,
                node_name=node_name,
                raw_input=raw_input,
                rubric=rubric,
                candidates=ordered_results,
                candidate_diffs=candidate_diffs,
                eligible_ids=eligible_ids,
                skill_refs=skill_refs,
                max_steps=effective_max_steps,
                max_graft_items=max_graft_items,
                verification_degraded=verification_degraded,
            )

            winner_slot = next(
                slot for slot in candidate_slots if slot[0] == verdict.winner_id
            )
            _w_cid, _w_role, _w_hint, winner_handle, winner_baseline = winner_slot
            winner_result = candidate_results[verdict.winner_id]
            promoted_scope = _effective_promoted_write_scope(
                rubric.write_scope,
                winner_result.changed_paths,
                strict_scope=strict_scope,
            )

            # Synthesize canonical ArchitectSketch for atomic promotion + downstream hygiene/verify.
            sketch = ArchitectSketch(
                candidate_shapes=[
                    CandidateShape(
                        name=cand.candidate_id,
                        data_flow=cand.strategy_hint or cand.role,
                        tradeoffs=cand.diff_summary or cand.status,
                    )
                    for cand in ordered_results
                ],
                chosen_shape=verdict.winner_id,
                rationale=verdict.rationale,
                state_owners={"arena_winner": verdict.winner_id},
                write_scope=promoted_scope,
                forbidden_globs=list(rubric.forbidden_globs),
                blast_radius=f"Arena winner {verdict.winner_id} ({verdict.convergence_mode})",
                verification_plan=list(rubric.verification_plan),
            )

            # Create a clean craft sandbox locked at the exact same baseline; if any init step
            # (baseline snapshot/save or winner promotion) fails, immediately reclaim -craft.
            craft_handle: SandboxHandle | None = None
            try:
                craft_handle = self._create_arena_sandbox(
                    label=f"{run_id}-craft",
                    resolved_base_sha=resolved_base_sha,
                    sandbox_source_root=sandbox_source_root,
                )
                craft_baseline = snapshot_sandbox_state(craft_handle)
                save_sandbox_baseline(craft_handle, craft_baseline)

                # Reuse CraftStage's transactional atomic workspace promotion into craft sandbox.
                sandbox_promoter = CraftStage(
                    store=self.store,
                    workspace_root=craft_handle.workspace_path,
                    provider=self.provider,
                    artifacts_root=self.artifacts_root,
                    sandbox_root=self.sandbox_root,
                    execution_drivers=self.execution_drivers,
                    driver_registry=self.driver_registry,
                    model_provider=self.model_provider,
                    on_driver_handle=self.on_driver_handle,
                    command_runner=self._run_command,
                    allow_unsandboxed_repro=self._allow_unsandboxed_repro,
                )
                sandbox_promoter._promote_sandbox_to_workspace(
                    winner_handle,
                    winner_baseline,
                    sketch,
                    node_name=node_name,
                )
            except BaseException:
                if craft_handle is not None:
                    with contextlib.suppress(Exception):
                        remove_sandbox(craft_handle, strict=False)
                raise

            final_diff, final_changed, applied_grafts, final_verification_degraded = (
                self._apply_graft_turn(
                    run_id=run_id,
                    node_name=node_name,
                    raw_input=raw_input,
                    constraints=constraints,
                    rubric=rubric,
                    sketch=sketch,
                    verdict=verdict,
                    winner_handle=winner_handle,
                    winner_baseline=winner_baseline,
                    craft_handle=craft_handle,
                    craft_baseline=craft_baseline,
                    candidate_diffs=candidate_diffs,
                    created_handles=created_handles,
                    resolved_base_sha=resolved_base_sha,
                    sandbox_source_root=sandbox_source_root,
                    skill_refs=skill_refs,
                    strict_scope=strict_scope,
                    max_steps=effective_max_steps,
                    verify_timeout_s=verify_timeout_s,
                    max_graft_items=max_graft_items,
                    verification_degraded=verification_degraded,
                    winner_outcomes=candidate_outcomes.get(verdict.winner_id, ()),
                    verification_commands=effective_verification_commands,
                )
            )
            if not strict_scope:
                final_scope = _effective_promoted_write_scope(
                    sketch.write_scope,
                    final_changed,
                    strict_scope=False,
                )
                if final_scope != sketch.write_scope:
                    sketch = sketch.model_copy(update={"write_scope": final_scope})
        finally:
            # Persist candidate identity metadata only after blind judging finishes (or on abort).
            for cid, res in candidate_results.items():
                with contextlib.suppress(OSError):
                    (arena_dir / f"{cid}.json").write_text(
                        json.dumps(res.model_dump(mode="json"), ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            # Guaranteed strict sequential cleanup of every temporary candidate & graft worktree.
            for cid, handle in created_handles:
                try:
                    remove_sandbox(handle, strict=True)
                    cleanup_statuses[cid] = "cleaned"
                except Exception as exc:  # noqa: BLE001 - continue cleaning remaining worktrees
                    cleanup_statuses[cid] = "cleanup_failed"
                    cleanup_errors.append(f"{cid} ({handle.workspace_path}): {exc}")
                    self._append_event(
                        run_id=run_id,
                        event_type="arena.cleanup_failed",
                        actor=f"arena:{cid}",
                        payload={
                            "candidate_id": cid,
                            "workspace_path": str(handle.workspace_path),
                            "error": str(exc),
                        },
                    )

        finalized_candidates = [
            candidate_results[cid].model_copy(
                update={"worktree_status": cleanup_statuses.get(cid, "cleanup_failed")}
            )
            for cid, *_ in candidate_slots
        ]
        dumped_rubric = rubric.model_dump(mode="json")
        dumped_candidates = [cand.model_dump(mode="json") for cand in finalized_candidates]
        dumped_verdict = verdict.model_dump(mode="json")
        # When verification_degraded remains True under strict_scope=False (no candidate nor graft
        # exited 0 on the LLM-generated rubric check), omit architect_sketch so downstream
        # verify_surface (require_commands=False) validates DiffGate + workspace_diff and promotes
        # the blind-judged winner instead of discarding all work behind a hard gate.
        dumped_sketch: dict[str, Any] | None = (
            None if final_verification_degraded else sketch.model_dump(mode="json")
        )

        (arena_dir / "candidates.json").write_text(
            json.dumps(dumped_candidates, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if cleanup_errors:
            raise CraftPause(
                node_name,
                "Failed to clean up temporary arena worktree(s): " + "; ".join(cleanup_errors),
                route="blocked",
                pause_kind="blocked",
                state_updates={"arena_candidates": dumped_candidates},
            )
        (arena_dir / "summary.json").write_text(
            json.dumps(
                {
                    "rubric": dumped_rubric,
                    "candidates": dumped_candidates,
                    "verdict": dumped_verdict,
                    "applied_grafts": [item.model_dump(mode="json") for item in applied_grafts],
                    "changed_paths": final_changed,
                    "verification_degraded": final_verification_degraded,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (self._craft._craft_dir(run_id) / "diff.patch").write_text(final_diff, encoding="utf-8")
        self._craft._save_persisted(
            run_id,
            {
                "architect_sketch": dumped_sketch,
                "arena_rubric": dumped_rubric,
                "arena_candidates": dumped_candidates,
                "arena_verdict": dumped_verdict,
            },
        )
        return {
            "architect_sketch": dumped_sketch,
            "arena_rubric": dumped_rubric,
            "arena_candidates": dumped_candidates,
            "arena_verdict": dumped_verdict,
            "craft_diff": final_diff,
            "craft_changed_paths": final_changed,
            "route": "pass",
        }


__all__ = [
    "ArenaStage",
]
