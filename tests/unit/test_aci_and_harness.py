"""Unit tests for Poka-Yoke ACI tools, git worktree sandbox, and DiffGate."""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

import olympus.tools.aci as aci_module
from olympus.harness.diff_gate import evaluate_sandbox_changes, run_diff_gate
from olympus.harness.worktree import (
    absorb_verification_artifacts,
    capture_sandbox_diff,
    clean_ephemeral_artifacts,
    collect_sandbox_changes,
    create_sandbox,
    is_ephemeral_artifact,
    load_sandbox_baseline,
    remove_sandbox,
    save_sandbox_baseline,
    snapshot_sandbox_state,
    sync_upstream_files,
)
from olympus.tools.aci import (
    IGNORED_DIR_NAMES,
    WorkspacePolicy,
    WorkspaceToolkit,
    build_sandbox_env,
)


def test_aci_rejects_relative_and_escape_paths_and_enforces_write_scope(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    allowed_file = src_dir / "allowed.py"
    allowed_file.write_text("x = 1\n", encoding="utf-8")
    blocked_file = src_dir / "other.py"
    blocked_file.write_text("y = 2\n", encoding="utf-8")

    toolkit = WorkspaceToolkit(tmp_path, allowed_write_scope=["src/allowed.py"])

    # Relative path rejected with actionable hint containing workspace root
    rel_err = toolkit.execute("read_file", {"path": "src/allowed.py"})
    assert "Relative path" in rel_err
    assert str(tmp_path) in rel_err

    # Escape outside workspace rejected
    esc_err = toolkit.execute("read_file", {"path": "/etc/passwd"})
    assert "escapes workspace root" in esc_err

    # Out-of-scope write rejected
    scope_err = toolkit.execute(
        "write_file",
        {"path": str(blocked_file), "content": "y = 99\n"},
    )
    assert "outside allowed write_scope" in scope_err
    assert blocked_file.read_text(encoding="utf-8") == "y = 2\n"

    # In-scope edit succeeds
    ok = toolkit.execute(
        "edit_file",
        {"path": str(allowed_file), "target": "x = 1", "replacement": "x = 42"},
    )
    assert "1 replacement" in ok
    assert allowed_file.read_text(encoding="utf-8") == "x = 42\n"


def test_aci_read_only_hides_write_tools_and_truncates_with_hint(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_text("\n".join(f"line-{i}" for i in range(500)), encoding="utf-8")

    ro = WorkspaceToolkit(tmp_path, read_only=True, max_output_chars=300)
    names = [t.name for t in ro.tool_specs()]
    assert names == ["glob_files", "grep_files", "read_file"]

    out = ro.execute("read_file", {"path": str(big), "start_line": 1, "end_line": 200})
    assert "[TRUNCATED:" in out
    assert "start_line=" in out


def test_git_worktree_sandbox_isolates_changes_and_captures_diff(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    handle = create_sandbox(repo, label="task-1-a1")
    try:
        assert handle.is_git_worktree is True
        assert handle.base_commit is not None

        # Modify tracked + add untracked file inside sandbox only
        (handle.workspace_path / "app.py").write_text(
            "def f() -> int:\n    return 2\n", encoding="utf-8"
        )
        (handle.workspace_path / "new_mod.py").write_text("VAL = 9\n", encoding="utf-8")

        diff = capture_sandbox_diff(handle)
        assert "return 2" in diff
        assert "new_mod.py" in diff
        assert "VAL = 9" in diff
        # Main repo untouched
        assert "return 1" in (repo / "app.py").read_text(encoding="utf-8")
        assert not (repo / "new_mod.py").exists()
    finally:
        remove_sandbox(handle)
    assert not handle.workspace_path.exists()


def test_baseline_scoped_diff_only_emits_paths_mutated_since_baseline(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    handle = create_sandbox(repo, label="task-scope-a1")
    try:
        ws = handle.workspace_path
        # accepted_overlay-style files already exist before the pre-worker baseline
        (ws / "upstream.py").write_text("UPSTREAM = 1\n", encoding="utf-8")
        (ws / "stable.py").write_text("STABLE = True\n", encoding="utf-8")
        (ws / "old_name.py").write_text("RENAMED = True\n", encoding="utf-8")
        baseline = snapshot_sandbox_state(handle)

        (ws / "app.py").write_text("def f() -> int:\n    return 2\n", encoding="utf-8")
        (ws / "new_mod.py").write_text("VAL = 9\n", encoding="utf-8")
        (ws / "old_name.py").rename(ws / "renamed.py")
        (ws / "upstream.py").unlink()

        scoped = capture_sandbox_diff(handle, baseline)
        assert "return 2" in scoped
        assert "new_mod.py" in scoped and "VAL = 9" in scoped
        assert "rename from old_name.py" in scoped
        assert "rename to renamed.py" in scoped
        assert "deleted file mode" in scoped
        assert "upstream.py" in scoped
        assert "stable.py" not in scoped
        assert "STABLE = True" not in scoped

        unscoped = capture_sandbox_diff(handle)
        assert "stable.py" in unscoped and "STABLE = True" in unscoped
    finally:
        remove_sandbox(handle)


def _init_git_repo(root: Path) -> Path:
    repo = (root / "repo").resolve()
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def test_build_sandbox_env_isolates_temp_dirs_outside_the_git_worktree(
    tmp_path: Path,
) -> None:
    repo = _init_git_repo(tmp_path)
    handle = create_sandbox(repo, label="task-tmp")
    expected = repo / ".olympus" / "sandbox_tmp" / "task-tmp"
    try:
        envs = (
            build_sandbox_env(handle.workspace_path, host_root=repo),
            build_sandbox_env(handle.workspace_path),
        )
        for env in envs:
            for name in ("TMPDIR", "TEMP", "TMP", "SQLITE_TMPDIR"):
                assert env[name] == str(expected)
            assert expected.is_dir()
            assert not expected.is_relative_to(handle.workspace_path)
    finally:
        remove_sandbox(handle)
    assert not expected.exists()
    assert not handle.workspace_path.exists()


def test_retained_sandbox_reuses_work_and_original_baseline(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    first = create_sandbox(repo, label="task-retain")
    assert first.reused is False
    baseline = snapshot_sandbox_state(first)
    save_sandbox_baseline(first, baseline)
    (first.workspace_path / "feature.py").write_text("FLAG = True\n", encoding="utf-8")
    (first.workspace_path / "scratch.db").write_text("stray\n", encoding="utf-8")
    try:
        reused = create_sandbox(repo, label="task-retain", reuse=True)
        assert reused.reused is True
        assert reused.workspace_path == first.workspace_path
        assert (reused.workspace_path / "feature.py").read_text(encoding="utf-8") == "FLAG = True\n"
        assert load_sandbox_baseline(reused) == baseline
        assert collect_sandbox_changes(reused, baseline) == ["feature.py", "scratch.db"]
        remove_sandbox(reused)
        assert not first.workspace_path.exists()
        assert load_sandbox_baseline(first) is None

        fresh = create_sandbox(repo, label="task-retain")
        try:
            assert fresh.reused is False
            assert not (fresh.workspace_path / "feature.py").exists()
        finally:
            remove_sandbox(fresh)
    finally:
        if first.workspace_path.exists():
            remove_sandbox(first)


def test_sync_upstream_files_updates_only_synced_baseline_entries(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    handle = create_sandbox(repo, label="task-sync")
    try:
        ws = handle.workspace_path
        (ws / "shared.py").write_text("VALUE = 1\n", encoding="utf-8")
        baseline = snapshot_sandbox_state(handle)
        (ws / "feature.py").write_text("FLAG = True\n", encoding="utf-8")
        overlay = tmp_path / "overlay"
        overlay.mkdir()
        (overlay / "shared.py").write_text("VALUE = 2\n", encoding="utf-8")
        (overlay / "feature.py").write_text("UPSTREAM = True\n", encoding="utf-8")
        (overlay / "new_upstream.py").write_text("NEW = True\n", encoding="utf-8")

        synced = sync_upstream_files(handle, overlay, baseline, write_scope=["feature.py"])

        assert (ws / "shared.py").read_text(encoding="utf-8") == "VALUE = 2\n"
        assert (ws / "feature.py").read_text(encoding="utf-8") == "FLAG = True\n"
        assert (ws / "new_upstream.py").read_text(encoding="utf-8") == "NEW = True\n"
        assert collect_sandbox_changes(handle, synced) == ["feature.py"]
        assert collect_sandbox_changes(handle, baseline) == [
            "feature.py",
            "new_upstream.py",
            "shared.py",
        ]
    finally:
        remove_sandbox(handle)


def test_absorb_verification_artifacts_hides_only_out_of_scope_side_effects(
    tmp_path: Path,
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "contract.txt").write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "add", "contract.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add contract"], cwd=repo, check=True)
    handle = create_sandbox(repo, label="task-checks")
    try:
        ws = handle.workspace_path
        baseline = snapshot_sandbox_state(handle)
        (ws / "feature.py").write_text("FLAG = True\n", encoding="utf-8")
        (ws / "check-ran.txt").write_text("ran\n", encoding="utf-8")
        (ws / "contract.txt").write_text("", encoding="utf-8")

        absorbed = absorb_verification_artifacts(handle, baseline, write_scope=["feature.py"])

        assert collect_sandbox_changes(handle, absorbed) == ["contract.txt", "feature.py"]
    finally:
        remove_sandbox(handle)


def test_ephemeral_artifact_patterns_cover_conservative_junk_only() -> None:
    for rel in (
        "feature.py.backup",
        "pkg/module.bak",
        "notes.orig",
        "scratch.tmp",
        "notes.txt~",
        ".notes.swp",
        ".DS_Store",
        "pkg/__pycache__/mod.cpython-313.pyc",
        "mod.pyc",
        ".pytest_cache/CACHEDIR.TAG",
    ):
        assert is_ephemeral_artifact(rel) is True, rel
    for rel in ("feature.py", "docs/notes.md", "pkg/__init__.py", "src/rogue.py"):
        assert is_ephemeral_artifact(rel) is False, rel


def test_clean_ephemeral_artifacts_removes_only_new_untracked_junk(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "legacy.bak").write_text("tracked\n", encoding="utf-8")
    subprocess.run(["git", "add", "legacy.bak"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "tracked junk-like file"], cwd=repo, check=True)
    handle = create_sandbox(repo, label="task-junk")
    try:
        ws = handle.workspace_path
        (ws / "existing.tmp").write_text("pre-existing\n", encoding="utf-8")
        baseline = snapshot_sandbox_state(handle)

        (ws / "feature.py").write_text("FLAG = True\n", encoding="utf-8")
        (ws / "feature.py.backup").write_text("old\n", encoding="utf-8")
        (ws / "notes.txt~").write_text("old\n", encoding="utf-8")
        (ws / "pkg" / "__pycache__").mkdir(parents=True)
        (ws / "pkg" / "__pycache__" / "mod.cpython-313.pyc").write_text("x", encoding="utf-8")
        (ws / ".pytest_cache").mkdir()
        (ws / ".pytest_cache" / "CACHEDIR.TAG").write_text("x", encoding="utf-8")
        (ws / "legacy.bak").write_text("tracked-mod\n", encoding="utf-8")

        removed = clean_ephemeral_artifacts(handle, baseline)

        assert removed == [
            ".pytest_cache/CACHEDIR.TAG",
            "feature.py.backup",
            "notes.txt~",
            "pkg/__pycache__/mod.cpython-313.pyc",
        ]
        assert not (ws / "feature.py.backup").exists()
        assert not (ws / "pkg" / "__pycache__" / "mod.cpython-313.pyc").exists()
        assert (ws / "feature.py").is_file()
        assert (ws / "existing.tmp").read_text(encoding="utf-8") == "pre-existing\n"
        assert (ws / "legacy.bak").read_text(encoding="utf-8") == "tracked-mod\n"
        assert collect_sandbox_changes(handle, baseline) == ["feature.py", "legacy.bak"]
    finally:
        remove_sandbox(handle)


def test_diff_gate_strict_scope_separates_forbidden_from_expected_scope(tmp_path: Path) -> None:
    changed = ["feature.py", "pkg/__init__.py", "contracts/api.py"]

    strict = evaluate_sandbox_changes(
        changed,
        allowed_write_scope=["feature.py"],
        forbidden_globs=["contracts/"],
    )
    assert strict.rejected is True
    assert [(v.path, v.reason) for v in strict.violations] == [
        ("contracts/api.py", "forbidden"),
        ("pkg/__init__.py", "outside_write_scope"),
    ]
    assert strict.advisory_out_of_scope == ()
    assert strict.strict_scope is True

    advisory = evaluate_sandbox_changes(
        changed,
        allowed_write_scope=["feature.py"],
        forbidden_globs=["contracts/"],
        strict_scope=False,
    )
    assert advisory.rejected is True
    assert [(v.path, v.reason) for v in advisory.violations] == [("contracts/api.py", "forbidden")]
    assert advisory.advisory_out_of_scope == ("pkg/__init__.py",)
    assert advisory.strict_scope is False
    assert "pkg/__init__.py" in advisory.rejection_message()

    repo = _init_git_repo(tmp_path)
    handle = create_sandbox(repo, label="task-gate")
    try:
        ws = handle.workspace_path
        (ws / "pkg").mkdir()
        baseline = snapshot_sandbox_state(handle)
        (ws / "feature.py").write_text("FLAG = True\n", encoding="utf-8")
        (ws / "pkg" / "__init__.py").write_text("FLAG = True\n", encoding="utf-8")
        relaxed = run_diff_gate(
            handle,
            baseline,
            allowed_write_scope=["feature.py"],
            forbidden_globs=[],
            strict_scope=False,
        )
        assert relaxed.rejected is False
        assert relaxed.advisory_out_of_scope == ("pkg/__init__.py",)
        strict_gate = run_diff_gate(
            handle,
            baseline,
            allowed_write_scope=["feature.py"],
            forbidden_globs=[],
        )
        assert strict_gate.rejected is True
        assert strict_gate.rejection_message().count("outside authorized write_scope") == 1
    finally:
        remove_sandbox(handle)


def test_sync_upstream_files_never_overwrites_worker_deletion_of_tracked_file(
    tmp_path: Path,
) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / "upstream.txt").write_text("original\n", encoding="utf-8")
    subprocess.run(["git", "add", "upstream.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add upstream"], cwd=repo, check=True)
    handle = create_sandbox(repo, label="task-del")
    try:
        ws = handle.workspace_path
        baseline = snapshot_sandbox_state(handle)
        save_sandbox_baseline(handle, baseline)
        (ws / "upstream.txt").unlink()
        overlay = tmp_path / "overlay"
        overlay.mkdir()
        (overlay / "upstream.txt").write_text("accepted later\n", encoding="utf-8")

        reopened = create_sandbox(repo, label="task-del", reuse=True)
        loaded = load_sandbox_baseline(reopened)
        assert loaded is not None
        synced = sync_upstream_files(reopened, overlay, loaded, write_scope=["feature.py"])

        assert not (ws / "upstream.txt").exists()
        assert collect_sandbox_changes(reopened, synced) == ["upstream.txt"]
    finally:
        remove_sandbox(handle)


def test_capture_sandbox_diff_handles_nongit_binary_and_reverted_overlay(
    tmp_path: Path,
) -> None:
    nongit_root = tmp_path / "plain"
    nongit_root.mkdir()
    nongit_handle = create_sandbox(nongit_root, label="plain-diff")
    try:
        nongit_baseline = snapshot_sandbox_state(nongit_handle)
        (nongit_handle.workspace_path / "feature.txt").write_text("hello\n", encoding="utf-8")
        nongit_diff = capture_sandbox_diff(nongit_handle, nongit_baseline)
        assert "feature.txt" in nongit_diff
        assert "+hello" in nongit_diff
    finally:
        remove_sandbox(nongit_handle)

    repo = _init_git_repo(tmp_path)
    (repo / "tracked.txt").write_text("HEAD\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add tracked"], cwd=repo, check=True)
    handle = create_sandbox(repo, label="git-diff-edge")
    try:
        ws = handle.workspace_path
        (ws / "tracked.txt").write_text("accepted overlay\n", encoding="utf-8")
        baseline = snapshot_sandbox_state(handle)
        (ws / "tracked.txt").write_text("HEAD\n", encoding="utf-8")
        (ws / "binary.dat").write_bytes(b"\x00\xff\x01")
        (ws / "added.txt").write_text("hello\n", encoding="utf-8")

        diff = capture_sandbox_diff(handle, baseline)
        assert "tracked.txt" in diff
        assert "GIT binary patch" in diff
        assert "@@ -0,0 +1 @@" in diff
    finally:
        remove_sandbox(handle)


def test_workspace_policy_authorizes_posix_scopes_and_rejects_escapes(tmp_path: Path) -> None:
    workspace = (tmp_path / "ws").resolve()
    workspace.mkdir()

    policy = WorkspacePolicy(
        workspace_root=workspace,
        allowed_write_scope=["src/allowed.py", "docs/", "pkg/*"],
    )

    # Absolute paths inside the workspace root normalize to repo-relative form.
    assert policy.authorize_tool("write_file", {"path": str(workspace / "src/allowed.py")}) == (
        True,
        "",
    )
    # Relative and "./"-prefixed paths cover directory prefixes and globs.
    assert policy.authorize_tool("write_file", {"path": "./docs/nested/x.md"}) == (True, "")
    assert policy.authorize_tool("write_file", {"path": "pkg/sub/mod.py"}) == (True, "")
    assert policy.authorize_tool("read_file", {"path": "anything/outside.txt"}) == (True, "")

    allowed, reason = policy.authorize_tool("write_file", {"path": "src/other.py"})
    assert allowed is False
    assert "outside authorized write_scope" in reason

    allowed, reason = policy.authorize_tool("write_file", {"path": "/etc/passwd"})
    assert allowed is False
    assert "escapes workspace root" in reason

    allowed, reason = policy.authorize_tool("write_file", {"path": "../escape.py"})
    assert allowed is False
    assert ".." in reason

    # Symlink escapes are rejected for both absolute and relative spellings.
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "link").symlink_to(outside, target_is_directory=True)
    for raw in (str(workspace / "link" / "escape.txt"), "link/escape.txt"):
        allowed, reason = policy.authorize_tool("write_file", {"path": raw})
        assert allowed is False
        assert "escapes workspace root" in reason


def test_workspace_policy_forbidden_scope_blocks_shared_contracts(tmp_path: Path) -> None:
    workspace = tmp_path.resolve()
    policy = WorkspacePolicy(
        workspace_root=workspace,
        allowed_write_scope=["src/"],
        forbidden_write_scope=["src/contracts/", "src/generated/*.json"],
    )
    assert policy.authorize_tool("write_file", {"path": "src/api/app.py"}) == (True, "")
    for target in ("src/contracts/dto.py", str(workspace / "src/contracts/dto.py")):
        allowed, reason = policy.authorize_tool("write_file", {"path": target})
        assert allowed is False
        assert "read-only shared contract path" in reason
    allowed, reason = policy.authorize_tool("write_file", {"path": "src/generated/schema.json"})
    assert allowed is False
    assert "read-only shared contract path" in reason


def test_workspace_policy_gates_run_bash_on_writable_scope(tmp_path: Path) -> None:
    assert frozenset({"read_file", "glob_files", "grep_files"}) == WorkspacePolicy.READ_ONLY_TOOLS
    assert "run_bash" not in WorkspacePolicy.READ_ONLY_TOOLS
    assert frozenset({"write_file", "edit_file"}) == WorkspacePolicy.WRITE_TOOLS

    denied = WorkspacePolicy(workspace_root=tmp_path, allowed_write_scope=[])
    assert denied.authorize_tool("run_bash", {"command": "ls"}) == (
        False,
        "No write_scope authorized for this worker.",
    )
    assert denied.authorize_tool("write_file", {"path": "x.py"}) == (
        False,
        "No write_scope authorized for this worker.",
    )
    assert denied.authorize_tool("grep_files", {"pattern": "x"}) == (True, "")

    read_only = WorkspacePolicy(
        workspace_root=tmp_path, read_only=True, allowed_write_scope=["src/"]
    )
    allowed, reason = read_only.authorize_tool("run_bash", {"command": "ls"})
    assert allowed is False
    assert "read-only" in reason
    assert read_only.authorize_tool("read_file", {"path": "src/x.py"}) == (True, "")

    assert WorkspacePolicy(
        workspace_root=tmp_path, allowed_write_scope=["src/"]
    ).authorize_tool("run_bash", {"command": "ls"}) == (True, "")
    assert WorkspacePolicy(workspace_root=tmp_path).authorize_tool(
        "run_bash", {"command": "ls"}
    ) == (True, "")

    unknown = WorkspacePolicy(workspace_root=tmp_path, allowed_write_scope=["src/"])
    assert unknown.authorize_tool("submit_plan", {}) == (
        False,
        "Tool 'submit_plan' is not authorized for this worker.",
    )


def test_workspace_toolkit_shares_one_policy_with_its_hook(tmp_path: Path) -> None:
    workspace = tmp_path.resolve()
    toolkit = WorkspaceToolkit(
        workspace,
        allowed_write_scope=["docs/"],
        forbidden_write_scope=["docs/locked/"],
    )
    assert toolkit.policy.workspace_root == workspace
    assert toolkit.policy.allowed_write_scope == ("docs/",)
    assert toolkit.policy.forbidden_write_scope == ("docs/locked/",)

    hook = toolkit.as_pre_tool_hook()
    assert hook("write_file", {"path": "docs/guide.md"}) == (True, "")
    allowed, reason = hook("write_file", {"path": "docs/locked/secret.md"})
    assert allowed is False
    assert "read-only shared contract path" in reason

    # The handler enforces the exact same policy, not only the loop hook.
    err = toolkit.execute(
        "write_file", {"path": str(workspace / "docs/locked/secret.md"), "content": "x"}
    )
    assert "read-only shared contract path" in err
    assert not (workspace / "docs/locked/secret.md").exists()

    ok = toolkit.execute(
        "write_file", {"path": str(workspace / "docs/guide.md"), "content": "hello"}
    )
    assert "Wrote 5 chars" in ok
    assert (workspace / "docs/guide.md").read_text(encoding="utf-8") == "hello"


def test_workspace_toolkit_uses_injected_env_builder(tmp_path: Path) -> None:
    calls: list[tuple[Path, Path]] = []

    def fake_env(workspace: Path, env_root: Path) -> dict[str, str]:
        calls.append((workspace, env_root))
        return dict(os.environ)

    workspace = tmp_path.resolve()
    toolkit = WorkspaceToolkit(workspace, env_builder=fake_env)
    out = toolkit.execute("run_bash", {"command": "printf ok"})
    assert "ok" in out
    assert calls == [(workspace, workspace)]


def test_tools_aci_has_no_harness_imports_and_worktree_reexports_env_builder() -> None:
    aci_path = Path(aci_module.__file__).resolve()
    tree = ast.parse(aci_path.read_text(encoding="utf-8"))
    harness_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("olympus.harness"):
            harness_imports.append(node.module or "")
        elif isinstance(node, ast.Import):
            harness_imports.extend(
                alias.name for alias in node.names if alias.name.startswith("olympus.harness")
            )
    assert harness_imports == []

    from olympus.harness.worktree import build_sandbox_env as worktree_env

    assert worktree_env is build_sandbox_env
    assert ".olympus" in IGNORED_DIR_NAMES


def test_clean_runtime_artifacts_preserves_scope_and_existing_paths(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path)
    (repo / ".gitignore").write_text("data/existing.db\n", encoding="utf-8")
    (repo / "tracked.db").write_text("tracked", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "tracked.db"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "runtime fixtures"], cwd=repo, check=True)
    handle = create_sandbox(repo, label="runtime")
    try:
        ws = handle.workspace_path
        (ws / "data" / "uploads").mkdir(parents=True)
        (ws / "existing-dir").mkdir()
        (ws / "data" / "existing.db").write_text("pre-existing", encoding="utf-8")
        baseline = snapshot_sandbox_state(handle)
        runtime_files = [
            "data/blacknote.db",
            "data/blacknote.db-wal",
            "data/uploads/nested/sample.png",
            "existing-dir/output.sqlite3",
            "existing-dir/output.sqlite3-journal",
            "scratch/debug.log",
            "scratch/rollback.sqlite-journal",
        ]
        for rel in [*runtime_files, "scoped.db", "data/uploads/config.json", "data/hack.py"]:
            path = ws / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("worker output", encoding="utf-8")
        (ws / "tracked.db").write_text("changed", encoding="utf-8")
        # A path staged by the worker is now tracked, even though it was absent at HEAD.
        (ws / "staged.db").write_text("staged", encoding="utf-8")
        subprocess.run(["git", "add", "staged.db"], cwd=ws, check=True)

        assert clean_ephemeral_artifacts(handle, baseline) == []
        assert clean_ephemeral_artifacts(
            handle, baseline, write_scope=["scoped.db"]
        ) == runtime_files
        assert (ws / "data" / "existing.db").read_text(encoding="utf-8") == "pre-existing"
        assert list((ws / "existing-dir").iterdir()) == []
        assert not (ws / "data" / "uploads" / "nested").exists()
        assert not (ws / "scratch").exists()
        assert (ws / "scoped.db").read_text(encoding="utf-8") == "worker output"
        gate = run_diff_gate(
            handle, baseline, allowed_write_scope=["scoped.db"], forbidden_globs=[]
        )
        assert [item.path for item in gate.violations] == [
            "data/hack.py", "data/uploads/config.json", "staged.db", "tracked.db",
        ]
    finally:
        remove_sandbox(handle)


def test_clean_runtime_artifacts_skips_legacy_and_incomplete_baselines(tmp_path: Path) -> None:
    from olympus.harness.worktree import SandboxBaseline

    repo = _init_git_repo(tmp_path)
    (repo / ".gitignore").write_text("existing.db\ncache/\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "ignore fixtures"], cwd=repo, check=True)
    handle = create_sandbox(repo, label="legacy-and-incomplete")
    ws = handle.workspace_path
    locked = ws / "cache"
    try:
        (ws / "existing.db").write_text("legacy", encoding="utf-8")
        legacy = SandboxBaseline(
            is_git=True,
            entries=(),
            base_commit=handle.base_commit,
            preexisting_ephemeral=(),
            preexisting_dirs=None,
        )
        (ws / "junk.tmp").write_text("tmp", encoding="utf-8")
        assert clean_ephemeral_artifacts(handle, legacy, write_scope=["feature.py"]) == ["junk.tmp"]
        assert (ws / "existing.db").read_text(encoding="utf-8") == "legacy"

        if os.geteuid() != 0:
            nested = locked / "existing-dir"
            nested.mkdir(parents=True)
            (nested / "existing.db").write_text("locked-existing", encoding="utf-8")
            locked.chmod(0o000)
            try:
                incomplete = snapshot_sandbox_state(handle)
            finally:
                locked.chmod(0o755)
            assert incomplete.preexisting_dirs is None
            (nested / "new.db").write_text("new", encoding="utf-8")
            assert clean_ephemeral_artifacts(handle, incomplete, write_scope=["feature.py"]) == []
            assert (nested / "existing.db").read_text(encoding="utf-8") == "locked-existing"
            assert nested.is_dir()

            git_dir_proc = subprocess.run(
                ["git", "rev-parse", "--git-dir"],
                cwd=ws,
                capture_output=True,
                text=True,
                check=True,
            )
            index_path = Path(git_dir_proc.stdout.strip())
            if not index_path.is_absolute():
                index_path = ws / index_path
            index_file = index_path / "index"
            index_file.chmod(0o000)
            try:
                index_fallback = snapshot_sandbox_state(handle)
            finally:
                index_file.chmod(0o644)
            assert index_fallback.preexisting_dirs is None
            assert clean_ephemeral_artifacts(
                handle, index_fallback, write_scope=["feature.py"]
            ) == []
    finally:
        if locked.exists():
            locked.chmod(0o755)
        remove_sandbox(handle)


def test_clean_ephemeral_artifacts_preserves_preexisting_gitignored_files(tmp_path: Path) -> None:
    from olympus.harness.worktree import (
        clean_ephemeral_artifacts,
        create_sandbox,
        remove_sandbox,
        snapshot_sandbox_state,
    )

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True
    )
    sandbox = create_sandbox(tmp_path, label="gitignored-ephemeral")
    try:
        (sandbox.workspace_path / "existing.tmp").write_text("preexisting", encoding="utf-8")
        baseline = snapshot_sandbox_state(sandbox)
        (sandbox.workspace_path / "fresh.tmp").write_text("fresh", encoding="utf-8")
        removed = clean_ephemeral_artifacts(sandbox, baseline)
        assert removed == ["fresh.tmp"]
        assert (sandbox.workspace_path / "existing.tmp").exists()
        assert not (sandbox.workspace_path / "fresh.tmp").exists()
    finally:
        remove_sandbox(sandbox)


def test_harness_parsing_extracts_fenced_json_and_strips_schema_meta_keys() -> None:
    from pydantic import BaseModel

    from olympus.harness.parsing import (
        extract_json_payload,
        parse_model_json,
        strip_schema_meta_keys,
    )

    class _Item(BaseModel):
        name: str
        count: int

    raw = (
        'Here is the output:\n```json\n'
        '{"$schema": "https://example.com/s", "name": "alpha", "count": 3}\n'
        "```\n"
    )
    assert extract_json_payload(raw).startswith("{")
    assert strip_schema_meta_keys({"$defs": {}, "$schema": "https://example.com", "name": "x"}) == {
        "name": "x"
    }
    parsed = parse_model_json(raw, _Item)
    assert parsed == _Item(name="alpha", count=3)
