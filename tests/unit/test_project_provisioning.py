"""Behavior-driven tests for project provisioning rules, rollback, isolation, and state dir."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import pytest

from olympus.core.contracts import RunStatus
from olympus.core.global_store import ProjectConflictError
from olympus.core.provisioning_rules import (
    RESERVED_SLUGS,
    ProvisioningValidationError,
    resolve_allowed_roots,
    slugify_project_name,
    validate_project_create_target,
    validate_project_register_target,
    validate_project_slug,
)
from olympus.core.store import RunStore
from olympus.session.provisioning import ProjectProvisioner, ProjectProvisionError
from olympus.session.runner import resolve_state_dir


def _set_run_status(db_path: Path, run_id: str, status: RunStatus) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status.value, run_id))
        conn.commit()
    finally:
        conn.close()


def test_slug_validation_and_slugify() -> None:
    assert slugify_project_name("My Cool App 2!") == "my-cool-app-2"
    assert validate_project_slug("alpha-1") == "alpha-1"

    for reserved in RESERVED_SLUGS:
        with pytest.raises(ProvisioningValidationError):
            validate_project_slug(reserved)

    for bad in ("", " Upper", "../escape", "a/b", "a\\b", "-leading", "a" * 64):
        with pytest.raises(ProvisioningValidationError):
            validate_project_slug(bad)


def test_resolve_allowed_roots_precedence(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"

    # Explicit list wins over env and defaults
    assert resolve_allowed_roots(
        configured_roots=[root_a, root_b, root_a],
        env={"OLYMPUS_PROJECT_ROOTS": str(tmp_path / "ignored")},
        home_dir=fake_home,
    ) == [root_a.resolve(), root_b.resolve()]

    # OLYMPUS_PROJECT_ROOTS wins over defaults
    assert resolve_allowed_roots(
        env={"OLYMPUS_PROJECT_ROOTS": f"{root_a}{os.pathsep}{root_b}"},
        home_dir=fake_home,
    ) == [root_a.resolve(), root_b.resolve()]

    # Default includes olympus-projects only when cxprojects absent
    assert resolve_allowed_roots(env={}, home_dir=fake_home) == [
        (fake_home / "olympus-projects").resolve()
    ]
    (fake_home / "cxprojects").mkdir()
    assert resolve_allowed_roots(env={}, home_dir=fake_home) == [
        (fake_home / "olympus-projects").resolve(),
        (fake_home / "cxprojects").resolve(),
    ]


def test_security_controls_for_create_and_register(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "allowed"
    disallowed = tmp_path / "disallowed"
    allowed.mkdir()
    disallowed.mkdir()

    # Whitelist allow
    ok_dest = validate_project_create_target(
        parent_dir=allowed,
        slug="good-app",
        allowed_roots=[allowed],
        olympus_home=home,
        existing_project_roots=[],
    )
    assert ok_dest == (allowed / "good-app").resolve()

    # Whitelist reject outside allowed_roots
    with pytest.raises(ProvisioningValidationError):
        validate_project_create_target(
            parent_dir=disallowed,
            slug="outside-app",
            allowed_roots=[allowed],
            olympus_home=home,
            existing_project_roots=[],
        )

    # Symlink parent_dir rejected even when pointing inside allowed_roots
    real_sub = allowed / "real-sub"
    real_sub.mkdir()
    symlink_parent = allowed / "link-parent"
    symlink_parent.symlink_to(real_sub)
    with pytest.raises(ProvisioningValidationError):
        validate_project_create_target(
            parent_dir=symlink_parent,
            slug="child",
            allowed_roots=[allowed],
            olympus_home=home,
            existing_project_roots=[],
        )

    # Symlink destination rejected BEFORE resolve()
    outside_target = disallowed / "escaped-target"
    outside_target.mkdir()
    symlink_dest = allowed / "symlink-app"
    symlink_dest.symlink_to(outside_target)
    with pytest.raises(ProvisioningValidationError):
        validate_project_create_target(
            parent_dir=allowed,
            slug="symlink-app",
            allowed_roots=[allowed],
            olympus_home=home,
            existing_project_roots=[],
        )

    # Traversal slug rejected
    with pytest.raises(ProvisioningValidationError):
        validate_project_create_target(
            parent_dir=allowed,
            slug="../escape",
            allowed_roots=[allowed],
            olympus_home=home,
            existing_project_roots=[],
        )

    # Inside olympus_home rejected
    home_sub = home / "projects"
    home_sub.mkdir(parents=True)
    with pytest.raises(ProvisioningValidationError):
        validate_project_create_target(
            parent_dir=home_sub,
            slug="nested-home",
            allowed_roots=[home, allowed],
            olympus_home=home,
            existing_project_roots=[],
        )

    # Sensitive roots rejected
    for sensitive in (Path("/"), Path("/etc"), Path.home()):
        with pytest.raises(ProvisioningValidationError):
            validate_project_register_target(
                root_path=sensitive,
                olympus_home=home,
                existing_project_roots=[],
            )

    # Symlink escaping to sensitive root rejected on register
    etc_link = tmp_path / "etc-link"
    etc_link.symlink_to(Path("/etc"))
    with pytest.raises(ProvisioningValidationError):
        validate_project_register_target(
            root_path=etc_link,
            olympus_home=home,
            existing_project_roots=[],
        )

    # Nested inside or enclosing an existing project rejected
    existing_proj = allowed / "existing-proj"
    existing_child = existing_proj / "sub"
    existing_child.mkdir(parents=True)
    with pytest.raises(ProvisioningValidationError):
        validate_project_create_target(
            parent_dir=existing_proj,
            slug="sub-proj",
            allowed_roots=[allowed],
            olympus_home=home,
            existing_project_roots=[existing_proj],
        )
    with pytest.raises(ProvisioningValidationError):
        validate_project_register_target(
            root_path=allowed,
            olympus_home=home,
            existing_project_roots=[existing_proj],
        )
    with pytest.raises(ProvisioningValidationError):
        validate_project_register_target(
            root_path=existing_child,
            olympus_home=home,
            existing_project_roots=[existing_proj],
        )
    # Exact match allowed on register for idempotency
    assert (
        validate_project_register_target(
            root_path=existing_proj,
            olympus_home=home,
            existing_project_roots=[existing_proj],
        )
        == existing_proj.resolve()
    )


def test_create_project_refuses_non_empty_dir_and_enclosing_git_repo(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "workspace-root"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    # Non-empty dir refused
    non_empty = allowed / "occupied"
    non_empty.mkdir()
    (non_empty / "keep.txt").write_text("important", encoding="utf-8")
    with pytest.raises(ProvisioningValidationError):
        provisioner.create_project(name="Occupied", slug="occupied", parent_dir=allowed)
    assert (non_empty / "keep.txt").read_text(encoding="utf-8") == "important"

    # Existing empty real dir accepted with created_directory=False
    empty_dir = allowed / "empty-ready"
    empty_dir.mkdir()
    res = provisioner.create_project(name="Empty Ready", slug="empty-ready", parent_dir=allowed)
    assert res.created_directory is False
    assert (empty_dir / "README.md").is_file()

    # Nested inside an existing git repo refused
    outer_git = allowed / "outer-repo"
    outer_git.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=outer_git, check=True, capture_output=True)
    nested_parent = outer_git / "packages"
    nested_parent.mkdir()
    with pytest.raises(ProvisioningValidationError):
        provisioner.create_project(name="Nested", slug="nested-pkg", parent_dir=nested_parent)


def test_create_project_crash_rollback_leaves_zero_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    # Fail right after dir, git, RunStore, and context file are created
    def _boom(_record: object) -> object:
        raise RuntimeError("simulated crash during global registry insert")

    monkeypatch.setattr(provisioner.store, "create_project", _boom)

    with pytest.raises(ProjectProvisionError, match="simulated crash"):
        provisioner.create_project(name="Crash Test", slug="crash-test", parent_dir=allowed)

    assert not (allowed / "crash-test").exists()
    assert not (home / "context" / "projects" / "crash-test.md").exists()
    projects_state_dir = home / "projects"
    if projects_state_dir.exists():
        assert list(projects_state_dir.iterdir()) == []
    assert provisioner.store.list_projects(include_archived=True) == []


def test_create_project_crash_rollback_preserves_preexisting_empty_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    preexisting = allowed / "keep-empty"
    preexisting.mkdir(parents=True)
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    def _boom(_record: object) -> object:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(provisioner.store, "create_project", _boom)

    with pytest.raises(ProjectProvisionError):
        provisioner.create_project(name="Keep Empty", slug="keep-empty", parent_dir=allowed)

    assert preexisting.is_dir()
    assert not (home / "context" / "projects" / "keep-empty.md").exists()
    assert provisioner.store.list_projects(include_archived=True) == []


def test_create_project_initial_commit_supports_real_git_worktree_add(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    # Minimal scaffold + initial commit
    res_min = provisioner.create_project(
        name="Minimal App",
        description="Worktree smoke test",
        scaffold="minimal",
    )
    assert res_min.created_directory is True
    assert res_min.initialized_git is True
    assert res_min.created_initial_commit is True
    assert res_min.created_context_file is True
    assert res_min.project.default_branch == "main"

    wt_min = tmp_path / "wt-minimal"
    proc_min = subprocess.run(
        ["git", "worktree", "add", "-b", "feat/smoke", str(wt_min), "HEAD"],
        cwd=res_min.project.root_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_min.returncode == 0, proc_min.stderr
    assert (wt_min / "README.md").is_file()

    # scaffold="none" still creates an empty initial commit so worktree add works
    res_none = provisioner.create_project(
        name="Bare App",
        scaffold="none",
    )
    wt_none = tmp_path / "wt-none"
    proc_none = subprocess.run(
        ["git", "worktree", "add", "-b", "feat/empty", str(wt_none), "HEAD"],
        cwd=res_none.project.root_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_none.returncode == 0, proc_none.stderr


def test_register_project_is_readonly_and_idempotent(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    repo = tmp_path / "existing-repo"
    repo.mkdir()
    sample = repo / "app.py"
    sample.write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "develop"], cwd=repo, check=True, capture_output=True)

    before_entries = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    before_mtime = sample.stat().st_mtime_ns

    provisioner = ProjectProvisioner(olympus_home=home)
    first = provisioner.register_project(root_path=repo, description="Existing repo")
    assert first.already_registered is False
    assert first.project.is_git_repo is True
    assert first.project.default_branch == "develop"
    assert first.project.default_workspace_mode == "brownfield"

    after_entries = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    assert after_entries == before_entries
    assert sample.stat().st_mtime_ns == before_mtime

    # Idempotent re-register while active
    second = provisioner.register_project(root_path=repo)
    assert second.already_registered is True
    assert second.project.project_id == first.project.project_id

    # Duplicate slug for a different dir raises ProjectConflictError
    other = tmp_path / "other-dir"
    other.mkdir()
    with pytest.raises(ProjectConflictError):
        provisioner.register_project(root_path=other, slug=first.project.slug)

    # Archive then re-register reactivates to active
    archived = provisioner.archive_project(first.project.slug)
    assert archived.status == "archived"
    reactivated = provisioner.register_project(root_path=repo)
    assert reactivated.already_registered is True
    assert reactivated.project.status == "active"
    assert reactivated.project.project_id == first.project.project_id


def test_cross_project_isolation_archive_and_readonly_status_digest(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    res_a = provisioner.create_project(name="Project Alpha", init_git=False)
    res_b = provisioner.create_project(name="Project Beta", init_git=False)

    db_a = Path(res_a.project.state_dir) / "olympus.db"
    db_b = Path(res_b.project.state_dir) / "olympus.db"
    assert db_a != db_b

    store_a = RunStore(db_a)
    store_b = RunStore(db_b)

    # Interleaved run insertions across isolated project DBs
    a_run1 = store_a.create_run(title="A running", workspace_root=res_a.project.root_path)
    b_run1 = store_b.create_run(title="B completed", workspace_root=res_b.project.root_path)
    a_run2 = store_a.create_run(title="A gate", workspace_root=res_a.project.root_path)
    a_run3 = store_a.create_run(title="A failed", workspace_root=res_a.project.root_path)
    b_run2 = store_b.create_run(title="B paused", workspace_root=res_b.project.root_path)
    a_run4 = store_a.create_run(title="A cancelled", workspace_root=res_a.project.root_path)

    _set_run_status(db_a, a_run1, RunStatus.RUNNING)
    _set_run_status(db_a, a_run2, RunStatus.AWAITING_HUMAN)
    _set_run_status(db_a, a_run3, RunStatus.FAILED)
    _set_run_status(db_a, a_run4, RunStatus.CANCELLED)
    _set_run_status(db_b, b_run1, RunStatus.COMPLETED)
    _set_run_status(db_b, b_run2, RunStatus.PAUSED)

    # Snapshot DB bytes before read-only projection
    db_a_hash_before = hashlib.sha256(db_a.read_bytes()).hexdigest()
    digest_a = provisioner.get_project_status(res_a.project.slug)
    db_a_hash_after = hashlib.sha256(db_a.read_bytes()).hexdigest()
    assert db_a_hash_after == db_a_hash_before

    assert digest_a.root_exists is True
    assert digest_a.state_db_exists is True
    assert digest_a.counts.total == 4
    assert digest_a.counts.running == 1
    assert digest_a.counts.awaiting_human == 1
    assert digest_a.counts.failed == 1
    assert digest_a.counts.cancelled == 1
    assert digest_a.counts.completed == 0
    assert {r["run_id"] for r in digest_a.attention_runs} == {a_run2, a_run3}
    assert "Project Alpha" in digest_a.summary_markdown

    digest_b = provisioner.get_project_status(res_b.project.project_id)
    assert digest_b.counts.total == 2
    assert digest_b.counts.completed == 1
    assert digest_b.counts.paused == 1
    assert [r["run_id"] for r in digest_b.attention_runs] == [b_run2]

    # Archive project A: preserves disk code & state_dir, never affects B
    provisioner.archive_project(res_a.project.slug)
    assert Path(res_a.project.root_path).is_dir()
    assert (Path(res_a.project.root_path) / "README.md").is_file()
    assert db_a.is_file()

    active_list = provisioner.list_projects_with_counts(include_archived=False)
    assert [d.project.slug for d in active_list] == [res_b.project.slug]
    all_list = provisioner.list_projects_with_counts(include_archived=True)
    assert [d.project.slug for d in all_list] == [res_a.project.slug, res_b.project.slug]

    # Missing DB returns zero counts without recreating olympus.db
    db_b.unlink()
    digest_b_missing = provisioner.get_project_status(res_b.project.slug)
    assert digest_b_missing.state_db_exists is False
    assert digest_b_missing.counts.total == 0
    assert not db_b.exists()


def test_resolve_state_dir_registered_vs_unregistered_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unregistered workspace with no global.db falls back to $TMPDIR without creating global.db
    empty_home = tmp_path / "fresh-olympus-home"
    monkeypatch.setenv("OLYMPUS_HOME", str(empty_home))
    unregistered = tmp_path / "unregistered-ws"
    unregistered.mkdir()

    resolved_unreg = resolve_state_dir(unregistered, None)
    expected_digest = hashlib.sha256(str(unregistered.resolve()).encode("utf-8")).hexdigest()[:16]
    expected_tmp_dir = (
        Path(tempfile.gettempdir()) / "olympus-session" / expected_digest
    ).resolve()
    assert resolved_unreg == expected_tmp_dir
    assert not (empty_home / "global.db").exists()

    # Registered active project resolves to persistent $OLYMPUS_HOME/projects/<project_id>
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=empty_home, allowed_roots=[allowed])
    created = provisioner.create_project(name="Persistent App", init_git=False)

    resolved_reg = resolve_state_dir(created.project.root_path, None)
    assert resolved_reg == Path(created.project.state_dir).resolve()

    # Archived project falls back to $TMPDIR
    provisioner.archive_project(created.project.slug)
    resolved_arch = resolve_state_dir(created.project.root_path, None)
    assert resolved_arch != Path(created.project.state_dir).resolve()
    assert str(resolved_arch).startswith(str(Path(tempfile.gettempdir()).resolve()))


def test_existing_empty_dir_rollback_stays_clean_and_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from olympus.core.global_context import GlobalContextError

    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    empty_target = allowed / "retry-app"
    empty_target.mkdir(parents=True)
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    # Pre-validation rejects oversized description before touching empty_target
    with pytest.raises(GlobalContextError):
        provisioner.create_project(
            name="Retry App",
            slug="retry-app",
            parent_dir=allowed,
            description="x" * 20_000,
        )
    assert list(empty_target.iterdir()) == []
    assert provisioner.store.list_projects(include_archived=True) == []

    # Mid-way failure after scaffold & git init removes owned entries from existing empty dir
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("simulated RunStore crash")

    monkeypatch.setattr("olympus.session.provisioning.RunStore", _boom)
    with pytest.raises(ProjectProvisionError, match="simulated RunStore crash"):
        provisioner.create_project(name="Retry App", slug="retry-app", parent_dir=allowed)

    assert empty_target.is_dir()
    assert list(empty_target.iterdir()) == []
    assert provisioner.store.list_projects(include_archived=True) == []

    # Retrying succeeds cleanly
    monkeypatch.undo()
    result = provisioner.create_project(name="Retry App", slug="retry-app", parent_dir=allowed)
    assert result.project.slug == "retry-app"
    assert (empty_target / ".git").is_dir()


def test_concurrent_register_same_slug_preserves_winner_context(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    home = tmp_path / "olympus-home"
    dir_a = tmp_path / "dir-a"
    dir_b = tmp_path / "dir-b"
    dir_a.mkdir()
    dir_b.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home)

    def _register(path: Path) -> str:
        try:
            res = provisioner.register_project(root_path=path, slug="shared-slug")
            return f"ok:{res.project.root_path}"
        except ProjectConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_a = pool.submit(_register, dir_a)
        f_b = pool.submit(_register, dir_b)
        outcomes = sorted([f_a.result(), f_b.result()])

    assert outcomes[0] == "conflict"
    assert outcomes[1].startswith("ok:")
    winner = provisioner.store.get_project("shared-slug")
    assert Path(winner.context_path).is_file()


def test_readonly_dir_wal_status_and_state_dir_and_corrupt_db_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from olympus.core.global_store import GlobalStoreError

    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    monkeypatch.setenv("OLYMPUS_HOME", str(home))
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])
    res = provisioner.create_project(name="RO App", init_git=False)

    db_path = Path(res.project.state_dir) / "olympus.db"
    run_store = RunStore(db_path)
    run_id = run_store.create_run(title="RO run", workspace_root=res.project.root_path)
    _set_run_status(db_path, run_id, RunStatus.COMPLETED)

    # Read-only query in writable dir must not leave WAL/SHM sidecars
    digest_rw = provisioner.get_project_status(res.project.slug)
    assert digest_rw.state_db_error is None
    assert digest_rw.counts.total == 1
    assert not Path(f"{db_path}-shm").exists()
    assert not Path(f"{db_path}-wal").exists()

    # Read-only (0555) project state dir and global home dir still read cleanly
    state_dir = Path(res.project.state_dir)
    os.chmod(state_dir, 0o555)
    os.chmod(home, 0o555)
    try:
        digest_ro = provisioner.get_project_status(res.project.slug)
        assert digest_ro.state_db_error is None
        assert digest_ro.counts.total == 1
        assert digest_ro.counts.completed == 1
        assert resolve_state_dir(res.project.root_path, None) == state_dir.resolve()
    finally:
        os.chmod(home, 0o755)
        os.chmod(state_dir, 0o755)

    # Corrupt project DB reports state_db_error instead of silently returning total=0
    db_path.write_bytes(b"not a valid sqlite database")
    digest_corrupt = provisioner.get_project_status(res.project.slug)
    assert digest_corrupt.state_db_exists is True
    assert digest_corrupt.state_db_error is not None

    # Corrupt global DB raises GlobalStoreError instead of silently falling back to $TMPDIR
    (home / "global.db").write_bytes(b"corrupt global registry")
    with pytest.raises(GlobalStoreError):
        resolve_state_dir(res.project.root_path, None)


def test_nested_git_rejected_without_git_binary_and_ancestor_symlink_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])

    # Nested git repo rejected even when git is unavailable on PATH
    outer_repo = allowed / "outer-repo"
    outer_repo.mkdir()
    (outer_repo / ".git").mkdir()
    sub_dir = outer_repo / "sub"
    sub_dir.mkdir()
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ProvisioningValidationError, match="inside existing git repo"):
        provisioner.create_project(
            name="Nested",
            parent_dir=sub_dir,
            init_git=False,
        )
    monkeypatch.undo()

    # Ancestor symlink inside allowed_root (alias/team) is rejected
    real_dir = allowed / "real"
    (real_dir / "team").mkdir(parents=True)
    alias = allowed / "alias"
    alias.symlink_to(real_dir)
    with pytest.raises(ProvisioningValidationError, match="symbolic link"):
        provisioner.create_project(
            name="Symlink Ancestor",
            parent_dir=alias / "team",
            init_git=False,
        )


def test_register_rejects_olympus_home_inside_enclosing_git_repo(tmp_path: Path) -> None:
    repo = tmp_path / "monorepo"
    pkg = repo / "package"
    pkg.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)

    inside_home = repo / ".olympus"
    provisioner = ProjectProvisioner(olympus_home=inside_home)
    with pytest.raises(ProvisioningValidationError, match="repository boundary"):
        provisioner.register_project(root_path=pkg)
    assert not inside_home.exists()


def test_readonly_cli_status_succeeds_on_0555_home(tmp_path: Path) -> None:
    import json
    import os

    from typer.testing import CliRunner

    from olympus.cli.app import app

    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])
    res = provisioner.create_project(name="CLI RO App", init_git=False)

    state_dir = Path(res.project.state_dir)
    os.chmod(state_dir, 0o555)
    os.chmod(home, 0o555)
    try:
        runner = CliRunner()
        cli_res = runner.invoke(
            app, ["project", "status", res.project.slug, "--home", str(home), "--json"]
        )
        assert cli_res.exit_code == 0, cli_res.output
        payload = json.loads(cli_res.stdout)
        assert payload["project"]["slug"] == res.project.slug
        assert payload["state_db_error"] is None
    finally:
        os.chmod(home, 0o755)
        os.chmod(state_dir, 0o755)


def test_concurrent_same_dir_register_waits_for_rollback_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    home = tmp_path / "olympus-home"
    repo = tmp_path / "shared-repo"
    repo.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home)

    entered = threading.Event()
    release = threading.Event()
    call_count = 0
    orig_run_store = RunStore

    def _flaky_run_store(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            entered.set()
            release.wait(timeout=5.0)
            raise RuntimeError("first registration crashed")
        return orig_run_store(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("olympus.session.provisioning.RunStore", _flaky_run_store)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_fut = pool.submit(provisioner.register_project, root_path=repo, slug="same-dir")
        assert entered.wait(timeout=5.0)
        second_fut = pool.submit(provisioner.register_project, root_path=repo, slug="same-dir")
        release.set()

        with pytest.raises(ProjectProvisionError, match="first registration crashed"):
            first_fut.result()
        second_res = second_fut.result()

    assert second_res.already_registered is False
    saved = provisioner.store.get_project(second_res.project.project_id)
    assert (Path(saved.state_dir) / "olympus.db").is_file()
    assert Path(saved.context_path).is_file()


def test_active_write_lock_on_project_a_does_not_block_project_b(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "projects"
    allowed.mkdir()
    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=[allowed])
    res_a = provisioner.create_project(name="Lock Alpha", init_git=False)
    res_b = provisioner.create_project(name="Lock Beta", init_git=False)

    db_a = Path(res_a.project.state_dir) / "olympus.db"
    db_b = Path(res_b.project.state_dir) / "olympus.db"

    lock_conn = sqlite3.connect(db_a, isolation_level=None, timeout=5.0)
    try:
        lock_conn.execute("BEGIN IMMEDIATE;")
        store_b = RunStore(db_b)
        run_b = store_b.create_run(title="Unblocked B", workspace_root=res_b.project.root_path)
        assert store_b.get_run(run_b)["title"] == "Unblocked B"
    finally:
        lock_conn.execute("ROLLBACK;")
        lock_conn.close()
