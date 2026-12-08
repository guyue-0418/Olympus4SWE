"""Fail-closed project provisioning, crash rollback, and read-only status projection."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

from olympus.core.contracts import (
    ProjectProvisionResult,
    ProjectRecord,
    ProjectRunCounts,
    ProjectStatusDigest,
    WorkspaceModeName,
    new_id,
)
from olympus.core.global_context import GlobalContextStore
from olympus.core.global_store import (
    GlobalStore,
    ProjectConflictError,
    open_sqlite_readonly,
    resolve_olympus_home,
)
from olympus.core.provisioning_rules import (
    ProvisioningValidationError,
    resolve_allowed_roots,
    slugify_project_name,
    validate_project_create_target,
    validate_project_register_target,
    validate_project_slug,
)
from olympus.core.store import RunStore

_PROVISION_LOCKS_GUARD = threading.Lock()
_PROVISION_LOCKS: dict[str, threading.Lock] = {}


def _provision_thread_lock(olympus_home: Path) -> threading.Lock:
    key = str(olympus_home)
    with _PROVISION_LOCKS_GUARD:
        lock = _PROVISION_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROVISION_LOCKS[key] = lock
        return lock

ScaffoldKind = Literal["minimal", "none"]

_MINIMAL_GITIGNORE = """\
# Python & caches
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/

# OS & local state
.DS_Store
.olympus/
"""

_ACTIVE_RUN_STATUSES = frozenset({"created", "aligning", "designing", "planning", "running"})
_ATTENTION_RUN_STATUSES = ("awaiting_human", "paused", "failed")


class ProjectProvisionError(RuntimeError):
    """Raised when project provisioning fails after pre-flight validation."""


def _run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _find_enclosing_git_marker(path: Path) -> Path | None:
    """Deterministically detect an enclosing git repository via .git markers without git CLI."""
    resolved = path.expanduser().resolve()
    for candidate in (resolved, *resolved.parents):
        marker = candidate / ".git"
        if marker.exists() or marker.is_symlink():
            return candidate
    return None


def _git_toplevel(path: Path) -> Path | None:
    """Return the enclosing git worktree root for ``path``, failing closed on probe errors."""
    marker_root = _find_enclosing_git_marker(path)
    if marker_root is not None:
        return marker_root
    try:
        proc = _run_git(["rev-parse", "--show-toplevel"], cwd=path)
    except OSError as exc:
        if os.environ.get("GIT_DIR") or os.environ.get("GIT_WORK_TREE"):
            raise ProvisioningValidationError(
                f"Cannot verify enclosing git repository for {path}: git unavailable ({exc})."
            ) from exc
        return None
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        if "not a git repository" in stderr.lower():
            return None
        raise ProvisioningValidationError(
            f"Unable to verify enclosing git repository for {path}: "
            f"{stderr or 'git rev-parse failed'}."
        )
    raw = proc.stdout.strip()
    return Path(raw).resolve() if raw else None


def _detect_git_info(path: Path) -> tuple[bool, str | None]:
    """Read-only git repository and branch detection."""
    try:
        inside = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=path)
    except OSError:
        return _find_enclosing_git_marker(path) is not None, None
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        return False, None

    sym = _run_git(["symbolic-ref", "--short", "HEAD"], cwd=path)
    if sym.returncode == 0 and sym.stdout.strip():
        return True, sym.stdout.strip()

    abbrev = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=path)
    if abbrev.returncode == 0:
        branch = abbrev.stdout.strip()
        if branch and branch != "HEAD":
            return True, branch
    return True, None


def _assert_state_outside_repo(
    *,
    workspace_root: Path,
    state_dir: Path,
    enclosing_git: Path | None,
) -> None:
    """Reject state directories inside the workspace or its enclosing git repository."""
    resolved_state = state_dir.expanduser().resolve()
    resolved_root = workspace_root.expanduser().resolve()
    for boundary in (resolved_root, enclosing_git):
        if boundary is None:
            continue
        resolved_boundary = boundary.expanduser().resolve()
        if resolved_state == resolved_boundary or resolved_state.is_relative_to(resolved_boundary):
            raise ProvisioningValidationError(
                f"Project state directory {resolved_state} cannot reside inside "
                f"repository boundary {resolved_boundary}."
            )


def _nearest_existing_dir(path: Path) -> Path | None:
    current = path
    while not current.exists():
        if current.parent == current:
            return None
        current = current.parent
    return current if current.is_dir() else current.parent


def _read_project_runs_readonly(
    db_path: Path,
    *,
    recent_limit: int,
) -> tuple[ProjectRunCounts, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Inspect a project's SQLite RunStore in strict read-only mode without WAL sidecars."""
    conn: sqlite3.Connection | None = None
    try:
        conn = open_sqlite_readonly(db_path, timeout=5.0)

        count_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM runs GROUP BY status"
        ).fetchall()
        total = 0
        running = 0
        awaiting_human = 0
        paused = 0
        completed = 0
        failed = 0
        cancelled = 0
        for row in count_rows:
            status = str(row["status"])
            cnt = int(row["cnt"])
            total += cnt
            if status in _ACTIVE_RUN_STATUSES:
                running += cnt
            elif status == "awaiting_human":
                awaiting_human += cnt
            elif status == "paused":
                paused += cnt
            elif status == "completed":
                completed += cnt
            elif status == "failed":
                failed += cnt
            elif status == "cancelled":
                cancelled += cnt

        counts = ProjectRunCounts(
            total=total,
            running=running,
            awaiting_human=awaiting_human,
            paused=paused,
            completed=completed,
            failed=failed,
            cancelled=cancelled,
        )

        recent_rows = conn.execute(
            """
            SELECT run_id, title, status, workflow_name, mode, created_at, updated_at
            FROM runs
            ORDER BY updated_at DESC, created_at DESC, run_id DESC
            LIMIT ?
            """,
            (max(0, recent_limit),),
        ).fetchall()
        recent_runs = [dict(row) for row in recent_rows]

        placeholders = ", ".join("?" for _ in _ATTENTION_RUN_STATUSES)
        attention_rows = conn.execute(
            f"""
            SELECT run_id, title, status, workflow_name, mode, created_at, updated_at
            FROM runs
            WHERE status IN ({placeholders})
            ORDER BY updated_at DESC, created_at DESC, run_id DESC
            LIMIT ?
            """,
            (*_ATTENTION_RUN_STATUSES, max(0, recent_limit)),
        ).fetchall()
        attention_runs = [dict(row) for row in attention_rows]

        return counts, recent_runs, attention_runs, None
    except sqlite3.Error as exc:
        return ProjectRunCounts(), [], [], str(exc)
    finally:
        if conn is not None:
            conn.close()


class ProjectProvisioner:
    """Deterministic manager for project creation, registration, archival, and status digests."""

    def __init__(
        self,
        *,
        olympus_home: Path | str | None = None,
        allowed_roots: Sequence[Path | str] | None = None,
        read_only: bool = False,
    ) -> None:
        self.olympus_home = resolve_olympus_home(olympus_home)
        self.read_only = read_only
        self._store: GlobalStore | None = None
        self.context = GlobalContextStore(self.olympus_home)
        self.allowed_roots = resolve_allowed_roots(configured_roots=allowed_roots)

    @property
    def store(self) -> GlobalStore:
        if self._store is None:
            self._store = GlobalStore(
                self.olympus_home / "global.db",
                read_only=self.read_only,
            )
        return self._store

    @contextmanager
    def _provision_lock(self) -> Iterator[None]:
        """Serialize registry-mutating provisioning ops per olympus_home."""
        self.olympus_home.mkdir(parents=True, exist_ok=True)
        lock_path = self.olympus_home / ".provision.lock"
        if lock_path.is_symlink():
            raise ProvisioningValidationError(
                f"Provision lock path {lock_path} must not be a symbolic link."
            )
        thread_lock = _provision_thread_lock(self.olympus_home)
        with thread_lock:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def create_project(
        self,
        *,
        name: str,
        slug: str | None = None,
        parent_dir: Path | str | None = None,
        init_git: bool = True,
        initial_commit: bool = True,
        scaffold: ScaffoldKind = "minimal",
        description: str = "",
        default_workspace_mode: WorkspaceModeName = "greenfield",
    ) -> ProjectProvisionResult:
        """Create and register a new project with fail-closed validation and crash rollback."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ProvisioningValidationError("Project name must be non-empty.")
        if scaffold not in ("minimal", "none"):
            raise ProvisioningValidationError(
                f"Unsupported scaffold {scaffold!r}; expected 'minimal' or 'none'."
            )

        validated_slug = (
            validate_project_slug(slug) if slug is not None else slugify_project_name(cleaned_name)
        )

        using_default_parent = parent_dir is None
        if parent_dir is None:
            if not self.allowed_roots:
                raise ProvisioningValidationError("No allowed project roots are configured.")
            parent_raw = self.allowed_roots[0]
            if parent_raw.is_symlink():
                raise ProvisioningValidationError(
                    f"Default allowed project root {parent_raw} must not be a symbolic link."
                )
        else:
            parent_raw = Path(parent_dir).expanduser()
            if parent_raw.is_symlink():
                raise ProvisioningValidationError(
                    f"Parent directory {parent_raw} must not be a symbolic link."
                )
            if not parent_raw.exists() or not parent_raw.is_dir():
                raise ProvisioningValidationError(
                    f"Parent directory {parent_raw} must already exist and be a directory."
                )

        # Pre-flight path & repo boundary validation before touching olympus_home.
        prelim_dest = validate_project_create_target(
            parent_dir=parent_raw,
            slug=validated_slug,
            allowed_roots=self.allowed_roots,
            olympus_home=self.olympus_home,
            existing_project_roots=(),
        )
        probe_dir = (
            parent_raw.resolve()
            if parent_raw.exists()
            else _nearest_existing_dir(parent_raw)
        )
        if probe_dir is not None:
            enclosing_git = _git_toplevel(probe_dir)
            if enclosing_git is not None:
                raise ProvisioningValidationError(
                    f"Parent directory {parent_raw} is inside existing git repo {enclosing_git}."
                )

        _assert_state_outside_repo(
            workspace_root=prelim_dest,
            state_dir=(self.olympus_home / "projects" / "probe").resolve(),
            enclosing_git=None,
        )
        self.context.render_project_context_seed(
            validated_slug,
            name=cleaned_name,
            root_path=prelim_dest,
            description=description,
        )

        with self._provision_lock():
            if self.store.find_project(validated_slug) is not None:
                raise ProjectConflictError(
                    f"Project slug {validated_slug!r} is already registered."
                )
            existing_roots = [
                Path(proj.root_path) for proj in self.store.list_projects(include_archived=True)
            ]
            dest = validate_project_create_target(
                parent_dir=parent_raw,
                slug=validated_slug,
                allowed_roots=self.allowed_roots,
                olympus_home=self.olympus_home,
                existing_project_roots=existing_roots,
            )
            return self._create_project_locked(
                cleaned_name=cleaned_name,
                validated_slug=validated_slug,
                parent_raw=parent_raw,
                using_default_parent=using_default_parent,
                dest=dest,
                init_git=init_git,
                initial_commit=initial_commit,
                scaffold=scaffold,
                description=description,
                default_workspace_mode=default_workspace_mode,
            )

    def _create_project_locked(
        self,
        *,
        cleaned_name: str,
        validated_slug: str,
        parent_raw: Path,
        using_default_parent: bool,
        dest: Path,
        init_git: bool,
        initial_commit: bool,
        scaffold: ScaffoldKind,
        description: str,
        default_workspace_mode: WorkspaceModeName,
    ) -> ProjectProvisionResult:
        if using_default_parent and not parent_raw.exists():
            parent_raw.mkdir(parents=True, exist_ok=True)
            enclosing_after = _git_toplevel(parent_raw.resolve())
            if enclosing_after is not None:
                raise ProvisioningValidationError(
                    f"Parent directory {parent_raw} is inside existing git repo {enclosing_after}."
                )

        dest_entry = parent_raw / validated_slug
        if dest_entry.is_symlink():
            raise ProvisioningValidationError(
                f"Destination path {dest_entry} must not be a symbolic link."
            )

        project_id = new_id("proj")
        state_dir = (self.olympus_home / "projects" / project_id).resolve()
        expected_context_path = self.context.project_context_path(validated_slug)

        created_directory = False
        try:
            os.mkdir(dest)
            created_directory = True
        except FileExistsError:
            if dest.is_symlink() or not dest.is_dir():
                raise ProvisioningValidationError(
                    f"Destination {dest} already exists and is not a directory."
                ) from None
            if any(dest.iterdir()):
                raise ProvisioningValidationError(
                    f"Destination directory {dest} is not empty."
                ) from None

        state_dir_created = False
        context_path: Path | None = None
        created_context_file = False
        record_inserted = False
        initialized_git = False
        created_initial_commit = False
        default_branch: str | None = None
        owned_entries: list[Path] = []

        try:
            reserved = ProjectRecord(
                project_id=project_id,
                slug=validated_slug,
                name=cleaned_name,
                root_path=str(dest),
                state_dir=str(state_dir),
                context_path=str(expected_context_path),
                status="active",
                is_git_repo=init_git,
                default_branch="main" if init_git else None,
                default_workspace_mode=default_workspace_mode,
            )
            saved = self.store.create_project(reserved)
            record_inserted = True

            if scaffold == "minimal":
                owned_entries.extend([dest / "README.md", dest / ".gitignore"])
                self._write_minimal_scaffold(dest, name=cleaned_name, description=description)

            if init_git:
                owned_entries.append(dest / ".git")
                default_branch = self._init_git_repo(
                    dest,
                    initial_commit=initial_commit,
                    allow_empty=(scaffold == "none"),
                )
                initialized_git = True
                created_initial_commit = initial_commit

            state_dir.mkdir(parents=True, exist_ok=True)
            state_dir_created = True
            run_store = RunStore(state_dir / "olympus.db")
            run_store.register_workspace(
                name=cleaned_name,
                root_path=dest,
                is_git_repo=initialized_git,
                default_branch=default_branch,
            )

            context_path, created_context_file = self.context.ensure_project_context(
                validated_slug,
                name=cleaned_name,
                root_path=dest,
                description=description,
            )

            if saved.is_git_repo != initialized_git or saved.default_branch != default_branch:
                saved = self.store.update_project(
                    project_id,
                    is_git_repo=initialized_git,
                    default_branch=default_branch,
                    update_default_branch=True,
                )

            return ProjectProvisionResult(
                project=saved,
                created_directory=created_directory,
                initialized_git=initialized_git,
                created_initial_commit=created_initial_commit,
                created_context_file=created_context_file,
                already_registered=False,
            )
        except Exception as exc:
            self._rollback_provision(
                project_id=project_id if record_inserted else None,
                state_dir=state_dir if state_dir_created else None,
                context_path=context_path if created_context_file else None,
                dest_dir=dest if created_directory else None,
                owned_entries=() if created_directory else owned_entries,
            )
            if isinstance(
                exc, (ProjectProvisionError, ProjectConflictError, ProvisioningValidationError)
            ):
                raise
            raise ProjectProvisionError(
                f"Failed to provision project {validated_slug!r}: {exc}"
            ) from exc

    def register_project(
        self,
        *,
        root_path: Path | str,
        name: str | None = None,
        slug: str | None = None,
        description: str = "",
        default_workspace_mode: WorkspaceModeName = "brownfield",
    ) -> ProjectProvisionResult:
        """Register an existing directory as an Olympus project without modifying its files."""
        # Pre-flight validation BEFORE touching olympus_home or creating global.db.
        resolved_root = validate_project_register_target(
            root_path=Path(root_path),
            olympus_home=self.olympus_home,
            existing_project_roots=(),
        )
        enclosing_git = _git_toplevel(resolved_root)
        _assert_state_outside_repo(
            workspace_root=resolved_root,
            state_dir=(self.olympus_home / "projects" / "probe").resolve(),
            enclosing_git=enclosing_git,
        )

        with self._provision_lock():
            existing_projects = self.store.list_projects(include_archived=True)
            resolved_root = validate_project_register_target(
                root_path=resolved_root,
                olympus_home=self.olympus_home,
                existing_project_roots=[Path(proj.root_path) for proj in existing_projects],
            )

            existing = self.store.get_project_by_root(resolved_root)
            if existing is not None:
                _assert_state_outside_repo(
                    workspace_root=resolved_root,
                    state_dir=Path(existing.state_dir),
                    enclosing_git=enclosing_git,
                )
                if existing.status == "active":
                    return ProjectProvisionResult(
                        project=existing,
                        already_registered=True,
                    )
                is_git_repo, default_branch = _detect_git_info(resolved_root)
                reactivated = self.store.update_project(
                    existing.project_id,
                    status="active",
                    is_git_repo=is_git_repo,
                    default_branch=default_branch,
                    update_default_branch=True,
                )
                return ProjectProvisionResult(
                    project=reactivated,
                    already_registered=True,
                )

            project_name = name.strip() if name and name.strip() else resolved_root.name
            validated_slug = (
                validate_project_slug(slug)
                if slug is not None
                else slugify_project_name(project_name)
            )
            if self.store.find_project(validated_slug) is not None:
                raise ProjectConflictError(
                    f"Project slug {validated_slug!r} is already registered."
                )

            is_git_repo, default_branch = _detect_git_info(resolved_root)

            project_id = new_id("proj")
            state_dir = (self.olympus_home / "projects" / project_id).resolve()
            _assert_state_outside_repo(
                workspace_root=resolved_root,
                state_dir=state_dir,
                enclosing_git=enclosing_git,
            )
            self.context.render_project_context_seed(
                validated_slug,
                name=project_name,
                root_path=resolved_root,
                description=description,
            )
            expected_context_path = self.context.project_context_path(validated_slug)

            state_dir_created = False
            context_path: Path | None = None
            created_context_file = False
            record_inserted = False

            try:
                record = ProjectRecord(
                    project_id=project_id,
                    slug=validated_slug,
                    name=project_name,
                    root_path=str(resolved_root),
                    state_dir=str(state_dir),
                    context_path=str(expected_context_path),
                    status="active",
                    is_git_repo=is_git_repo,
                    default_branch=default_branch,
                    default_workspace_mode=default_workspace_mode,
                )
                saved = self.store.create_project(record)
                record_inserted = True

                state_dir.mkdir(parents=True, exist_ok=True)
                state_dir_created = True
                run_store = RunStore(state_dir / "olympus.db")
                run_store.register_workspace(
                    name=project_name,
                    root_path=resolved_root,
                    is_git_repo=is_git_repo,
                    default_branch=default_branch,
                )

                context_path, created_context_file = self.context.ensure_project_context(
                    validated_slug,
                    name=project_name,
                    root_path=resolved_root,
                    description=description,
                )

                return ProjectProvisionResult(
                    project=saved,
                    created_directory=False,
                    initialized_git=False,
                    created_initial_commit=False,
                    created_context_file=created_context_file,
                    already_registered=False,
                )
            except Exception as exc:
                self._rollback_provision(
                    project_id=project_id if record_inserted else None,
                    state_dir=state_dir if state_dir_created else None,
                    context_path=context_path if created_context_file else None,
                    dest_dir=None,
                )
                if isinstance(
                    exc,
                    (ProjectProvisionError, ProjectConflictError, ProvisioningValidationError),
                ):
                    raise
                raise ProjectProvisionError(
                    f"Failed to register project {validated_slug!r}: {exc}"
                ) from exc

    def archive_project(self, project_ref: str) -> ProjectRecord:
        """Archive a project without deleting its repository or isolated state directory."""
        project = self.store.get_project(project_ref)
        return self.store.update_project_status(project.project_id, "archived")

    def get_project_status(
        self,
        project_ref: str,
        *,
        recent_limit: int = 10,
    ) -> ProjectStatusDigest:
        """Build a read-only status digest for a project without opening its DB for writes."""
        project = self.store.get_project(project_ref)
        return self._build_status_digest(project, recent_limit=recent_limit)

    def list_projects_with_counts(
        self,
        *,
        include_archived: bool = False,
        recent_limit: int = 10,
    ) -> list[ProjectStatusDigest]:
        """List projects along with read-only projected run counts and context summaries."""
        projects = self.store.list_projects(include_archived=include_archived)
        return [
            self._build_status_digest(project, recent_limit=recent_limit)
            for project in projects
        ]

    def _build_status_digest(
        self,
        project: ProjectRecord,
        *,
        recent_limit: int,
    ) -> ProjectStatusDigest:
        root_exists = Path(project.root_path).is_dir()
        db_path = Path(project.state_dir) / "olympus.db"
        state_db_exists = db_path.is_file()

        try:
            summary_markdown = self.context.read_project_context(project.slug)
        except Exception:
            summary_markdown = ""

        if state_db_exists:
            counts, recent_runs, attention_runs, state_db_error = _read_project_runs_readonly(
                db_path, recent_limit=recent_limit
            )
        else:
            counts, recent_runs, attention_runs, state_db_error = ProjectRunCounts(), [], [], None

        return ProjectStatusDigest(
            project=project,
            root_exists=root_exists,
            state_db_exists=state_db_exists,
            state_db_error=state_db_error,
            summary_markdown=summary_markdown,
            counts=counts,
            recent_runs=recent_runs,
            attention_runs=attention_runs,
        )

    @staticmethod
    def _write_minimal_scaffold(dest: Path, *, name: str, description: str) -> None:
        readme_lines = [f"# {name}", ""]
        if description.strip():
            readme_lines.extend([description.strip(), ""])
        (dest / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
        (dest / ".gitignore").write_text(_MINIMAL_GITIGNORE, encoding="utf-8")

    @staticmethod
    def _init_git_repo(
        dest: Path,
        *,
        initial_commit: bool,
        allow_empty: bool,
    ) -> str:
        init_proc = _run_git(["init", "-b", "main"], cwd=dest)
        if init_proc.returncode != 0:
            fallback_init = _run_git(["init"], cwd=dest)
            if fallback_init.returncode != 0:
                raise ProjectProvisionError(
                    f"git init failed: {fallback_init.stderr.strip() or init_proc.stderr.strip()}"
                )
            sym_proc = _run_git(["symbolic-ref", "HEAD", "refs/heads/main"], cwd=dest)
            if sym_proc.returncode != 0:
                raise ProjectProvisionError(
                    f"git symbolic-ref HEAD failed: {sym_proc.stderr.strip()}"
                )

        if initial_commit:
            git_env = dict(os.environ)
            git_env.update(
                {
                    "GIT_AUTHOR_NAME": "Olympus",
                    "GIT_AUTHOR_EMAIL": "olympus@local",
                    "GIT_COMMITTER_NAME": "Olympus",
                    "GIT_COMMITTER_EMAIL": "olympus@local",
                }
            )
            if not allow_empty:
                add_proc = _run_git(["add", "-A"], cwd=dest, env=git_env)
                if add_proc.returncode != 0:
                    raise ProjectProvisionError(
                        f"git add failed: {add_proc.stderr.strip()}"
                    )
                commit_args = ["commit", "--no-gpg-sign", "-m", "Initial commit"]
            else:
                commit_args = [
                    "commit",
                    "--no-gpg-sign",
                    "--allow-empty",
                    "-m",
                    "Initial commit",
                ]
            commit_proc = _run_git(commit_args, cwd=dest, env=git_env)
            if commit_proc.returncode != 0:
                raise ProjectProvisionError(
                    f"git initial commit failed: {commit_proc.stderr.strip()}"
                )

        return "main"

    def _rollback_provision(
        self,
        *,
        project_id: str | None,
        state_dir: Path | None,
        context_path: Path | None,
        dest_dir: Path | None,
        owned_entries: Sequence[Path] = (),
    ) -> None:
        if project_id is not None:
            with suppress(Exception):
                self.store.delete_project_record(project_id)
        if state_dir is not None and state_dir.exists():
            shutil.rmtree(state_dir, ignore_errors=True)
        if context_path is not None and context_path.exists():
            with suppress(OSError):
                context_path.unlink(missing_ok=True)
        if dest_dir is not None and dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        else:
            for entry in owned_entries:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                elif entry.exists() or entry.is_symlink():
                    with suppress(OSError):
                        entry.unlink(missing_ok=True)
