"""Fail-closed project provisioning, crash rollback, and read-only status projection."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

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


def _git_toplevel(path: Path) -> Path | None:
    """Return the enclosing git worktree root for ``path``, if any."""
    try:
        proc = _run_git(["rev-parse", "--show-toplevel"], cwd=path)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    return Path(raw).resolve() if raw else None


def _detect_git_info(path: Path) -> tuple[bool, str | None]:
    """Read-only git repository and branch detection."""
    try:
        inside = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=path)
    except OSError:
        return False, None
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
) -> tuple[ProjectRunCounts, list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect a project's SQLite RunStore in strict read-only URI mode."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")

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

        return counts, recent_runs, attention_runs
    except sqlite3.Error:
        return ProjectRunCounts(), [], []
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
    ) -> None:
        self.olympus_home = resolve_olympus_home(olympus_home)
        self.store = GlobalStore(self.olympus_home / "global.db")
        self.context = GlobalContextStore(self.olympus_home)
        self.allowed_roots = resolve_allowed_roots(configured_roots=allowed_roots)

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
        if self.store.find_project(validated_slug) is not None:
            raise ProjectConflictError(
                f"Project slug {validated_slug!r} is already registered."
            )

        existing_roots = [
            Path(proj.root_path) for proj in self.store.list_projects(include_archived=True)
        ]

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

        dest = validate_project_create_target(
            parent_dir=parent_raw,
            slug=validated_slug,
            allowed_roots=self.allowed_roots,
            olympus_home=self.olympus_home,
            existing_project_roots=existing_roots,
        )

        # Refuse if parent_dir (or its nearest existing ancestor) is already inside a git repo.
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

        project_id = new_id("proj")
        state_dir = (self.olympus_home / "projects" / project_id).resolve()
        state_dir_created = False
        context_path: Path | None = None
        created_context_file = False
        record_inserted = False
        initialized_git = False
        created_initial_commit = False
        default_branch: str | None = None

        try:
            if scaffold == "minimal":
                self._write_minimal_scaffold(dest, name=cleaned_name, description=description)

            if init_git:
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

            record = ProjectRecord(
                project_id=project_id,
                slug=validated_slug,
                name=cleaned_name,
                root_path=str(dest),
                state_dir=str(state_dir),
                context_path=str(context_path),
                status="active",
                is_git_repo=initialized_git,
                default_branch=default_branch,
                default_workspace_mode=default_workspace_mode,
            )
            saved = self.store.create_project(record)
            record_inserted = True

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
            )
            if isinstance(exc, ProjectProvisionError):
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
        existing_projects = self.store.list_projects(include_archived=True)
        resolved_root = validate_project_register_target(
            root_path=Path(root_path),
            olympus_home=self.olympus_home,
            existing_project_roots=[Path(proj.root_path) for proj in existing_projects],
        )

        existing = self.store.get_project_by_root(resolved_root)
        if existing is not None:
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
            validate_project_slug(slug) if slug is not None else slugify_project_name(project_name)
        )
        if self.store.find_project(validated_slug) is not None:
            raise ProjectConflictError(
                f"Project slug {validated_slug!r} is already registered."
            )

        is_git_repo, default_branch = _detect_git_info(resolved_root)

        project_id = new_id("proj")
        state_dir = (self.olympus_home / "projects" / project_id).resolve()
        state_dir_created = False
        context_path: Path | None = None
        created_context_file = False
        record_inserted = False

        try:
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

            record = ProjectRecord(
                project_id=project_id,
                slug=validated_slug,
                name=project_name,
                root_path=str(resolved_root),
                state_dir=str(state_dir),
                context_path=str(context_path),
                status="active",
                is_git_repo=is_git_repo,
                default_branch=default_branch,
                default_workspace_mode=default_workspace_mode,
            )
            saved = self.store.create_project(record)
            record_inserted = True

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
            if isinstance(exc, ProjectProvisionError):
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
            counts, recent_runs, attention_runs = _read_project_runs_readonly(
                db_path, recent_limit=recent_limit
            )
        else:
            counts, recent_runs, attention_runs = ProjectRunCounts(), [], []

        return ProjectStatusDigest(
            project=project,
            root_exists=root_exists,
            state_db_exists=state_db_exists,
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
