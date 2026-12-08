"""Markdown-first atomic GlobalContextStore under <olympus_home>/context/."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from olympus.core.provisioning_rules import (
    ProvisioningValidationError,
    validate_project_slug,
)

ContextWriteMode = Literal["replace", "append"]

DEFAULT_PROFILE_MAX_CHARS = 8_000
DEFAULT_HANDOFF_MAX_CHARS = 12_000
DEFAULT_PROJECT_CONTEXT_MAX_CHARS = 16_000


class GlobalContextError(ValueError):
    """Raised on invalid global context operations, symlink escapes, or size limit violations."""


class GlobalContextStore:
    """Manages Markdown global context files with atomic replacement and symlink rejection."""

    def __init__(
        self,
        olympus_home: Path | str,
        *,
        profile_max_chars: int = DEFAULT_PROFILE_MAX_CHARS,
        handoff_max_chars: int = DEFAULT_HANDOFF_MAX_CHARS,
        project_max_chars: int = DEFAULT_PROJECT_CONTEXT_MAX_CHARS,
    ) -> None:
        if profile_max_chars < 1 or handoff_max_chars < 1 or project_max_chars < 1:
            raise GlobalContextError("Context max_chars limits must be >= 1.")
        self.olympus_home = Path(olympus_home).expanduser().resolve()
        self.context_dir = self.olympus_home / "context"
        self.projects_dir = self.context_dir / "projects"
        self.profile_max_chars = profile_max_chars
        self.handoff_max_chars = handoff_max_chars
        self.project_max_chars = project_max_chars

    @property
    def profile_path(self) -> Path:
        return self.context_dir / "profile.md"

    @property
    def handoff_path(self) -> Path:
        return self.context_dir / "handoff.md"

    def project_context_path(self, slug: str) -> Path:
        try:
            validated = validate_project_slug(slug)
        except ProvisioningValidationError as exc:
            raise GlobalContextError(str(exc)) from exc
        target = self.projects_dir / f"{validated}.md"
        if target.parent != self.projects_dir:
            raise GlobalContextError(f"Invalid project context path for slug {slug!r}.")
        return target

    def _assert_no_symlinks(self, path: Path) -> None:
        """Reject symlinks along context directories and the target file itself."""
        dirs_to_check = [self.context_dir]
        if path.parent == self.projects_dir:
            dirs_to_check.append(self.projects_dir)
        for directory in dirs_to_check:
            if directory.is_symlink():
                raise GlobalContextError(
                    f"Context directory {directory} must not be a symbolic link."
                )
        if path.is_symlink():
            raise GlobalContextError(
                f"Context file {path} must not be a symbolic link."
            )

    def _read_bounded(self, path: Path, *, max_chars: int | None) -> str:
        self._assert_no_symlinks(path)
        if not path.exists():
            return ""
        if not path.is_file():
            raise GlobalContextError(f"Context target {path} is not a regular file.")
        content = path.read_text(encoding="utf-8")
        if max_chars is not None and len(content) > max_chars:
            return content[:max_chars]
        return content

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _write_file(
        self,
        path: Path,
        content: str,
        *,
        mode: ContextWriteMode,
        max_chars: int,
        backup_prev: bool,
    ) -> Path:
        if mode not in ("replace", "append"):
            raise GlobalContextError(f"Unsupported write mode {mode!r}; use 'replace' or 'append'.")
        if max_chars < 1:
            raise GlobalContextError("max_chars must be >= 1.")

        self._assert_no_symlinks(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._assert_no_symlinks(path)

        existing = ""
        existed = path.exists()
        if existed:
            if not path.is_file():
                raise GlobalContextError(f"Context target {path} is not a regular file.")
            existing = path.read_text(encoding="utf-8")

        if mode == "append" and existing.strip():
            combined = existing.rstrip("\n") + "\n\n" + content.lstrip("\n")
        else:
            combined = content

        if len(combined) > max_chars:
            raise GlobalContextError(
                f"Context content length ({len(combined)} chars) exceeds limit ({max_chars} chars) "
                f"for {path.name}."
            )

        if backup_prev and existed:
            prev_path = path.with_name(f"{path.name}.prev")
            if prev_path.is_symlink():
                raise GlobalContextError(
                    f"Backup file {prev_path} must not be a symbolic link."
                )
            self._atomic_write_text(prev_path, existing)

        self._atomic_write_text(path, combined)
        return path

    # ---- Public API -------------------------------------------------------

    def read_profile(self, *, max_chars: int | None = None) -> str:
        limit = self.profile_max_chars if max_chars is None else max_chars
        return self._read_bounded(self.profile_path, max_chars=limit)

    def read_handoff(self, *, max_chars: int | None = None) -> str:
        limit = self.handoff_max_chars if max_chars is None else max_chars
        return self._read_bounded(self.handoff_path, max_chars=limit)

    def read_project_context(self, slug: str, *, max_chars: int | None = None) -> str:
        limit = self.project_max_chars if max_chars is None else max_chars
        return self._read_bounded(self.project_context_path(slug), max_chars=limit)

    def write_profile(
        self,
        content: str,
        *,
        mode: ContextWriteMode = "replace",
        max_chars: int | None = None,
    ) -> Path:
        limit = self.profile_max_chars if max_chars is None else max_chars
        return self._write_file(
            self.profile_path,
            content,
            mode=mode,
            max_chars=limit,
            backup_prev=True,
        )

    def write_handoff(
        self,
        content: str,
        *,
        mode: ContextWriteMode = "replace",
        max_chars: int | None = None,
    ) -> Path:
        limit = self.handoff_max_chars if max_chars is None else max_chars
        return self._write_file(
            self.handoff_path,
            content,
            mode=mode,
            max_chars=limit,
            backup_prev=True,
        )

    def write_project_context(
        self,
        slug: str,
        content: str,
        *,
        mode: ContextWriteMode = "replace",
        max_chars: int | None = None,
    ) -> Path:
        limit = self.project_max_chars if max_chars is None else max_chars
        return self._write_file(
            self.project_context_path(slug),
            content,
            mode=mode,
            max_chars=limit,
            backup_prev=False,
        )

    def ensure_project_context(
        self,
        slug: str,
        *,
        name: str,
        root_path: Path | str,
        description: str = "",
    ) -> tuple[Path, bool]:
        """Ensure context/projects/<slug>.md exists; returns (path, created)."""
        path = self.project_context_path(slug)
        self._assert_no_symlinks(path)
        if path.exists():
            if not path.is_file():
                raise GlobalContextError(f"Context target {path} is not a regular file.")
            return path, False

        canonical_root = str(Path(root_path).expanduser().resolve())
        lines = [
            f"# {name.strip()}",
            "",
            f"- Slug: `{slug}`",
            f"- Root: `{canonical_root}`",
            "",
            "## Summary",
            "",
            description.strip() or "No summary recorded yet.",
            "",
        ]
        template = "\n".join(lines)
        self._write_file(
            path,
            template,
            mode="replace",
            max_chars=self.project_max_chars,
            backup_prev=False,
        )
        return path, True
