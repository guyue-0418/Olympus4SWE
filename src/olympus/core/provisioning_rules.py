"""Pure fail-closed path and slug validation rules for project provisioning."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path


class ProvisioningValidationError(ValueError):
    """Raised when a project slug or filesystem target violates provisioning rules."""


RESERVED_SLUGS: frozenset[str] = frozenset(
    {
        "global",
        "scratch",
        "all",
        "default",
        "system",
        "projects",
        "context",
        "new",
        "profile",
        "handoff",
    }
)

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

_SENSITIVE_EXACT_ROOTS: tuple[Path, ...] = (
    Path("/"),
    Path("/var"),
)

_SENSITIVE_TREE_ROOTS: tuple[Path, ...] = (
    Path("/etc"),
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
)


def validate_project_slug(slug: str) -> str:
    """Validate an explicit project slug against format, traversal, and reserved rules."""
    if not slug or slug != slug.strip():
        raise ProvisioningValidationError(
            "Project slug must be non-empty without surrounding whitespace."
        )
    if "/" in slug or "\\" in slug or ".." in slug:
        raise ProvisioningValidationError(
            f"Project slug {slug!r} must not contain path separators or traversal segments."
        )
    if not _SLUG_RE.match(slug):
        raise ProvisioningValidationError(
            f"Project slug {slug!r} must match ^[a-z0-9][a-z0-9-]{{0,62}}$."
        )
    if slug in RESERVED_SLUGS:
        raise ProvisioningValidationError(
            f"Project slug {slug!r} is reserved and cannot be used."
        )
    return slug


def slugify_project_name(name: str) -> str:
    """Derive a validated lowercase slug from a human-readable project name."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if len(cleaned) > 63:
        cleaned = cleaned[:63].rstrip("-")
    if not cleaned:
        raise ProvisioningValidationError(
            f"Cannot derive a valid project slug from name {name!r}."
        )
    return validate_project_slug(cleaned)


def _dedupe_paths(paths: Sequence[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


def resolve_allowed_roots(
    configured_roots: Sequence[Path | str] | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[Path]:
    """Resolve the ordered whitelist of parent directories allowed for ``project create``."""
    resolved_home = (home_dir if home_dir is not None else Path.home()).expanduser().resolve()

    if configured_roots is not None:
        normalized = [
            Path(entry).expanduser().resolve()
            for entry in configured_roots
            if str(entry).strip()
        ]
        return _dedupe_paths(normalized)

    env_map = os.environ if env is None else env
    raw_env = env_map.get("OLYMPUS_PROJECT_ROOTS", "").strip()
    if raw_env:
        parts = [part.strip() for part in raw_env.split(os.pathsep) if part.strip()]
        return _dedupe_paths([Path(part).expanduser().resolve() for part in parts])

    defaults: list[Path] = [(resolved_home / "olympus-projects").resolve()]
    cxprojects = resolved_home / "cxprojects"
    if cxprojects.is_dir():
        defaults.append(cxprojects.resolve())
    return _dedupe_paths(defaults)


def _assert_not_sensitive_root(resolved: Path, *, home_dir: Path | None = None) -> None:
    resolved_home = (home_dir if home_dir is not None else Path.home()).expanduser().resolve()

    exact_forbidden: set[Path] = {resolved_home}
    for root in _SENSITIVE_EXACT_ROOTS:
        exact_forbidden.add(root)
        exact_forbidden.add(root.resolve())

    if resolved in exact_forbidden:
        raise ProvisioningValidationError(
            f"Target path {resolved} is a protected system or home root."
        )

    tree_forbidden: set[Path] = set()
    for root in _SENSITIVE_TREE_ROOTS:
        tree_forbidden.add(root)
        tree_forbidden.add(root.resolve())

    for forbidden in tree_forbidden:
        if resolved == forbidden or resolved.is_relative_to(forbidden):
            raise ProvisioningValidationError(
                f"Target path {resolved} is inside protected system root {forbidden}."
            )


def _assert_disjoint_from_olympus_home(resolved: Path, olympus_home: Path) -> None:
    resolved_home = olympus_home.expanduser().resolve()
    if (
        resolved == resolved_home
        or resolved.is_relative_to(resolved_home)
        or resolved_home.is_relative_to(resolved)
    ):
        raise ProvisioningValidationError(
            f"Target path {resolved} overlaps Olympus home directory {resolved_home}."
        )


def _assert_no_symlink_components_under_allowed(
    parent_raw: Path,
    slug: str,
    allowed_roots: Sequence[Path],
) -> None:
    """Reject symlinks on any component from an allowed root down to parent/slug."""
    if ".." in parent_raw.parts:
        raise ProvisioningValidationError(
            f"Parent directory {parent_raw} must not contain parent-traversal ('..') segments."
        )

    lexical_parent = parent_raw if parent_raw.is_absolute() else (Path.cwd() / parent_raw)
    if lexical_parent.is_symlink():
        raise ProvisioningValidationError(
            f"Parent directory {parent_raw} must not be a symbolic link."
        )

    matched_base: Path | None = None
    for raw_root in allowed_roots:
        for candidate_base in (
            Path(raw_root).expanduser(),
            Path(raw_root).expanduser().resolve(),
        ):
            base = (
                candidate_base
                if candidate_base.is_absolute()
                else (Path.cwd() / candidate_base)
            )
            if lexical_parent == base or lexical_parent.is_relative_to(base):
                matched_base = base
                break
        if matched_base is not None:
            break

    if matched_base is None:
        raise ProvisioningValidationError(
            f"Parent directory {parent_raw} is outside allowed project roots "
            "or traverses a symbolic link."
        )

    rel_parts = lexical_parent.relative_to(matched_base).parts
    cursor = matched_base
    if cursor.is_symlink():
        raise ProvisioningValidationError(
            f"Allowed project root {cursor} must not be a symbolic link."
        )
    for part in rel_parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ProvisioningValidationError(
                f"Parent directory {parent_raw} traverses symbolic link {cursor}."
            )

    dest_entry = cursor / slug
    if dest_entry.is_symlink():
        raise ProvisioningValidationError(
            f"Destination path {dest_entry} must not be a symbolic link."
        )


def validate_project_create_target(
    *,
    parent_dir: Path,
    slug: str,
    allowed_roots: Sequence[Path],
    olympus_home: Path,
    existing_project_roots: Sequence[Path],
) -> Path:
    """Validate and return the canonical destination path for a new project."""
    validated_slug = validate_project_slug(slug)

    parent_raw = Path(parent_dir).expanduser()
    _assert_no_symlink_components_under_allowed(parent_raw, validated_slug, allowed_roots)
    dest_entry = parent_raw / validated_slug

    resolved_parent = parent_raw.resolve()
    resolved_dest = dest_entry.resolve()
    if resolved_dest.parent != resolved_parent:
        raise ProvisioningValidationError(
            f"Destination {resolved_dest} must be a direct single-level child of {resolved_parent}."
        )

    resolved_allowed = [Path(root).expanduser().resolve() for root in allowed_roots]
    if not resolved_allowed or not any(
        resolved_dest != root and resolved_dest.is_relative_to(root)
        for root in resolved_allowed
    ):
        raise ProvisioningValidationError(
            f"Destination {resolved_dest} is outside allowed project roots."
        )

    _assert_not_sensitive_root(resolved_dest)
    _assert_disjoint_from_olympus_home(resolved_dest, olympus_home)

    for existing_raw in existing_project_roots:
        existing = Path(existing_raw).expanduser().resolve()
        if resolved_dest == existing:
            raise ProvisioningValidationError(
                f"Destination {resolved_dest} is already registered as a project root."
            )
        if resolved_dest.is_relative_to(existing):
            raise ProvisioningValidationError(
                f"Destination {resolved_dest} cannot be nested inside existing project {existing}."
            )
        if existing.is_relative_to(resolved_dest):
            raise ProvisioningValidationError(
                f"Destination {resolved_dest} cannot enclose existing project {existing}."
            )

    return resolved_dest


def validate_project_register_target(
    *,
    root_path: Path,
    olympus_home: Path,
    existing_project_roots: Sequence[Path],
) -> Path:
    """Validate and return the canonical path for registering an existing directory."""
    raw = Path(root_path).expanduser()
    if not raw.exists():
        raise ProvisioningValidationError(f"Project root does not exist: {raw}")

    resolved = raw.resolve()
    if not resolved.is_dir():
        raise ProvisioningValidationError(f"Project root is not a directory: {raw}")

    _assert_not_sensitive_root(resolved)
    _assert_disjoint_from_olympus_home(resolved, olympus_home)

    for existing_raw in existing_project_roots:
        existing = Path(existing_raw).expanduser().resolve()
        if resolved == existing:
            continue
        if resolved.is_relative_to(existing):
            raise ProvisioningValidationError(
                f"Project root {resolved} cannot be nested inside existing project {existing}."
            )
        if existing.is_relative_to(resolved):
            raise ProvisioningValidationError(
                f"Project root {resolved} cannot enclose existing project {existing}."
            )

    return resolved
