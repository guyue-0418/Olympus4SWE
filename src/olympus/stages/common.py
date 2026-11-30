"""Shared stage helpers: workspace inventory plus structured-output compatibility seams."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from olympus.core.store import RunStore
from olympus.harness.driver import (
    AgentDriver,
    DriverRegistry,
    ExecutionDriversConfig,
    default_driver_factories,
    resolve_driver_spec,
)
from olympus.harness.parsing import (
    extract_json_payload,
    parse_model_json,
    strip_schema_meta_keys,
)
from olympus.providers.base import LLMProvider
from olympus.tools.aci import WorkspaceToolkit


def _normalize_rel_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def _matches_scope(rel_path: str, scope_paths: Sequence[str]) -> bool:
    normalized = _normalize_rel_path(rel_path)
    for raw in scope_paths:
        target = _normalize_rel_path(raw)
        if not target:
            continue
        if normalized == target or normalized.startswith(f"{target}/"):
            return True
    return False


def format_workspace_inventory(
    toolkit: WorkspaceToolkit,
    *,
    max_files: int = 40,
    scope_paths: Sequence[str] | None = None,
) -> str:
    """Format a bounded deterministic inventory of existing workspace paths."""
    cleaned_scopes = [
        cleaned
        for item in (scope_paths or ())
        if (cleaned := _normalize_rel_path(item))
    ]
    if cleaned_scopes:
        all_files, _ = toolkit.list_relative_files(max_files=5000)
        matched = [path for path in all_files if _matches_scope(path, cleaned_scopes)]
        files = matched[:max_files]
        total = len(matched)
    else:
        files, total = toolkit.list_relative_files(max_files=max_files)
    if not files:
        return "Observed workspace files: (none)"
    suffix = f" (+{total - len(files)} more)" if total > len(files) else ""
    return f"Observed workspace files ({len(files)}/{total}): " + ", ".join(files) + suffix


def default_artifacts_root(store: RunStore, workspace_root: Path) -> Path:
    """Keep default stage traces outside the repository when the DB lives outside it."""
    db_path = getattr(store, "db_path", None)
    if db_path is not None and str(db_path) != ":memory:":
        db_parent = Path(db_path).expanduser().resolve().parent
        ws = workspace_root.resolve()
        if db_parent != ws and not db_parent.is_relative_to(ws):
            return db_parent / "runs"
    return workspace_root / ".olympus" / "runs"


def resolve_stage_driver(
    *,
    settings: ExecutionDriversConfig | None,
    registry: DriverRegistry | None,
    provider: LLMProvider,
    store: RunStore,
    run_id: str,
) -> tuple[AgentDriver, str | None]:
    """Resolve the planning-stage external agent driver (never falls back to native)."""
    config = settings or ExecutionDriversConfig.resolve()
    spec = resolve_driver_spec(config.stage_driver, provider=provider)
    resolved_registry = (registry or DriverRegistry()).with_factories(
        default_driver_factories(
            store=store, run_id=run_id, provider=provider, execution_drivers=config
        )
    )
    return resolved_registry.resolve(spec)


__all__ = [
    "default_artifacts_root",
    "extract_json_payload",
    "format_workspace_inventory",
    "parse_model_json",
    "resolve_stage_driver",
    "strip_schema_meta_keys",
]
