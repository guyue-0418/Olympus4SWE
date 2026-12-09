"""``olympus zeus`` CLI: Global Chief-of-Staff cross-project router and memory commands."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any, cast

import typer

from olympus.cli.session_cmd import build_session_provider
from olympus.core.contracts import DelegationStatus
from olympus.core.global_context import GlobalContextError
from olympus.core.global_store import GlobalStore, GlobalStoreError, resolve_olympus_home
from olympus.core.provisioning_rules import ProvisioningValidationError
from olympus.providers.base import MockLLMProvider, ProviderError
from olympus.session.provisioning import ProjectProvisionError
from olympus.session.zeus import ZeusConfig, ZeusService

zeus_app = typer.Typer(
    name="zeus",
    help="Zeus: Global Chief-of-Staff cross-project router, delegation receipts, and handoff.",
    no_args_is_help=True,
)

HomeOpt = Annotated[
    Path | None,
    typer.Option(
        "--home",
        help="Override Olympus home directory (defaults to OLYMPUS_HOME or ~/.olympus).",
    ),
]
JsonOpt = Annotated[
    bool,
    typer.Option("--json", help="Emit structured JSON output."),
]
ProviderOpt = Annotated[
    str | None,
    typer.Option("--provider", help="Provider ID, 'auto', or 'mock'."),
]
ModelOpt = Annotated[
    str | None,
    typer.Option("--model", help="Override LLM model name."),
]
BaseUrlOpt = Annotated[
    str | None,
    typer.Option("--base-url", help="Override OpenAI-compatible/Anthropic base URL."),
]

_VALID_DELEGATION_STATUSES: frozenset[str] = frozenset(
    {
        "dispatched",
        "running",
        "awaiting_human",
        "paused",
        "completed",
        "failed",
        "cancelled",
    }
)

_CLI_ERRORS = (
    GlobalStoreError,
    GlobalContextError,
    ProvisioningValidationError,
    ProjectProvisionError,
    ProviderError,
    ValueError,
    OSError,
)


def _fail(exc: Exception) -> None:
    typer.echo(f"Error: {exc}", err=True)
    raise typer.Exit(code=1) from exc


def _readonly_store(home: Path | None) -> GlobalStore:
    db_path = resolve_olympus_home(home) / "global.db"
    return GlobalStore(db_path, read_only=True)


@zeus_app.command("ask")
def cmd_ask(
    prompt: Annotated[
        str | None, typer.Argument(help="Natural-language request for Global Zeus.")
    ] = None,
    message: Annotated[
        str | None, typer.Option("--message", "-m", help="Natural-language request for Zeus.")
    ] = None,
    thread_id: Annotated[
        str | None, typer.Option("--thread-id", help="Optional explicit Zeus thread ID.")
    ] = None,
    provider: ProviderOpt = "auto",
    model: ModelOpt = None,
    base_url: BaseUrlOpt = None,
    record_only: Annotated[
        bool,
        typer.Option(
            "--record-only/--execute",
            help=(
                "When --execute (default), execute delegated project/scratch runs. "
                "Pass --record-only to persist records without launching background runs."
            ),
        ),
    ] = False,
    wait: Annotated[
        bool,
        typer.Option(
            "--wait/--async",
            help="Wait synchronously for delegated runs or return immediately (--async default).",
        ),
    ] = False,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Send one natural-language request to Global Zeus."""
    text = (message or prompt or "").strip()
    if not text:
        typer.echo("Error: zeus ask requires a non-empty message.", err=True)
        raise typer.Exit(code=1)

    try:
        llm = build_session_provider(provider=provider, model=model, base_url=base_url)
        service = ZeusService(
            provider=llm,
            config=ZeusConfig(
                olympus_home=home,
                record_only=record_only,
                wait=wait,
            ),
        )
        turn = service.send_message(text, thread_id=thread_id)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(turn.model_dump_json(indent=2))
        return

    typer.echo(f"[{turn.thread.title}] ({turn.thread.thread_id}, gen={turn.thread.generation})")
    typer.echo(turn.assistant_message.content)
    for delegation in turn.delegations:
        runs = ",".join(delegation.dispatched_run_ids) if delegation.dispatched_run_ids else "none"
        typer.echo(
            f"  -> {delegation.delegation_id} [{delegation.kind}] "
            f"status={delegation.status} runs={runs}: {delegation.objective}"
        )


@zeus_app.command("threads")
def cmd_threads(
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """List persisted Global Zeus threads in strict read-only mode."""
    try:
        store = _readonly_store(home)
        threads = store.list_zeus_threads()
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(
            json.dumps(
                [t.model_dump(mode="json") for t in threads],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not threads:
        typer.echo("No Zeus threads recorded yet.")
        return

    for thread in threads:
        pin = "pinned" if thread.pinned else "unpinned"
        typer.echo(
            f"{thread.thread_id}\t{thread.title}\tgen={thread.generation}\t"
            f"messages={thread.message_count}\t{pin}"
        )


@zeus_app.command("history")
def cmd_history(
    thread_id: Annotated[
        str | None,
        typer.Option("--thread-id", help="Zeus thread ID (defaults to primary pinned thread)."),
    ] = None,
    all_generations: Annotated[
        bool,
        typer.Option(
            "--all-generations",
            help="Show messages from all generations instead of only the active generation.",
        ),
    ] = False,
    limit: Annotated[int, typer.Option("--limit", min=1, max=500)] = 50,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Show persisted Zeus conversation history in strict read-only mode."""
    try:
        store = _readonly_store(home)
        if thread_id is not None:
            target = store.get_zeus_thread(thread_id)
        else:
            threads = store.list_zeus_threads()
            if not threads:
                if as_json:
                    typer.echo("[]")
                else:
                    typer.echo("No Zeus threads recorded yet.")
                return
            target = threads[0]

        generation_filter = None if all_generations else target.generation
        messages = store.list_zeus_messages(
            target.thread_id,
            generation=generation_filter,
            limit=limit,
        )
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(
            json.dumps(
                [m.model_dump(mode="json") for m in messages],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not messages:
        typer.echo(f"No messages in Zeus thread {target.thread_id}.")
        return

    for msg in messages:
        typer.echo(f"#{msg.seq} [{msg.role}] {msg.content}")
        for delegation in msg.delegations:
            typer.echo(
                f"   -> {delegation.delegation_id} [{delegation.kind}] "
                f"({delegation.status}): {delegation.objective}"
            )


@zeus_app.command("delegations")
def cmd_delegations(
    project: Annotated[
        str | None,
        typer.Option("--project", "-p", help="Filter by registered project slug or ID."),
    ] = None,
    status: Annotated[
        str | None,
        typer.Option("--status", help="Filter by delegation status."),
    ] = None,
    thread_id: Annotated[
        str | None,
        typer.Option("--thread-id", help="Filter by Zeus thread ID."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh",
            help="Pull live run statuses from target project/scratch RunStores before displaying.",
        ),
    ] = False,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """List Zeus delegations, optionally refreshing live run statuses."""
    status_filter: DelegationStatus | None = None
    if status is not None:
        norm_status = status.strip()
        if norm_status not in _VALID_DELEGATION_STATUSES:
            typer.echo(
                f"Error: invalid status {status!r}; expected one of "
                f"{sorted(_VALID_DELEGATION_STATUSES)}.",
                err=True,
            )
            raise typer.Exit(code=1)
        status_filter = cast(DelegationStatus, norm_status)

    try:
        ro_store = _readonly_store(home)
        project_id: str | None = None
        if project is not None:
            project_id = ro_store.get_project(project).project_id

        if refresh:
            from olympus.session.provisioning import ProjectProvisioner

            resolved_home = resolve_olympus_home(home)
            db_file = resolved_home / "global.db"
            can_write = (
                resolved_home.exists()
                and os.access(resolved_home, os.W_OK)
                and (not db_file.exists() or os.access(db_file, os.W_OK))
            )
            service = ZeusService(
                provider=MockLLMProvider(),
                config=ZeusConfig(olympus_home=home),
                provisioner=ProjectProvisioner(olympus_home=home, read_only=not can_write),
            )
            records = service.store.list_delegations(
                zeus_thread_id=thread_id,
                project_id=project_id,
                status=None,
            )
            refreshed_receipts: list[dict[str, Any]] = []
            for rec in records:
                receipt = service.refresh_delegation(rec.delegation_id)
                if status_filter is None or receipt["status"] == status_filter:
                    refreshed_receipts.append(receipt)
            if as_json:
                typer.echo(json.dumps(refreshed_receipts, ensure_ascii=False, indent=2))
                return
            if not refreshed_receipts:
                typer.echo("No Zeus delegations found.")
                return
            for receipt in refreshed_receipts:
                d = receipt["delegation"]
                slug = receipt["project_slug"] or "scratch"
                err_note = (
                    f" db_error={receipt['state_db_error']}"
                    if receipt["state_db_error"]
                    else ""
                )
                typer.echo(
                    f"{d['delegation_id']}\t{slug}\t{d['kind']}\t{d['status']}\t"
                    f"{d['objective']}{err_note}"
                )
            return

        records = ro_store.list_delegations(
            zeus_thread_id=thread_id,
            project_id=project_id,
            status=status_filter,
        )
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(
            json.dumps(
                [r.model_dump(mode="json") for r in records],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not records:
        typer.echo("No Zeus delegations found.")
        return

    for rec in records:
        target = rec.project_id or "scratch"
        typer.echo(
            f"{rec.delegation_id}\t{target}\t{rec.kind}\t{rec.status}\t{rec.objective}"
        )


@zeus_app.command("handoff")
def cmd_handoff(
    thread_id: Annotated[
        str | None,
        typer.Option("--thread-id", help="Zeus thread ID (defaults to primary pinned thread)."),
    ] = None,
    summary: Annotated[
        str | None,
        typer.Option("--summary", help="Optional explicit handoff digest text."),
    ] = None,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Write handoff.md atomically and increment Zeus thread generation (hot-reset)."""
    try:
        service = ZeusService(
            provider=MockLLMProvider(),
            config=ZeusConfig(olympus_home=home),
        )
        result = service.handoff(thread_id=thread_id, summary=summary)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    typer.echo(
        f"Handoff complete for {result.thread.thread_id}: "
        f"gen {result.previous_generation} -> {result.new_generation}"
    )
    typer.echo(f"  handoff: {result.handoff_path}")


@zeus_app.command("reset")
def cmd_reset(
    thread_id: Annotated[
        str | None,
        typer.Option("--thread-id", help="Zeus thread ID (defaults to primary pinned thread)."),
    ] = None,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Increment Zeus thread generation without overwriting handoff.md (preserves history)."""
    try:
        service = ZeusService(
            provider=MockLLMProvider(),
            config=ZeusConfig(olympus_home=home),
        )
        updated = service.reset(thread_id=thread_id)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(updated.model_dump_json(indent=2))
        return

    typer.echo(
        f"Reset Zeus thread {updated.thread_id} to generation {updated.generation} "
        f"(history preserved: {updated.message_count} messages)."
    )


__all__ = ["zeus_app"]
