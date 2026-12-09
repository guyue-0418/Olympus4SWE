"""``olympus hermes`` CLI: workspace-scoped read-only Project Chief-of-Staff router."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer

from olympus.cli.session_cmd import build_session_provider
from olympus.core.contracts import (
    HermesDispatchedRun,
    HermesMessage,
    HermesThread,
    WorkspaceModeName,
)
from olympus.core.global_store import (
    GlobalStore,
    GlobalStoreError,
    open_sqlite_readonly,
    resolve_olympus_home,
)
from olympus.core.store import NotFoundError, RunStore
from olympus.providers.base import ProviderError
from olympus.session.contracts import GatePolicyName, StepMode
from olympus.session.executor import RunExecutionManager
from olympus.session.hermes import (
    HermesConfig,
    HermesService,
    ScopeEnforcement,
    resolve_hermes_context_snippets,
)
from olympus.session.runner import SessionConfig, resolve_state_dir

hermes_app = typer.Typer(
    name="hermes",
    help="Hermes: workspace-scoped read-only Project Chief-of-Staff intake and routing agent.",
    no_args_is_help=True,
)

WorkspaceOpt = Annotated[
    Path | None,
    typer.Option("--workspace", "-w", help="Target repository root (defaults to cwd)."),
]
ProjectOpt = Annotated[
    str | None,
    typer.Option(
        "--project",
        "-p",
        help="Registered global project slug/ID (resolves workspace root and isolated state dir).",
    ),
]
HomeOpt = Annotated[
    Path | None,
    typer.Option(
        "--home",
        help="Override Olympus home directory (defaults to OLYMPUS_HOME or ~/.olympus).",
    ),
]
StateDirOpt = Annotated[
    Path | None,
    typer.Option(
        "--state-dir",
        help="External state root for SQLite, traces, and sandboxes (defaults outside the repo).",
    ),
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


def _resolve_workspace_and_state(
    workspace: Path | None,
    state_dir: Path | None,
    *,
    project: str | None = None,
    home: Path | None = None,
) -> tuple[Path, Path, WorkspaceModeName]:
    default_workspace_mode: WorkspaceModeName = "brownfield"
    if project is not None:
        if workspace is not None:
            raise ValueError("Pass either --project or --workspace, not both.")
        global_db = resolve_olympus_home(home) / "global.db"
        record = GlobalStore(global_db, read_only=True).get_project(project)
        root = Path(record.root_path).expanduser().resolve()
        resolved_state = (
            state_dir.expanduser().resolve()
            if state_dir is not None
            else Path(record.state_dir).expanduser().resolve()
        )
        default_workspace_mode = record.default_workspace_mode
    else:
        root = (workspace or Path.cwd()).expanduser().resolve()
        resolved_state = resolve_state_dir(root, state_dir)
    return root, resolved_state, default_workspace_mode


def _open_store(
    workspace: Path | None,
    state_dir: Path | None,
    *,
    project: str | None = None,
    home: Path | None = None,
) -> tuple[Path, Path, RunStore, WorkspaceModeName]:
    root, resolved_state, default_workspace_mode = _resolve_workspace_and_state(
        workspace, state_dir, project=project, home=home
    )
    return root, resolved_state, RunStore(resolved_state / "olympus.db"), default_workspace_mode


def _sqlite_table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
        (table_name,),
    ).fetchone()
    return row is not None


def _read_hermes_threads_readonly(db_path: Path, *, limit: int) -> list[HermesThread]:
    if not db_path.is_file():
        return []
    conn = open_sqlite_readonly(db_path)
    try:
        threads_table = (
            "hermes_threads"
            if _sqlite_table_exists(conn, "hermes_threads")
            else ("zeus_threads" if _sqlite_table_exists(conn, "zeus_threads") else None)
        )
        if threads_table is None:
            return []
        messages_table = (
            "hermes_messages"
            if threads_table == "hermes_threads"
            else "zeus_messages"
        )
        has_messages = _sqlite_table_exists(conn, messages_table)
        count_expr = (
            f"(SELECT COUNT(*) FROM {messages_table} m WHERE m.thread_id = t.thread_id)"
            if has_messages
            else "0"
        )
        rows = conn.execute(
            f"""
            SELECT t.*, {count_expr} AS message_count
            FROM {threads_table} AS t
            ORDER BY t.pinned DESC, t.updated_at DESC, t.rowid DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            HermesThread(
                thread_id=str(row["thread_id"]),
                workspace_id=row["workspace_id"],
                workspace_root=row["workspace_root"],
                title=str(row["title"]),
                pinned=bool(row["pinned"]),
                generation=int(row["generation"] or 0),
                message_count=int(row["message_count"] or 0),
                created_at=datetime.fromisoformat(str(row["created_at"])),
                updated_at=datetime.fromisoformat(str(row["updated_at"])),
            )
            for row in rows
        ]
    finally:
        conn.close()


def _read_hermes_history_readonly(
    db_path: Path,
    *,
    thread_id: str | None,
    workspace_root: Path,
    limit: int,
) -> tuple[str | None, list[HermesMessage]]:
    if not db_path.is_file():
        return thread_id, []
    conn = open_sqlite_readonly(db_path)
    try:
        threads_table = (
            "hermes_threads"
            if _sqlite_table_exists(conn, "hermes_threads")
            else ("zeus_threads" if _sqlite_table_exists(conn, "zeus_threads") else None)
        )
        messages_table = (
            "hermes_messages"
            if threads_table == "hermes_threads"
            else "zeus_messages"
        )
        if threads_table is None or not _sqlite_table_exists(conn, messages_table):
            return thread_id, []
        resolved_id = thread_id
        if resolved_id is None:
            canonical = str(workspace_root.expanduser().resolve())
            scope_key = f"root:{canonical}"
            row = conn.execute(
                f"""
                SELECT thread_id FROM {threads_table}
                WHERE scope_key = ?
                LIMIT 1
                """,
                (scope_key,),
            ).fetchone()
            if row is None:
                return None, []
            resolved_id = str(row["thread_id"])

        rows = conn.execute(
            f"""
            SELECT * FROM {messages_table}
            WHERE thread_id = ?
            ORDER BY seq ASC
            LIMIT ?
            """,
            (resolved_id, limit),
        ).fetchall()
        messages = [
            HermesMessage(
                message_id=str(row["message_id"]),
                thread_id=str(row["thread_id"]),
                seq=int(row["seq"]),
                role=row["role"],
                content=str(row["content"]),
                dispatched_runs=[
                    HermesDispatchedRun.model_validate(item)
                    for item in json.loads(str(row["dispatched_runs_json"] or "[]"))
                ],
                tool_trace=list(json.loads(str(row["tool_trace_json"] or "[]"))),
                token_usage={
                    str(k): int(v)
                    for k, v in dict(json.loads(str(row["token_usage_json"] or "{}"))).items()
                },
                created_at=datetime.fromisoformat(str(row["created_at"])),
            )
            for row in rows
        ]
        return resolved_id, messages
    finally:
        conn.close()


@hermes_app.command("ask")
def cmd_ask(
    prompt: Annotated[
        str | None, typer.Argument(help="Natural-language request for Hermes.")
    ] = None,
    message: Annotated[
        str | None, typer.Option("--message", "-m", help="Natural-language request for Hermes.")
    ] = None,
    thread_id: Annotated[
        str | None, typer.Option("--thread-id", help="Optional explicit Hermes thread ID.")
    ] = None,
    constraint: Annotated[
        list[str] | None, typer.Option("--constraint", "-c", help="Explicit constraint.")
    ] = None,
    workspace: WorkspaceOpt = None,
    project: ProjectOpt = None,
    home: HomeOpt = None,
    state_dir: StateDirOpt = None,
    provider: ProviderOpt = "auto",
    model: ModelOpt = None,
    base_url: BaseUrlOpt = None,
    record_only: Annotated[
        bool,
        typer.Option(
            "--record-only/--execute",
            help=(
                "When --execute (default), dispatch runs via headless RunExecutionManager. "
                "Pass --record-only to persist run records without executing."
            ),
        ),
    ] = False,
    wait: Annotated[
        bool,
        typer.Option(
            "--wait/--async",
            help=(
                "When --async (default), return immediately with queued run IDs while runs "
                "execute in detached background workers. Pass --wait to block until completion "
                "or human-gate pause."
            ),
        ),
    ] = False,
    max_dispatches: Annotated[
        int,
        typer.Option(
            "--max-dispatches",
            min=1,
            max=10,
            help="Maximum downstream runs Hermes may dispatch in a single turn.",
        ),
    ] = 2,
    scope_enforcement: Annotated[
        ScopeEnforcement | None,
        typer.Option(
            "--scope-enforcement",
            help="Optional caller-locked scope mode ('advisory' or 'strict').",
        ),
    ] = None,
    stage_driver: Annotated[
        str | None,
        typer.Option("--stage-driver", help="Optional external driver for stage turns."),
    ] = None,
    worker_driver: Annotated[
        str | None,
        typer.Option("--worker-driver", help="Optional external driver for coding workers."),
    ] = None,
    reviewer_driver: Annotated[
        str | None,
        typer.Option("--reviewer-driver", help="Optional external driver for reviewers."),
    ] = None,
    step_mode: Annotated[
        StepMode,
        typer.Option("--step-mode", help="Step mode when --execute is enabled."),
    ] = StepMode.EXECUTE,
    gate_policy: Annotated[
        GatePolicyName | None,
        typer.Option("--gate-policy", help="Gate policy when --execute is enabled."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured HermesTurnResult JSON.")
    ] = False,
) -> None:
    """Send one natural-language request to the workspace-scoped Hermes Project CoS."""
    text = (message or prompt or "").strip()
    if not text:
        typer.echo("Error: hermes ask requires a non-empty message.", err=True)
        raise typer.Exit(code=1)

    try:
        root, resolved_state, store, default_ws_mode = _open_store(
            workspace, state_dir, project=project, home=home
        )
        llm = build_session_provider(provider=provider, model=model, base_url=base_url)
    except (GlobalStoreError, ProviderError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    global_ctx, project_ctx = resolve_hermes_context_snippets(root, olympus_home=home)

    resolved_thread = (
        store.get_hermes_thread(thread_id)
        if thread_id is not None
        else store.get_or_create_hermes_thread(workspace_root=root)
    )
    if thread_id is not None and resolved_thread is None:
        typer.echo(f"Error: Hermes thread '{thread_id}' not found", err=True)
        raise typer.Exit(code=1)
    active_thread_id = resolved_thread.thread_id if resolved_thread is not None else None

    executor = RunExecutionManager(
        mode="thread" if wait else "subprocess",
        state_dir=resolved_state,
    )
    dispatcher = None
    if not record_only:
        base_session_cfg = SessionConfig(
            workspace_root=root,
            state_dir=resolved_state,
            gate_policy=gate_policy,
            step_mode=step_mode,
            provider=provider or "auto",
            model=model,
            base_url=base_url,
            stage_driver=stage_driver,
            worker_driver=worker_driver,
            reviewer_driver=reviewer_driver,
            scope_enforcement=scope_enforcement or "advisory",
            provider_builder=build_session_provider,
        )
        dispatcher = executor.as_dispatcher(
            base_config=base_session_cfg,
            hermes_thread_id=active_thread_id,
            wait=wait,
        )

    service = HermesService(
        store=store,
        provider=llm,
        config=HermesConfig(
            workspace_root=root,
            default_workspace_mode=default_ws_mode,
            default_scope_enforcement=scope_enforcement,
            stage_driver=stage_driver,
            worker_driver=worker_driver,
            reviewer_driver=reviewer_driver,
            max_dispatches_per_turn=max_dispatches,
            global_context_snippet=global_ctx,
            project_context_snippet=project_ctx,
        ),
        run_dispatcher=dispatcher,
        execution_tracker=executor,
    )
    try:
        turn, _ = service.send_message(
            text,
            thread_id=active_thread_id,
            constraints=list(constraint or []),
        )
    except (NotFoundError, ProviderError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        executor.shutdown(wait=wait)

    if as_json:
        typer.echo(turn.model_dump_json(indent=2))
        return

    typer.echo(f"[{turn.thread.title}] ({turn.thread.thread_id})")
    typer.echo(turn.assistant_message.content)
    for run in turn.dispatched_runs:
        scope_note = f" scope={','.join(run.scope_paths)}" if run.scope_paths else ""
        typer.echo(
            f"  -> {run.workflow_name} [{run.dispatch_mode}] {run.run_id} "
            f"({run.status}): {run.title}{scope_note}"
        )


@hermes_app.command("threads")
def cmd_threads(
    workspace: WorkspaceOpt = None,
    project: ProjectOpt = None,
    home: HomeOpt = None,
    state_dir: StateDirOpt = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON list.")] = False,
) -> None:
    """List persisted workspace-scoped Hermes threads."""
    try:
        _, resolved_state, _ = _resolve_workspace_and_state(
            workspace, state_dir, project=project, home=home
        )
        threads = _read_hermes_threads_readonly(resolved_state / "olympus.db", limit=limit)
    except (GlobalStoreError, sqlite3.Error, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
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
        typer.echo("No Hermes threads recorded yet.")
        return
    for thread in threads:
        typer.echo(
            f"{thread.thread_id}\t{thread.title}\tmessages={thread.message_count}\t"
            f"workspace={thread.workspace_root or 'global'}"
        )


@hermes_app.command("history")
def cmd_history(
    thread_id: Annotated[
        str | None,
        typer.Argument(help="Hermes thread ID (defaults to current workspace's pinned thread)."),
    ] = None,
    workspace: WorkspaceOpt = None,
    project: ProjectOpt = None,
    home: HomeOpt = None,
    state_dir: StateDirOpt = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=200)] = 50,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON message list.")] = False,
) -> None:
    """Show persisted conversation history and dispatched run cards for a Hermes thread."""
    try:
        root, resolved_state, _ = _resolve_workspace_and_state(
            workspace, state_dir, project=project, home=home
        )
        resolved_id, messages = _read_hermes_history_readonly(
            resolved_state / "olympus.db",
            thread_id=thread_id,
            workspace_root=root,
            limit=limit,
        )
    except (GlobalStoreError, sqlite3.Error, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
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
        typer.echo(f"No messages in Hermes thread {resolved_id}.")
        return
    for msg in messages:
        typer.echo(f"#{msg.seq} [{msg.role}] {msg.content}")
        for run in msg.dispatched_runs:
            typer.echo(
                f"   -> {run.workflow_name} [{run.dispatch_mode}] {run.run_id}: {run.title}"
            )


@hermes_app.command("reset")
def cmd_reset(
    thread_id: Annotated[
        str | None,
        typer.Argument(help="Hermes thread ID (defaults to current workspace's pinned thread)."),
    ] = None,
    workspace: WorkspaceOpt = None,
    project: ProjectOpt = None,
    home: HomeOpt = None,
    state_dir: StateDirOpt = None,
) -> None:
    """Clear persisted messages in a Hermes thread while keeping its pinned workspace binding."""
    try:
        root, _, store, _ = _open_store(workspace, state_dir, project=project, home=home)
    except (GlobalStoreError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    resolved_id = thread_id
    if resolved_id is None:
        resolved_id = store.get_or_create_hermes_thread(workspace_root=root).thread_id
    try:
        deleted = store.reset_hermes_thread(resolved_id)
    except NotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Reset Hermes thread {resolved_id} (cleared {deleted} messages).")


@hermes_app.command("cancel")
def cmd_cancel(
    run_id: Annotated[str, typer.Argument(help="Dispatched run ID to cancel.")],
    reason: Annotated[
        str, typer.Option("--reason", help="Cancellation reason recorded in SQLite.")
    ] = "cancelled via olympus hermes cancel",
    workspace: WorkspaceOpt = None,
    project: ProjectOpt = None,
    home: HomeOpt = None,
    state_dir: StateDirOpt = None,
) -> None:
    """Cancel an active background run dispatched by Hermes."""
    try:
        _, resolved_state, store, _ = _open_store(
            workspace, state_dir, project=project, home=home
        )
    except (GlobalStoreError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    manager = RunExecutionManager(mode="subprocess", state_dir=resolved_state)
    cancelled = manager.cancel(run_id, reason=reason, store=store)
    if not cancelled:
        typer.echo(f"Error: run '{run_id}' is not active or not found.", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Cancelled run {run_id}: {reason}")


__all__ = ["hermes_app"]
