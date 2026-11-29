"""``olympus zeus`` CLI: workspace-scoped read-only Chief-of-Staff master router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from olympus.cli.session_cmd import build_session_provider
from olympus.core.contracts import ZeusDispatchedRun
from olympus.core.store import NotFoundError, RunStore
from olympus.providers.base import ProviderError
from olympus.session.contracts import GatePolicyName, StepMode
from olympus.session.runner import SessionConfig, SessionRunner, resolve_state_dir
from olympus.session.zeus import ZeusConfig, ZeusDispatchRequest, ZeusService

zeus_app = typer.Typer(
    name="zeus",
    help="Zeus: workspace-scoped read-only Chief-of-Staff intake and routing agent.",
    no_args_is_help=True,
)

WorkspaceOpt = Annotated[
    Path | None,
    typer.Option("--workspace", "-w", help="Target repository root (defaults to cwd)."),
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


def _open_store(workspace: Path | None, state_dir: Path | None) -> tuple[Path, Path, RunStore]:
    root = (workspace or Path.cwd()).expanduser().resolve()
    resolved_state = resolve_state_dir(root, state_dir)
    return root, resolved_state, RunStore(resolved_state / "olympus.db")


@zeus_app.command("ask")
def cmd_ask(
    prompt: Annotated[
        str | None, typer.Argument(help="Natural-language request for Zeus.")
    ] = None,
    message: Annotated[
        str | None, typer.Option("--message", "-m", help="Natural-language request for Zeus.")
    ] = None,
    thread_id: Annotated[
        str | None, typer.Option("--thread-id", help="Optional explicit Zeus thread ID.")
    ] = None,
    constraint: Annotated[
        list[str] | None, typer.Option("--constraint", "-c", help="Explicit constraint.")
    ] = None,
    workspace: WorkspaceOpt = None,
    state_dir: StateDirOpt = None,
    provider: ProviderOpt = "auto",
    model: ModelOpt = None,
    base_url: BaseUrlOpt = None,
    record_only: Annotated[
        bool,
        typer.Option(
            "--record-only/--execute",
            help=(
                "When --execute (default), start dispatched runs via SessionRunner up to "
                "handoff/completion. Pass --record-only to persist run records without executing."
            ),
        ),
    ] = False,
    step_mode: Annotated[
        StepMode,
        typer.Option("--step-mode", help="Step mode when --execute is enabled."),
    ] = StepMode.EXECUTE,
    gate_policy: Annotated[
        GatePolicyName | None,
        typer.Option("--gate-policy", help="Gate policy when --execute is enabled."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit structured ZeusTurnResult JSON.")
    ] = False,
) -> None:
    """Send one natural-language request to the workspace-scoped Zeus CoS."""
    text = (message or prompt or "").strip()
    if not text:
        typer.echo("Error: zeus ask requires a non-empty message.", err=True)
        raise typer.Exit(code=1)

    try:
        root, resolved_state, store = _open_store(workspace, state_dir)
        llm = build_session_provider(provider=provider, model=model, base_url=base_url)
    except (ProviderError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    dispatcher = None
    if not record_only:

        def _exec_dispatch(req: ZeusDispatchRequest) -> ZeusDispatchedRun:
            runner = SessionRunner(
                SessionConfig(
                    workspace_root=root,
                    state_dir=resolved_state,
                    workflow=req.workflow_name,
                    gate_policy=gate_policy,
                    step_mode=step_mode,
                    provider=provider or "auto",
                    model=model,
                    base_url=base_url,
                    workspace_mode=req.workspace_mode,
                    task_type=req.task_type,
                    base_ref=req.base_ref,
                    scope_paths=list(req.scope_paths),
                    hillclimb_config=req.hillclimb_config,
                    provider_builder=build_session_provider,
                    metadata={
                        "dispatched_by": "zeus",
                        "zeus_rationale": req.rationale,
                    },
                )
            )
            env = runner.start(
                goal=req.raw_input,
                title=req.title,
                constraints=list(req.constraints),
                hillclimb_config=req.hillclimb_config,
                zeus_turn_fence=req.turn_fence,
            )
            return ZeusDispatchedRun(
                run_id=env.run_id or "failed",
                title=req.title,
                workflow_name=env.workflow or req.workflow_name,
                workflow_family=req.workflow_family,
                dispatch_mode=req.dispatch_mode,
                status=env.status.value,
                scope_paths=list(req.scope_paths),
                rationale=req.rationale,
            )

        dispatcher = _exec_dispatch

    service = ZeusService(
        store=store,
        provider=llm,
        config=ZeusConfig(workspace_root=root),
        run_dispatcher=dispatcher,
    )
    try:
        turn, _ = service.send_message(
            text,
            thread_id=thread_id,
            constraints=list(constraint or []),
        )
    except (NotFoundError, ProviderError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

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


@zeus_app.command("threads")
def cmd_threads(
    workspace: WorkspaceOpt = None,
    state_dir: StateDirOpt = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON list.")] = False,
) -> None:
    """List persisted workspace-scoped Zeus threads."""
    _, _, store = _open_store(workspace, state_dir)
    threads = store.list_zeus_threads(limit=limit)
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
        typer.echo(
            f"{thread.thread_id}\t{thread.title}\tmessages={thread.message_count}\t"
            f"workspace={thread.workspace_root or 'global'}"
        )


@zeus_app.command("history")
def cmd_history(
    thread_id: Annotated[
        str | None,
        typer.Argument(help="Zeus thread ID (defaults to current workspace's pinned thread)."),
    ] = None,
    workspace: WorkspaceOpt = None,
    state_dir: StateDirOpt = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=200)] = 50,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON message list.")] = False,
) -> None:
    """Show persisted conversation history and dispatched run cards for a Zeus thread."""
    root, _, store = _open_store(workspace, state_dir)
    resolved_id = thread_id
    if resolved_id is None:
        thread = store.get_or_create_zeus_thread(workspace_root=root)
        resolved_id = thread.thread_id
    messages = store.list_zeus_messages(resolved_id, limit=limit)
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
        typer.echo(f"No messages in Zeus thread {resolved_id}.")
        return
    for msg in messages:
        typer.echo(f"#{msg.seq} [{msg.role}] {msg.content}")
        for run in msg.dispatched_runs:
            typer.echo(
                f"   -> {run.workflow_name} [{run.dispatch_mode}] {run.run_id}: {run.title}"
            )


@zeus_app.command("reset")
def cmd_reset(
    thread_id: Annotated[
        str | None,
        typer.Argument(help="Zeus thread ID (defaults to current workspace's pinned thread)."),
    ] = None,
    workspace: WorkspaceOpt = None,
    state_dir: StateDirOpt = None,
) -> None:
    """Clear persisted messages in a Zeus thread while keeping its pinned workspace binding."""
    root, _, store = _open_store(workspace, state_dir)
    resolved_id = thread_id
    if resolved_id is None:
        resolved_id = store.get_or_create_zeus_thread(workspace_root=root).thread_id
    try:
        deleted = store.reset_zeus_thread(resolved_id)
    except NotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Reset Zeus thread {resolved_id} (cleared {deleted} messages).")


__all__ = ["zeus_app"]
