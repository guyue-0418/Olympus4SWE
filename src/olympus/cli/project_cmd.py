"""``olympus project`` CLI: deterministic global project registry, provisioning, and context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from olympus.core.global_context import GlobalContextError
from olympus.core.global_store import GlobalStoreError
from olympus.core.provisioning_rules import (
    ProvisioningValidationError,
    validate_project_slug,
)
from olympus.session.provisioning import (
    ProjectProvisioner,
    ProjectProvisionError,
    ScaffoldKind,
)

project_app = typer.Typer(
    name="project",
    help="Manage global Olympus projects, isolated run stores, and Markdown context.",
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

_CLI_ERRORS = (
    ProvisioningValidationError,
    GlobalStoreError,
    GlobalContextError,
    ProjectProvisionError,
)


def _fail(exc: Exception) -> None:
    typer.echo(f"Error: {exc}", err=True)
    raise typer.Exit(code=1) from exc


@project_app.command("create")
def cmd_create(
    name: Annotated[str, typer.Argument(help="Human-readable project name.")],
    slug: Annotated[
        str | None,
        typer.Option("--slug", help="Optional explicit lowercase project slug."),
    ] = None,
    parent_dir: Annotated[
        Path | None,
        typer.Option(
            "--parent-dir",
            help="Existing allowed parent directory for the new project.",
        ),
    ] = None,
    init_git: Annotated[
        bool,
        typer.Option(
            "--git/--no-git",
            help="Initialize a git repository on branch 'main' (default: enabled).",
        ),
    ] = True,
    initial_commit: Annotated[
        bool,
        typer.Option(
            "--initial-commit/--no-initial-commit",
            help="Create a deterministic initial commit so HEAD exists for worktrees.",
        ),
    ] = True,
    scaffold: Annotated[
        ScaffoldKind,
        typer.Option("--scaffold", help="Initial scaffold preset: 'minimal' or 'none'."),
    ] = "minimal",
    description: Annotated[
        str,
        typer.Option("--description", help="Short project description for README and context."),
    ] = "",
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Create a new project directory, git repo, isolated RunStore, and global registry entry."""
    try:
        provisioner = ProjectProvisioner(olympus_home=home)
        result = provisioner.create_project(
            name=name,
            slug=slug,
            parent_dir=parent_dir,
            init_git=init_git,
            initial_commit=initial_commit,
            scaffold=scaffold,
            description=description,
        )
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    proj = result.project
    typer.echo(f"Created project {proj.slug} ({proj.project_id})")
    typer.echo(f"  root:    {proj.root_path}")
    typer.echo(f"  state:   {proj.state_dir}")
    typer.echo(f"  context: {proj.context_path}")
    if proj.is_git_repo:
        typer.echo(f"  git:     initialized (branch={proj.default_branch or 'main'})")


@project_app.command("register")
def cmd_register(
    path: Annotated[Path, typer.Argument(help="Path to an existing project directory.")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Optional display name (defaults to directory name)."),
    ] = None,
    slug: Annotated[
        str | None,
        typer.Option("--slug", help="Optional explicit lowercase project slug."),
    ] = None,
    description: Annotated[
        str,
        typer.Option("--description", help="Short project summary for context file."),
    ] = "",
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Register an existing directory without modifying any files inside it."""
    try:
        provisioner = ProjectProvisioner(olympus_home=home)
        result = provisioner.register_project(
            root_path=path,
            name=name,
            slug=slug,
            description=description,
        )
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    proj = result.project
    verb = "Already registered" if result.already_registered else "Registered"
    typer.echo(f"{verb} project {proj.slug} ({proj.project_id})")
    typer.echo(f"  root:    {proj.root_path}")
    typer.echo(f"  state:   {proj.state_dir}")
    typer.echo(f"  context: {proj.context_path}")


@project_app.command("list")
def cmd_list(
    include_archived: Annotated[
        bool,
        typer.Option("--include-archived", help="Include archived projects."),
    ] = False,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """List registered projects with read-only run counts."""
    try:
        provisioner = ProjectProvisioner(olympus_home=home, read_only=True)
        digests = provisioner.list_projects_with_counts(include_archived=include_archived)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(
            json.dumps(
                [digest.model_dump(mode="json") for digest in digests],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not digests:
        typer.echo("No registered projects found.")
        return

    for digest in digests:
        proj = digest.project
        counts = digest.counts
        attention_count = counts.awaiting_human + counts.paused + counts.failed
        typer.echo(
            f"{proj.slug}\t{proj.project_id}\tstatus={proj.status}\t"
            f"runs={counts.total} (running={counts.running}, "
            f"attention={attention_count}, completed={counts.completed})\t"
            f"root={proj.root_path}"
        )


@project_app.command("status")
def cmd_status(
    project_ref: Annotated[
        str,
        typer.Argument(help="Project ID, slug, or canonical root path."),
    ],
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Show read-only status digest, run counts, and attention runs for a project."""
    try:
        provisioner = ProjectProvisioner(olympus_home=home, read_only=True)
        digest = provisioner.get_project_status(project_ref)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(digest.model_dump_json(indent=2))
        return

    proj = digest.project
    counts = digest.counts
    typer.echo(f"{proj.name} [{proj.slug}] ({proj.project_id})")
    typer.echo(f"  status:       {proj.status}")
    typer.echo(f"  root:         {proj.root_path} (exists={digest.root_exists})")
    typer.echo(f"  state_dir:    {proj.state_dir} (db_exists={digest.state_db_exists})")
    if digest.state_db_error:
        typer.echo(f"  state_error:  {digest.state_db_error}")
    typer.echo(
        f"  runs:         total={counts.total}, running={counts.running}, "
        f"awaiting_human={counts.awaiting_human}, paused={counts.paused}, "
        f"completed={counts.completed}, failed={counts.failed}, cancelled={counts.cancelled}"
    )
    if digest.attention_runs:
        typer.echo("  attention:")
        for run in digest.attention_runs:
            typer.echo(f"    - {run.get('run_id')} [{run.get('status')}] {run.get('title')}")


@project_app.command("archive")
def cmd_archive(
    project_ref: Annotated[
        str,
        typer.Argument(help="Project ID, slug, or canonical root path."),
    ],
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Archive a project in the global registry while preserving its code and RunStore."""
    try:
        provisioner = ProjectProvisioner(olympus_home=home)
        record = provisioner.archive_project(project_ref)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(record.model_dump_json(indent=2))
        return

    typer.echo(f"Archived project {record.slug} ({record.project_id})")


@project_app.command("context")
def cmd_context(
    target: Annotated[
        str,
        typer.Argument(
            help="Context target: 'profile', 'handoff', 'project:<slug>', or a project slug."
        ),
    ],
    set_text: Annotated[
        str | None,
        typer.Option("--set", help="Replace context Markdown with TEXT."),
    ] = None,
    append_text: Annotated[
        str | None,
        typer.Option("--append", help="Append TEXT to context Markdown."),
    ] = None,
    home: HomeOpt = None,
    as_json: JsonOpt = False,
) -> None:
    """Read or update Markdown context for 'profile', 'handoff', or a project."""
    if set_text is not None and append_text is not None:
        typer.echo("Error: pass either --set or --append, not both.", err=True)
        raise typer.Exit(code=1)

    try:
        is_read_only = set_text is None and append_text is None
        provisioner = ProjectProvisioner(olympus_home=home, read_only=is_read_only)
        ctx = provisioner.context
        normalized_target = target.strip()

        if normalized_target == "profile":
            path = ctx.profile_path
            if set_text is not None:
                path = ctx.write_profile(set_text, mode="replace")
                action = "set"
            elif append_text is not None:
                path = ctx.write_profile(append_text, mode="append")
                action = "append"
            else:
                action = "read"
            content = ctx.read_profile()
        elif normalized_target == "handoff":
            path = ctx.handoff_path
            if set_text is not None:
                path = ctx.write_handoff(set_text, mode="replace")
                action = "set"
            elif append_text is not None:
                path = ctx.write_handoff(append_text, mode="append")
                action = "append"
            else:
                action = "read"
            content = ctx.read_handoff()
        else:
            project_ref = (
                normalized_target.removeprefix("project:").strip()
                if normalized_target.startswith("project:")
                else normalized_target
            )
            existing = provisioner.store.find_project(project_ref)
            slug = (
                existing.slug
                if existing is not None
                else validate_project_slug(project_ref)
            )
            path = ctx.project_context_path(slug)
            if set_text is not None:
                path = ctx.write_project_context(slug, set_text, mode="replace")
                action = "set"
            elif append_text is not None:
                path = ctx.write_project_context(slug, append_text, mode="append")
                action = "append"
            else:
                action = "read"
            content = ctx.read_project_context(slug)
    except _CLI_ERRORS as exc:
        _fail(exc)

    if as_json:
        typer.echo(
            json.dumps(
                {
                    "target": normalized_target,
                    "action": action,
                    "path": str(path),
                    "chars": len(content),
                    "content": content,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if action == "read":
        typer.echo(content, nl=not content.endswith("\n"))
    else:
        typer.echo(f"Updated {normalized_target} context ({len(content)} chars) at {path}")
