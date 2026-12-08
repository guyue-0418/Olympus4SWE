"""Behavior-driven CLI tests for ``olympus project`` commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from olympus.cli.app import app

runner = CliRunner()


def test_project_cli_end_to_end_create_list_status_archive_and_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "olympus-home"
    allowed = tmp_path / "workspace-root"
    allowed.mkdir()
    monkeypatch.setenv("OLYMPUS_PROJECT_ROOTS", str(allowed))

    # Create project (--json)
    create_res = runner.invoke(
        app,
        [
            "project",
            "create",
            "Solaris API",
            "--parent-dir",
            str(allowed),
            "--description",
            "Core API service",
            "--home",
            str(home),
            "--json",
        ],
    )
    assert create_res.exit_code == 0, create_res.output
    created = json.loads(create_res.stdout)
    assert created["project"]["slug"] == "solaris-api"
    assert created["initialized_git"] is True
    assert created["created_initial_commit"] is True

    # Reject creation outside allowed roots
    outside = tmp_path / "disallowed"
    outside.mkdir()
    bad_res = runner.invoke(
        app,
        [
            "project",
            "create",
            "Bad Project",
            "--parent-dir",
            str(outside),
            "--home",
            str(home),
        ],
    )
    assert bad_res.exit_code == 1

    # Register existing directory (--json) & idempotent re-register
    existing_dir = tmp_path / "legacy-tool"
    existing_dir.mkdir()
    reg_res = runner.invoke(
        app,
        [
            "project",
            "register",
            str(existing_dir),
            "--name",
            "Legacy Tool",
            "--home",
            str(home),
            "--json",
        ],
    )
    assert reg_res.exit_code == 0, reg_res.output
    reg_data = json.loads(reg_res.stdout)
    assert reg_data["project"]["slug"] == "legacy-tool"
    assert reg_data["already_registered"] is False

    reg_again = runner.invoke(
        app,
        [
            "project",
            "register",
            str(existing_dir),
            "--home",
            str(home),
            "--json",
        ],
    )
    assert reg_again.exit_code == 0, reg_again.output
    assert json.loads(reg_again.stdout)["already_registered"] is True

    # List active projects (--json)
    list_res = runner.invoke(app, ["project", "list", "--home", str(home), "--json"])
    assert list_res.exit_code == 0, list_res.output
    listed = json.loads(list_res.stdout)
    assert [item["project"]["slug"] for item in listed] == ["solaris-api", "legacy-tool"]

    # Status (--json and plain text)
    status_res = runner.invoke(
        app, ["project", "status", "solaris-api", "--home", str(home), "--json"]
    )
    assert status_res.exit_code == 0, status_res.output
    status_data = json.loads(status_res.stdout)
    assert status_data["root_exists"] is True
    assert status_data["state_db_exists"] is True
    assert status_data["counts"]["total"] == 0

    status_text = runner.invoke(app, ["project", "status", "solaris-api", "--home", str(home)])
    assert status_text.exit_code == 0, status_text.output
    assert "Solaris API" in status_text.stdout

    # Archive & verify list --include-archived
    archive_res = runner.invoke(
        app, ["project", "archive", "legacy-tool", "--home", str(home), "--json"]
    )
    assert archive_res.exit_code == 0, archive_res.output
    assert json.loads(archive_res.stdout)["status"] == "archived"

    active_only = json.loads(
        runner.invoke(app, ["project", "list", "--home", str(home), "--json"]).stdout
    )
    assert [item["project"]["slug"] for item in active_only] == ["solaris-api"]

    with_archived = json.loads(
        runner.invoke(
            app, ["project", "list", "--include-archived", "--home", str(home), "--json"]
        ).stdout
    )
    assert [item["project"]["slug"] for item in with_archived] == ["solaris-api", "legacy-tool"]

    # Context read/set/append for profile, handoff, and project slug
    set_profile = runner.invoke(
        app,
        [
            "project",
            "context",
            "profile",
            "--set",
            "# Profile\nLine 1",
            "--home",
            str(home),
            "--json",
        ],
    )
    assert set_profile.exit_code == 0, set_profile.output
    assert json.loads(set_profile.stdout)["action"] == "set"

    append_profile = runner.invoke(
        app,
        [
            "project",
            "context",
            "profile",
            "--append",
            "Line 2",
            "--home",
            str(home),
            "--json",
        ],
    )
    assert append_profile.exit_code == 0, append_profile.output
    assert json.loads(append_profile.stdout)["content"] == "# Profile\nLine 1\n\nLine 2"

    set_handoff = runner.invoke(
        app,
        ["project", "context", "handoff", "--set", "Next step: phase 1B", "--home", str(home)],
    )
    assert set_handoff.exit_code == 0, set_handoff.output
    read_handoff = runner.invoke(
        app, ["project", "context", "handoff", "--home", str(home)]
    )
    assert read_handoff.exit_code == 0
    assert "Next step: phase 1B" in read_handoff.stdout

    read_proj_ctx = runner.invoke(
        app, ["project", "context", "solaris-api", "--home", str(home), "--json"]
    )
    assert read_proj_ctx.exit_code == 0, read_proj_ctx.output
    assert "Core API service" in json.loads(read_proj_ctx.stdout)["content"]

    explicit_proj_ctx = runner.invoke(
        app,
        [
            "project",
            "context",
            "project:solaris-api",
            "--append",
            "Explicit project scope note",
            "--home",
            str(home),
            "--json",
        ],
    )
    assert explicit_proj_ctx.exit_code == 0, explicit_proj_ctx.output
    assert "Explicit project scope note" in json.loads(explicit_proj_ctx.stdout)["content"]

    # Reserved slugs 'profile' and 'handoff' cannot be used as project slugs
    reserved_create = runner.invoke(
        app,
        [
            "project",
            "create",
            "Profile",
            "--slug",
            "profile",
            "--parent-dir",
            str(allowed),
            "--home",
            str(home),
        ],
    )
    assert reserved_create.exit_code == 1

    # Both --set and --append rejected
    conflict_ctx = runner.invoke(
        app,
        [
            "project",
            "context",
            "profile",
            "--set",
            "a",
            "--append",
            "b",
            "--home",
            str(home),
        ],
    )
    assert conflict_ctx.exit_code == 1
