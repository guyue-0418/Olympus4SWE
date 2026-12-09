"""Tests for read-only global/project Markdown context injection into Project Hermes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from olympus.cli.app import app
from olympus.core.global_context import GlobalContextStore
from olympus.core.store import RunStore
from olympus.providers.types import LLMResponse, MockLLMProvider, UsageStats
from olympus.session.hermes import (
    HermesConfig,
    HermesService,
    resolve_hermes_context_snippets,
)
from olympus.session.provisioning import ProjectProvisioner


def test_resolve_hermes_context_snippets_zero_side_effects_when_absent(tmp_path: Path) -> None:
    missing_home = tmp_path / "never_created_home"
    workspace = tmp_path / "some_repo"
    workspace.mkdir()

    profile_ctx, project_ctx = resolve_hermes_context_snippets(
        workspace, olympus_home=missing_home
    )
    assert profile_ctx == ""
    assert project_ctx == ""
    assert not missing_home.exists()


def test_hermes_injects_bounded_global_and_project_context_and_skips_archived(
    tmp_path: Path,
) -> None:
    home = tmp_path / "olympus_home"
    root = tmp_path / "projects"
    root.mkdir()

    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=(root,))
    active_proj = provisioner.create_project(
        name="Payments", slug="payments", parent_dir=root, description="Handles billing."
    ).project

    ctx_store = GlobalContextStore(home)
    ctx_store.write_profile("P" * 4_000, mode="replace", max_chars=5_000)
    ctx_store.write_project_context("payments", "J" * 3_000, mode="replace", max_chars=4_000)

    # Active project receives bounded snippets (3000 / 2000)
    global_snip, project_snip = resolve_hermes_context_snippets(
        active_proj.root_path, olympus_home=home
    )
    assert len(global_snip) == 3_000
    assert len(project_snip) == 2_000

    # Verify HermesService preamble includes both read-only sections and enforces caps
    provider = MockLLMProvider(
        responses=[
            LLMResponse(
                content="Understood.",
                usage=UsageStats(input_tokens=10, output_tokens=5),
            )
        ]
    )
    store = RunStore(Path(active_proj.state_dir) / "olympus.db")
    hermes = HermesService(
        store=store,
        provider=provider,
        config=HermesConfig(
            workspace_root=Path(active_proj.root_path),
            global_context_snippet="G" * 3_500,
            project_context_snippet="X" * 2_500,
        ),
    )
    hermes.send_message("Summarize current rules.")
    system_prompt = provider.recorded_requests[0][0][0].content
    assert "## Global Preferences & Rules (Read-Only)" in system_prompt
    assert "## Project Context (Read-Only)" in system_prompt
    assert "G" * 3_000 in system_prompt
    assert "G" * 3_001 not in system_prompt
    assert "X" * 2_000 in system_prompt
    assert "X" * 2_001 not in system_prompt

    # Archiving project skips project context while keeping global profile
    provisioner.archive_project("payments")
    global_after, project_after = resolve_hermes_context_snippets(
        active_proj.root_path, olympus_home=home
    )
    assert len(global_after) == 3_000
    assert project_after == ""


def test_resolve_hermes_context_snippets_handles_symlink_profile_cleanly(tmp_path: Path) -> None:
    home = tmp_path / "olympus_home"
    ctx_dir = home / "context"
    ctx_dir.mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")
    (ctx_dir / "profile.md").symlink_to(secret)

    global_snip, project_snip = resolve_hermes_context_snippets(None, olympus_home=home)
    assert global_snip == ""
    assert project_snip == ""


def test_hermes_cli_project_flag_resolves_root_state_dir_and_injects_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "olympus_home"
    root = tmp_path / "projects"
    root.mkdir()

    provisioner = ProjectProvisioner(olympus_home=home, allowed_roots=(root,))
    proj = provisioner.create_project(
        name="Ledger App",
        slug="ledger-app",
        parent_dir=root,
        description="Double-entry accounting engine.",
    ).project
    GlobalContextStore(home).write_profile(
        "- Always preserve strict decimal precision.", mode="replace"
    )

    fake_provider = MockLLMProvider(
        responses=[
            LLMResponse(
                content="Ledger Hermes ready.",
                usage=UsageStats(input_tokens=15, output_tokens=5),
            )
        ]
    )
    monkeypatch.setattr(
        "olympus.cli.hermes_cmd.build_session_provider",
        lambda **kwargs: fake_provider,
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "hermes",
            "ask",
            "Check project readiness",
            "--project",
            "ledger-app",
            "--home",
            str(home),
            "--record-only",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["thread"]["workspace_root"] == proj.root_path
    assert (Path(proj.state_dir) / "olympus.db").is_file()

    # Verify both global profile and project context were injected into the system prompt
    system_prompt = fake_provider.recorded_requests[0][0][0].content
    assert "Always preserve strict decimal precision." in system_prompt
    assert "Double-entry accounting engine." in system_prompt

    # Verify threads & history also resolve via --project
    threads_res = runner.invoke(
        app,
        ["hermes", "threads", "--project", "ledger-app", "--home", str(home), "--json"],
    )
    assert threads_res.exit_code == 0, threads_res.output
    assert len(json.loads(threads_res.output)) == 1

    history_res = runner.invoke(
        app,
        ["hermes", "history", "--project", "ledger-app", "--home", str(home), "--json"],
    )
    assert history_res.exit_code == 0, history_res.output
    assert len(json.loads(history_res.output)) == 2
