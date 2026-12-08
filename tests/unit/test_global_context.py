"""Behavior-driven unit tests for GlobalContextStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from olympus.core.global_context import GlobalContextError, GlobalContextStore


def test_profile_and_handoff_atomic_write_append_and_prev_backup(tmp_path: Path) -> None:
    ctx = GlobalContextStore(tmp_path / "olympus-home")
    assert ctx.read_profile() == ""
    assert ctx.read_handoff() == ""

    # First write creates file without .prev
    p_path = ctx.write_profile("# Profile v1\nPrefers concise output.")
    assert p_path.exists()
    assert not p_path.with_name("profile.md.prev").exists()

    # Overwrite backs up v1 to profile.md.prev
    ctx.write_profile("# Profile v2\nUpdated.")
    assert ctx.read_profile() == "# Profile v2\nUpdated."
    assert p_path.with_name("profile.md.prev").read_text(encoding="utf-8") == (
        "# Profile v1\nPrefers concise output."
    )

    # Append mode joins cleanly and updates .prev
    ctx.write_handoff("Handoff 1")
    ctx.write_handoff("Handoff 2", mode="append")
    assert ctx.read_handoff() == "Handoff 1\n\nHandoff 2"
    assert ctx.handoff_path.with_name("handoff.md.prev").read_text(encoding="utf-8") == "Handoff 1"

    # Bounded read truncates cleanly
    assert ctx.read_handoff(max_chars=9) == "Handoff 1"


def test_max_chars_enforcement_preserves_existing_file(tmp_path: Path) -> None:
    ctx = GlobalContextStore(tmp_path / "olympus-home", profile_max_chars=30)
    ctx.write_profile("Short valid profile")

    with pytest.raises(GlobalContextError):
        ctx.write_profile("x" * 31, mode="replace")

    with pytest.raises(GlobalContextError):
        ctx.write_profile("too much appended text", mode="append")

    # Original file remains intact
    assert ctx.read_profile() == "Short valid profile"


def test_ensure_project_context_is_idempotent(tmp_path: Path) -> None:
    ctx = GlobalContextStore(tmp_path / "olympus-home")
    repo = tmp_path / "my-app"
    repo.mkdir()

    path, created = ctx.ensure_project_context(
        "my-app",
        name="My App",
        root_path=repo,
        description="Initial description.",
    )
    assert created is True
    assert path == ctx.project_context_path("my-app")
    assert "Initial description." in ctx.read_project_context("my-app")

    ctx.write_project_context("my-app", "# Custom notes\nDo not clobber.")
    path2, created2 = ctx.ensure_project_context(
        "my-app",
        name="My App",
        root_path=repo,
        description="Should not overwrite",
    )
    assert created2 is False
    assert path2 == path
    assert ctx.read_project_context("my-app") == "# Custom notes\nDo not clobber."


def test_symlink_and_invalid_slug_rejection(tmp_path: Path) -> None:
    home = tmp_path / "olympus-home"
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")

    ctx = GlobalContextStore(home)
    ctx.context_dir.mkdir(parents=True)
    ctx.profile_path.symlink_to(outside)

    with pytest.raises(GlobalContextError):
        ctx.read_profile()
    with pytest.raises(GlobalContextError):
        ctx.write_profile("overwrite attempt")
    assert outside.read_text(encoding="utf-8") == "secret"

    # Reject symlinked .prev backup
    ctx.profile_path.unlink()
    ctx.write_profile("v1")
    ctx.profile_path.with_name("profile.md.prev").symlink_to(outside)
    with pytest.raises(GlobalContextError):
        ctx.write_profile("v2")
    assert outside.read_text(encoding="utf-8") == "secret"

    # Reject symlinked projects dir
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    ctx.projects_dir.symlink_to(outside_dir)
    with pytest.raises(GlobalContextError):
        ctx.write_project_context("demo", "hello")

    # Reject reserved or traversal slugs
    with pytest.raises(GlobalContextError):
        ctx.project_context_path("../escape")
    with pytest.raises(GlobalContextError):
        ctx.project_context_path("global")
    with pytest.raises(GlobalContextError):
        ctx.project_context_path("profile")
    with pytest.raises(GlobalContextError):
        ctx.project_context_path("handoff")


def test_concurrent_append_preserves_every_update(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    home = tmp_path / "olympus-home"
    ctx = GlobalContextStore(home)
    ctx.write_handoff("seed")

    entries = [f"entry-{idx:02d}" for idx in range(12)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(ctx.write_handoff, entry, mode="append")
            for entry in entries
        ]
        for fut in futures:
            fut.result()

    final_text = ctx.read_handoff()
    assert "seed" in final_text
    for entry in entries:
        assert entry in final_text
