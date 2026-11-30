"""Tests enforcing external-driver-only resolution and zero custom native coding agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from olympus.harness.driver import (
    DriverRegistry,
    DriverTurnRequest,
    ExecutionDriversConfig,
    ExternalDriverUnavailableError,
    TurnOutcome,
    default_driver_factories,
    register_external_driver,
    resolve_driver_spec,
    unregister_external_driver,
)
from olympus.providers.types import LLMResponse, MockLLMProvider


class _StubExternalProvider:
    model_name = "demo-model"
    provider_name = "demo"
    supports_external_driver = True

    def complete(self, *, messages: Any, tools: Any = (), temperature: float = 0.0) -> LLMResponse:
        del messages, tools, temperature
        return LLMResponse(content="ok")


class _CustomExternalDriver:
    name = "custom_cli"

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: Any = None,
        on_handle: Any = None,
    ) -> TurnOutcome:
        del request, on_event, on_handle
        return TurnOutcome(
            completed=True,
            stop_reason="completed",
            final_content="custom-ok",
            steps_taken=1,
            driver_name=self.name,
        )


@pytest.mark.parametrize("bad_spec", ["native", "NATIVE", "native@demo-model"])
def test_native_driver_spec_rejected_everywhere(bad_spec: str) -> None:
    with pytest.raises(ValueError, match="removed"):
        ExecutionDriversConfig(worker_driver=bad_spec)
    with pytest.raises(ValueError, match="removed"):
        ExecutionDriversConfig(reviewer_driver=bad_spec)
    with pytest.raises(ValueError, match="removed"):
        ExecutionDriversConfig(stage_driver=bad_spec)
    with pytest.raises(ValueError, match="removed"):
        ExecutionDriversConfig(role_drivers={"builder": bad_spec})
    with pytest.raises(ValueError, match="removed"):
        resolve_driver_spec(bad_spec, provider=_StubExternalProvider())
    with pytest.raises(ValueError, match="removed"):
        DriverRegistry().resolve(bad_spec)


def test_registry_and_plugin_hook_reject_native_name() -> None:
    with pytest.raises(ValueError, match="removed"):
        DriverRegistry({"native": _CustomExternalDriver()})
    for bad_name in (
        "native",
        "auto",
        "pi",
        "opencode",
        "native@other",
        "bad name",
        " foo",
        "foo\t",
        "foo@bar",
    ):
        with pytest.raises(ValueError, match="Invalid external driver name"):
            register_external_driver(bad_name, lambda _ctx: _CustomExternalDriver())


@pytest.mark.real_driver_resolution
def test_self_unregistering_probe_does_not_abort_auto_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import olympus.harness.opencode as opencode_mod
    import olympus.harness.pi as pi_mod

    monkeypatch.setattr(pi_mod, "pi_available", lambda: False)
    monkeypatch.setattr(opencode_mod, "opencode_available", lambda: True)

    def _self_removing_probe(_provider: Any) -> bool:
        unregister_external_driver("ephemeral_plugin")
        return False

    register_external_driver(
        "ephemeral_plugin",
        lambda _ctx: _CustomExternalDriver(),
        is_available=_self_removing_probe,
    )
    try:
        resolved = resolve_driver_spec("auto", provider=_StubExternalProvider())
        assert resolved == "opencode@demo-model"
    finally:
        unregister_external_driver("ephemeral_plugin")


def test_session_runner_recovers_legacy_native_run_with_explicit_override(
    tmp_path: Path,
) -> None:
    from olympus.core.store import RunStore
    from olympus.graph.loader import load_workflow
    from olympus.session.runner import SessionConfig, SessionRunner

    repo = tmp_path / "repo"
    repo.mkdir()
    state_dir = tmp_path / "state"
    store = RunStore(state_dir / "olympus.db")
    run_id = store.create_run(
        title="Legacy native run",
        execution_drivers={
            "stage_driver": "native",
            "worker_driver": "auto",
            "reviewer_driver": "auto",
            "role_drivers": {"builder": "native"},
        },
    )
    definition = load_workflow("repo_fast_patch")

    # Without override, legacy persisted "native" still fails validation.
    unpatched = SessionRunner(
        SessionConfig(workspace_root=repo, state_dir=state_dir, provider="mock")
    )
    with pytest.raises(ValueError, match="removed"):
        unpatched._runtime(run_id, definition)

    # With explicit overrides (including unnormalized role key casing/whitespace), recovery works.
    overridden = SessionRunner(
        SessionConfig(
            workspace_root=repo,
            state_dir=state_dir,
            provider="mock",
            stage_driver="opencode",
            role_drivers={" BUILDER ": "opencode"},
        )
    )
    runtime = overridden._runtime(run_id, definition)
    assert runtime.execution_drivers.stage_driver == "opencode"
    assert runtime.execution_drivers.role_drivers["builder"] == "opencode"


@pytest.mark.real_driver_resolution
def test_auto_fails_closed_without_external_drivers(monkeypatch: pytest.MonkeyPatch) -> None:
    import olympus.harness.opencode as opencode_mod
    import olympus.harness.pi as pi_mod

    monkeypatch.setattr(pi_mod, "pi_available", lambda: False)
    monkeypatch.setattr(opencode_mod, "opencode_available", lambda: False)

    with pytest.raises(ExternalDriverUnavailableError, match="No external coding agent"):
        resolve_driver_spec("auto", provider=_StubExternalProvider())
    with pytest.raises(ExternalDriverUnavailableError, match="No external coding agent"):
        resolve_driver_spec("auto", provider=MockLLMProvider())


@pytest.mark.real_driver_resolution
def test_auto_prefers_pi_then_opencode(monkeypatch: pytest.MonkeyPatch) -> None:
    import olympus.harness.opencode as opencode_mod
    import olympus.harness.pi as pi_mod

    provider = _StubExternalProvider()
    monkeypatch.setattr(pi_mod, "pi_available", lambda: True)
    monkeypatch.setattr(opencode_mod, "opencode_available", lambda: True)
    assert resolve_driver_spec("auto", provider=provider) == "pi@demo-model"
    assert resolve_driver_spec("auto@override-model", provider=provider) == "pi@override-model"

    monkeypatch.setattr(pi_mod, "pi_available", lambda: False)
    assert resolve_driver_spec("auto", provider=provider) == "opencode@demo-model"


@pytest.mark.real_driver_resolution
def test_register_external_driver_supports_future_agents(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import olympus.harness.opencode as opencode_mod
    import olympus.harness.pi as pi_mod

    monkeypatch.setattr(pi_mod, "pi_available", lambda: False)
    monkeypatch.setattr(opencode_mod, "opencode_available", lambda: False)

    register_external_driver(
        "custom_cli",
        lambda _ctx: _CustomExternalDriver(),
        is_available=lambda _provider: True,
    )
    try:
        resolved = resolve_driver_spec("auto", provider=_StubExternalProvider())
        assert resolved == "custom_cli@demo-model"
        registry = DriverRegistry().with_factories(
            default_driver_factories(store=None, run_id=None, provider=_StubExternalProvider())
        )
        driver, model = registry.resolve(resolved)
        assert model == "demo-model"
        outcome = driver.run_turn(
            DriverTurnRequest(
                workspace_path=tmp_path,
                env_root=tmp_path,
                system_prompt="sys",
                user_prompt="user",
                actor="worker",
            )
        )
        assert outcome.completed and outcome.driver_name == "custom_cli"
    finally:
        unregister_external_driver("custom_cli")
