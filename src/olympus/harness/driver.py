"""Execution contract for external coding agent harnesses.

Shipped drivers: Pi, OpenCode, and Claude Code; third-party harnesses register
through :func:`register_external_driver`.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from pydantic import Field, StringConstraints, field_validator

from olympus.core.contracts import StrictModel
from olympus.providers.base import LLMProvider, MockLLMProvider

if TYPE_CHECKING:
    from olympus.core.store import RunStore

DriverEvent = Callable[[str, dict[str, Any]], None]
DriverFactory = Callable[[], "AgentDriver"]
ModelProviderFactory = Callable[[str], LLMProvider]


@dataclass(frozen=True)
class ExternalDriverContext:
    """Context passed to registered external driver factories."""

    store: RunStore | None
    run_id: str | None
    provider: LLMProvider | None
    execution_drivers: ExecutionDriversConfig
    model_provider: ModelProviderFactory | None = None


ExternalDriverFactory = Callable[[ExternalDriverContext], "AgentDriver"]
DriverAvailabilityProbe = Callable[[LLMProvider | None], bool]
NonEmptySetting = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_REMOVED_NATIVE_ERROR = (
    "Custom native coding agent has been removed; configure an external driver "
    "('pi', 'opencode', 'claude_code', or 'auto')."
)


class ExternalDriverUnavailableError(RuntimeError):
    """Raised when ``auto`` cannot find any available external coding agent driver."""


def _reject_native_spec(spec: str) -> str:
    cleaned = spec.strip()
    name = cleaned.partition("@")[0].strip().lower()
    if name == "native":
        raise ValueError(_REMOVED_NATIVE_ERROR)
    return cleaned


_RESERVED_DRIVER_NAMES: frozenset[str] = frozenset(
    {"native", "auto", "pi", "opencode", "codebuddy", "codex", "claude_code"}
)
_EXTRA_DRIVERS_LOCK = threading.Lock()
_EXTRA_EXTERNAL_DRIVERS: dict[
    str, tuple[ExternalDriverFactory, DriverAvailabilityProbe | None]
] = {}


def register_external_driver(
    name: str,
    factory: ExternalDriverFactory,
    *,
    is_available: DriverAvailabilityProbe | None = None,
) -> None:
    """Register an additional external coding agent driver (e.g. future CLIs or test doubles)."""
    if (
        not name
        or "@" in name
        or any(ch.isspace() for ch in name)
        or name.lower() in _RESERVED_DRIVER_NAMES
    ):
        raise ValueError(f"Invalid external driver name {name!r}")
    cleaned = name.lower()
    with _EXTRA_DRIVERS_LOCK:
        _EXTRA_EXTERNAL_DRIVERS[cleaned] = (factory, is_available)


def unregister_external_driver(name: str) -> None:
    """Remove a previously registered external coding agent driver."""
    with _EXTRA_DRIVERS_LOCK:
        _EXTRA_EXTERNAL_DRIVERS.pop(name.strip().lower(), None)

# Pi ``--thinking`` levels per its documented thinkingLevelMap scale.
VALID_THINKING_LEVELS = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max"}
)
_VALID_THINKING_LEVELS = VALID_THINKING_LEVELS


IsolationProfile = Literal["hermetic", "native"]


class DriverTurnRequest(StrictModel):
    workspace_path: Path
    env_root: Path
    system_prompt: str
    user_prompt: str
    actor: str
    task_id: str | None = None
    lease_generation: int | None = None
    read_only: bool = False
    disable_tools: bool = False
    strict_scope: bool = True
    write_scope: list[str] = Field(default_factory=list)
    forbidden_globs: list[str] = Field(default_factory=list)
    max_steps: int | None = Field(default=None, ge=1)
    trace_path: Path | None = None
    model: str | None = None
    pi_provider: str | None = None
    thinking_level: str | None = None
    context_window: int | None = Field(default=None, ge=1024)
    isolation_profile: IsolationProfile = "hermetic"
    session_dir: Path | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class TurnOutcome:
    completed: bool
    stop_reason: str
    final_content: str
    steps_taken: int
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_reasoning_tokens: int = 0
    receipt: dict[str, Any] = field(default_factory=dict)
    driver_name: str = ""
    native_session_persisted: bool = False


class ActiveTurnHandle(Protocol):
    @property
    def supports_steer(self) -> bool: ...

    def steer(self, guidance: str, *, source: str) -> bool: ...

    def cancel(self, *, reason: str) -> None: ...


class AgentDriver(Protocol):
    """Publish a handle before execution and emit callbacks during the turn.

    Tool milestones use agent.tool_started / agent.tool_finished, with step,
    tool and (for completion) status, duration_ms and error_signature.
    agent.steered carries the source of guidance. text_delta carries text,
    with replace=True when a driver supplies a complete message.
    Drivers own local JSONL traces. Finished tools use event="tool_end" with
    the milestone's tool fields plus arguments and output. Text records use
    event="text_delta" with the corresponding text payload.
    """

    name: str

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome: ...


_STAGE_ROLES: frozenset[str] = frozenset(
    {"stage", "explorer", "architect", "planner", "aligner", "designer"}
)
_REVIEWER_ROLES: frozenset[str] = frozenset(
    {
        "reviewer",
        "interrogator",
        "thermo_reviewer",
        "verifier",
        "judge",
        "arena_judge",
        "critic",
    }
)
_WORKER_ROLES: frozenset[str] = frozenset(
    {"worker", "builder", "hygiene", "arena_runner", "hillclimber"}
)


def _omit_empty_mapping(value: object) -> bool:
    return not value


class ExecutionDriversConfig(StrictModel):
    stage_driver: NonEmptySetting = "auto"
    worker_driver: NonEmptySetting = "auto"
    reviewer_driver: NonEmptySetting = "auto"
    role_drivers: dict[NonEmptySetting, NonEmptySetting] = Field(
        default_factory=dict,
        exclude_if=_omit_empty_mapping,
    )
    monitor_model: NonEmptySetting | None = None
    pi_provider: NonEmptySetting | None = None
    thinking_level: NonEmptySetting | None = None
    context_window: int | None = Field(default=None, ge=1024)

    @field_validator("stage_driver", "worker_driver", "reviewer_driver", mode="before")
    @classmethod
    def _reject_removed_native(cls, value: object) -> object:
        if isinstance(value, str) and value.strip():
            return _reject_native_spec(value)
        return value

    @field_validator("role_drivers", mode="before")
    @classmethod
    def _normalize_role_drivers(cls, value: object) -> object:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(
                f"role_drivers must be a mapping, got {type(value).__name__}"
            )
        normalized: dict[str, str] = {}
        for raw_role, raw_spec in value.items():
            if not isinstance(raw_role, str) or not raw_role.strip():
                raise ValueError(f"role_drivers keys must be non-empty strings, got {raw_role!r}")
            if not isinstance(raw_spec, str) or not raw_spec.strip():
                raise ValueError(
                    f"role_drivers[{raw_role!r}] must be a non-empty string, got {raw_spec!r}"
                )
            normalized[raw_role.strip().lower()] = _reject_native_spec(raw_spec)
        return normalized

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _normalize_thinking_level(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"thinking_level must be a string, got {type(value).__name__}")
        normalized = value.strip().lower()
        if not normalized:
            return None
        if normalized not in VALID_THINKING_LEVELS:
            raise ValueError(
                f"Invalid thinking_level {value!r}; expected one of "
                f"{', '.join(sorted(VALID_THINKING_LEVELS))}"
            )
        return normalized

    def resolve_driver_for_role(self, role: str | None) -> str:
        """Return the driver spec for ``role``, falling back cleanly to coarse slots."""
        if role is not None:
            normalized = role.strip().lower()
            if normalized:
                explicit = self.role_drivers.get(normalized)
                if explicit is not None:
                    return explicit
                if normalized in _REVIEWER_ROLES:
                    return self.reviewer_driver
                if normalized in _STAGE_ROLES:
                    return self.stage_driver
                if normalized in _WORKER_ROLES:
                    return self.worker_driver
        return self.worker_driver

    @classmethod
    def resolve(
        cls,
        *,
        stage_driver: str | None = None,
        worker_driver: str | None = None,
        reviewer_driver: str | None = None,
        role_drivers: Mapping[str, str] | None = None,
        monitor_model: str | None = None,
        pi_provider: str | None = None,
        thinking_level: str | None = None,
        context_window: int | None = None,
    ) -> ExecutionDriversConfig:
        explicit = {
            "stage_driver": stage_driver,
            "worker_driver": worker_driver,
            "reviewer_driver": reviewer_driver,
            "monitor_model": monitor_model,
            "pi_provider": pi_provider,
            "thinking_level": thinking_level,
        }
        values: dict[str, Any] = {}
        for field_name, value in explicit.items():
            if value is not None:
                values[field_name] = value
            elif setting := os.getenv(f"OLYMPUS_{field_name.upper()}", "").strip():
                values[field_name] = setting
        merged_roles: dict[str, str] = {}
        raw_roles_env = os.getenv("OLYMPUS_ROLE_DRIVERS", "").strip()
        if raw_roles_env:
            try:
                parsed_roles = json.loads(raw_roles_env)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid OLYMPUS_ROLE_DRIVERS JSON: {exc.msg}"
                ) from exc
            if not isinstance(parsed_roles, Mapping):
                raise ValueError("Invalid OLYMPUS_ROLE_DRIVERS: expected a JSON object")
            for raw_role, raw_spec in parsed_roles.items():
                key = raw_role.strip().lower() if isinstance(raw_role, str) else raw_role
                merged_roles[key] = raw_spec
        if role_drivers is not None:
            for raw_role, raw_spec in role_drivers.items():
                key = raw_role.strip().lower() if isinstance(raw_role, str) else raw_role
                merged_roles[key] = raw_spec
        if merged_roles:
            values["role_drivers"] = merged_roles
        raw_window = os.getenv("OLYMPUS_CONTEXT_WINDOW", "").strip()
        if context_window is not None:
            values["context_window"] = context_window
        elif raw_window:
            try:
                values["context_window"] = int(raw_window)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid OLYMPUS_CONTEXT_WINDOW {raw_window!r}: not an integer"
                ) from exc
        return cls.model_validate(values)


def _is_external_driver_eligible(provider: LLMProvider | None) -> bool:
    """Allow ``auto`` to choose Pi only for real remote providers (never test doubles)."""
    if provider is None or isinstance(provider, MockLLMProvider):
        return False
    if str(getattr(provider, "provider_name", "") or "").strip().lower() == "mock":
        return False
    if getattr(provider, "supports_external_driver", False) is True:
        return True
    from olympus.providers.auth import PooledProvider

    return isinstance(provider, PooledProvider)


def resolve_driver_spec(
    spec: str,
    *,
    provider: LLMProvider | None,
) -> str:
    """Resolve ``auto``/``auto@<model>`` strictly to an available external agent driver.

    Never falls back to any custom built-in coding agent. Resolution order for ``auto``:
    1. Registered extra external drivers whose availability probe passes.
    2. ``pi`` (when ``pi_available()`` on an external-driver-eligible provider).
    3. ``opencode`` (when ``opencode_available()`` on an external-driver-eligible provider).
    4. ``codebuddy`` (when ``codebuddy_available()`` on an external-driver-eligible provider).
    5. ``claude_code`` (when ``claude_code_available()`` on an external-driver-eligible provider).
    Raises :class:`ExternalDriverUnavailableError` if none is available.
    """
    cleaned = _reject_native_spec(spec)
    name, _, raw_model = cleaned.partition("@")
    if name != "auto":
        return cleaned
    model = raw_model.strip() or str(getattr(provider, "model_name", "") or "").strip()

    with _EXTRA_DRIVERS_LOCK:
        extra_entries = list(_EXTRA_EXTERNAL_DRIVERS.items())
    for extra_name, (_factory, probe) in extra_entries:
        if probe is None or probe(provider):
            return f"{extra_name}@{model}" if model else extra_name

    if _is_external_driver_eligible(provider):
        from olympus.harness.codebuddy import codebuddy_available
        from olympus.harness.opencode import opencode_available
        from olympus.harness.pi import pi_available

        if pi_available():
            return f"pi@{model}" if model else "pi"
        if opencode_available():
            return f"opencode@{model}" if model else "opencode"
        if codebuddy_available():
            return f"codebuddy@{model}" if model else "codebuddy"
        from olympus.harness.claude_code import claude_code_available

        if claude_code_available():
            return f"claude_code@{model}" if model else "claude_code"

    raise ExternalDriverUnavailableError(
        "No external coding agent driver is available (checked: pi, opencode, codebuddy, "
        "claude_code). Install Pi (https://github.com/badlogic/pi-mono), OpenCode "
        "(https://opencode.ai), CodeBuddy (https://www.codebuddy.ai/docs/cli), or Claude "
        "Code (https://code.claude.com), or configure an explicit registered external "
        "driver. Custom native coding agent fallback has been removed."
    )


class DriverRegistry:
    """Resolve external agent driver specs against explicit drivers and lazy factories."""

    def __init__(
        self,
        drivers: Mapping[str, AgentDriver] | None = None,
        *,
        factories: Mapping[str, DriverFactory] | None = None,
    ) -> None:
        for key in (*(drivers or ()), *(factories or ())):
            if str(key).strip().lower() == "native":
                raise ValueError(_REMOVED_NATIVE_ERROR)
        self._drivers = dict(drivers or {})
        self._factories = dict(factories or {})
        self._built: dict[str, AgentDriver] = {}

    def explicit_driver_names(self) -> tuple[str, ...]:
        return tuple(self._drivers.keys())

    def with_factories(self, factories: Mapping[str, DriverFactory]) -> DriverRegistry:
        """Return a registry that keeps explicit drivers and adds lazy default drivers."""
        merged = dict(self._factories)
        merged.update(factories)
        return DriverRegistry(self._drivers, factories=merged)

    @staticmethod
    def _split_spec(spec: str) -> tuple[str, str | None]:
        cleaned = _reject_native_spec(spec)
        name, separator, raw_model = cleaned.partition("@")
        model = raw_model.strip() or None
        if separator and model is None:
            raise ValueError(f"Missing model override in driver spec {spec!r}")
        return name, model

    def _build(self, name: str) -> AgentDriver:
        if name in self._drivers:
            return self._drivers[name]
        if name in self._factories:
            built = self._built.get(name)
            if built is None:
                built = self._factories[name]()
                self._built[name] = built
            return built
        registered = sorted({*self._drivers, *self._factories})
        raise ValueError(
            f"Unknown agent driver {name!r}; registered external drivers: "
            f"{', '.join(registered)}"
        )

    def resolve(self, spec: str) -> tuple[AgentDriver, str | None]:
        """Resolve an external driver spec to ``(driver, model_override)``."""
        name, model = self._split_spec(spec)
        return self._build(name), model

    def resolve_external(self, spec: str) -> tuple[AgentDriver, str | None]:
        """Alias of :meth:`resolve` (all drivers are external)."""
        return self.resolve(spec)


def default_driver_factories(
    *,
    store: RunStore | None,
    run_id: str | None,
    provider: LLMProvider | None = None,
    execution_drivers: ExecutionDriversConfig | None = None,
    model_provider: ModelProviderFactory | None = None,
) -> dict[str, DriverFactory]:
    """Lazily build the external drivers shipped with Olympus (never at import time)."""
    from olympus.harness.claude_code import ClaudeCodeDriver
    from olympus.harness.codebuddy import CodeBuddyDriver
    from olympus.harness.codex import CodexDriver
    from olympus.harness.opencode import OpenCodeDriver
    from olympus.harness.pi import PiDriver

    settings = execution_drivers or ExecutionDriversConfig()
    pi_provider = settings.pi_provider
    thinking_level = settings.thinking_level
    context_window = settings.context_window
    factories: dict[str, DriverFactory] = {
        "codex": lambda: CodexDriver(store=store, run_id=run_id),
        "pi": lambda: PiDriver(
            store=store,
            run_id=run_id,
            provider=provider,
            pi_provider=pi_provider,
            thinking_level=thinking_level,
            context_window=context_window,
        ),
        "opencode": lambda: OpenCodeDriver(
            store=store,
            run_id=run_id,
            provider=provider,
            context_window=context_window,
        ),
        "codebuddy": lambda: CodeBuddyDriver(
            store=store,
            run_id=run_id,
            context_window=context_window,
        ),
        "claude_code": lambda: ClaudeCodeDriver(
            store=store,
            run_id=run_id,
            provider=provider,
        ),
    }

    ctx = ExternalDriverContext(
        store=store,
        run_id=run_id,
        provider=provider,
        execution_drivers=settings,
        model_provider=model_provider,
    )

    def _bind_extra(factory_fn: ExternalDriverFactory) -> DriverFactory:
        return lambda: factory_fn(ctx)

    with _EXTRA_DRIVERS_LOCK:
        extra_entries = list(_EXTRA_EXTERNAL_DRIVERS.items())
    for extra_name, (extra_factory, _probe) in extra_entries:
        factories[extra_name] = _bind_extra(extra_factory)
    return factories
