"""Test-only AgentDriver backed by MockLLMProvider for offline control-plane unit tests.

Production Olympus4SWE forbids any built-in/native coding agent; all production
execution goes through external drivers (Pi, OpenCode, etc.). This lightweight
test double lives strictly under ``tests/`` and lets offline unit tests drive
deterministic ``MockLLMProvider`` sequences through the standard ``AgentDriver``
protocol without spawning external CLIs.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from olympus.core.contracts import ProviderTimeoutRetry, new_id
from olympus.core.store import RunStore
from olympus.harness.driver import (
    ActiveTurnHandle,
    DriverEvent,
    DriverTurnRequest,
    ExternalDriverContext,
    ModelProviderFactory,
    TurnOutcome,
)
from olympus.harness.receipt import build_turn_receipt
from olympus.providers.base import LLMProvider
from olympus.providers.types import ChatMessage
from olympus.tools.aci import WorkspaceToolkit


class _MockTurnHandle:
    """In-memory ActiveTurnHandle for cancellation and steering in unit tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._cancel_reason = ""
        self._steers: list[tuple[str, str]] = []

    @property
    def supports_steer(self) -> bool:
        return True

    def steer(self, guidance: str, *, source: str) -> bool:
        with self._lock:
            if self._cancelled:
                return False
            self._steers.append((guidance, source))
            return True

    def cancel(self, *, reason: str) -> None:
        with self._lock:
            self._cancelled = True
            self._cancel_reason = reason

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def cancel_reason(self) -> str:
        with self._lock:
            return self._cancel_reason

    def pop_steers(self) -> list[tuple[str, str]]:
        with self._lock:
            items = list(self._steers)
            self._steers.clear()
            return items


class MockProviderTestDriver:
    """Test-only ``AgentDriver`` adapter over an offline ``MockLLMProvider``."""

    name = "test_mock"
    records_usage_internally = True

    def __init__(
        self,
        *,
        provider: LLMProvider,
        store: RunStore | None = None,
        run_id: str | None = None,
        model_provider: ModelProviderFactory | None = None,
    ) -> None:
        self.provider = provider
        self.store = store
        self.run_id = run_id
        self.model_provider = model_provider

    @staticmethod
    def _write_trace(trace_path: Path | None, record: dict[str, Any]) -> None:
        if trace_path is None:
            return
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run_turn(
        self,
        request: DriverTurnRequest,
        *,
        on_event: DriverEvent | None = None,
        on_handle: Callable[[ActiveTurnHandle], None] | None = None,
    ) -> TurnOutcome:
        handle = _MockTurnHandle()
        if on_handle is not None:
            on_handle(handle)

        active_provider = self.provider
        if (
            request.model
            and self.model_provider is not None
            and request.model != self.provider.model_name
        ):
            active_provider = self.model_provider(request.model)

        toolkit = WorkspaceToolkit(
            request.workspace_path,
            read_only=request.read_only,
            env_root=request.env_root,
            allowed_write_scope=(
                list(request.write_scope) if request.strict_scope and request.write_scope else None
            ),
            forbidden_write_scope=list(request.forbidden_globs),
        )
        tools = () if request.disable_tools else toolkit.tool_specs()
        pre_tool_hook = toolkit.as_pre_tool_hook()

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=request.system_prompt),
            ChatMessage(role="user", content=request.user_prompt),
        ]

        max_steps = request.max_steps or 16
        total_in = 0
        total_out = 0
        steps_taken = 0
        turn_id = new_id("turn")
        receipt_events: list[dict[str, Any]] = []

        def _make_outcome(
            *,
            completed: bool,
            stop_reason: str,
            final_content: str,
        ) -> TurnOutcome:
            receipt = build_turn_receipt(
                turn_id=turn_id,
                actor=request.actor,
                task_id=request.task_id,
                events=receipt_events,
            )
            return TurnOutcome(
                completed=completed,
                stop_reason=stop_reason,
                final_content=final_content,
                steps_taken=steps_taken,
                total_input_tokens=total_in,
                total_output_tokens=total_out,
                receipt=receipt,
                driver_name=self.name,
            )

        def _record_retry(retry_id: str, phase: str) -> None:
            if (
                self.store is None
                or self.run_id is None
                or not request.task_id
                or request.lease_generation is None
            ):
                return
            record = ProviderTimeoutRetry(
                retry_id=retry_id,
                task_id=request.task_id,
                lease_generation=request.lease_generation,
                phase=phase,  # type: ignore[arg-type]
            )
            self.store.append_event(
                run_id=self.run_id,
                stage="orchestrate",
                event_type=ProviderTimeoutRetry.event_type,
                actor=request.actor,
                payload=record.model_dump(mode="json"),
            )

        for step in range(1, max_steps + 1):
            if handle.is_cancelled:
                return _make_outcome(
                    completed=False,
                    stop_reason=handle.cancel_reason or "cancelled",
                    final_content="",
                )

            for guidance, source in handle.pop_steers():
                messages.append(ChatMessage(role="user", content=guidance))
                if on_event is not None:
                    on_event("agent.steered", {"step": step, "source": source})
                self._write_trace(
                    request.trace_path,
                    {"event": "agent.steered", "step": step, "source": source},
                )

            reserved = False
            if self.store is not None and self.run_id is not None:
                try:
                    self.store.reserve_llm_call(
                        self.run_id,
                        actor=request.actor,
                        purpose=f"{self.name}_step_{step}",
                    )
                    reserved = True
                except ValueError:
                    return _make_outcome(
                        completed=False,
                        stop_reason="budget_exhausted",
                        final_content="",
                    )

            try:
                try:
                    resp = active_provider.complete(messages=messages, tools=tools)
                except TimeoutError:
                    retry_id = new_id("retry")
                    _record_retry(retry_id, "started")
                    try:
                        resp = active_provider.complete(messages=messages, tools=tools)
                    except Exception as retry_exc:  # noqa: BLE001
                        _record_retry(retry_id, "failed")
                        raise retry_exc
                    _record_retry(retry_id, "recovered")
            except Exception as exc:  # noqa: BLE001 - test double mirrors external error semantics
                if reserved and self.store is not None and self.run_id is not None:
                    self.store.settle_llm_call(
                        self.run_id,
                        actor=request.actor,
                        cancelled=True,
                    )
                if request.read_only:
                    raise RuntimeError(f"provider_error: {exc}") from exc
                return _make_outcome(
                    completed=False,
                    stop_reason=f"provider_error: {exc}",
                    final_content="",
                )

            steps_taken += 1
            total_in += resp.usage.input_tokens
            total_out += resp.usage.output_tokens
            receipt_events.append(
                {
                    "kind": "llm",
                    "input_tokens": resp.usage.input_tokens,
                    "output_tokens": resp.usage.output_tokens,
                }
            )
            if reserved and self.store is not None and self.run_id is not None:
                self.store.settle_llm_call(
                    self.run_id,
                    actor=request.actor,
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                )

            if resp.content:
                if on_event is not None:
                    on_event("text_delta", {"text": resp.content, "replace": True})
                self._write_trace(
                    request.trace_path,
                    {"event": "text_delta", "step": step, "text": resp.content},
                )

            messages.append(
                ChatMessage(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                )
            )
            if not resp.tool_calls:
                return _make_outcome(
                    completed=True,
                    stop_reason="completed",
                    final_content=resp.content,
                )

            for tc in resp.tool_calls:
                if handle.is_cancelled:
                    return _make_outcome(
                        completed=False,
                        stop_reason=handle.cancel_reason or "cancelled",
                        final_content="",
                    )
                t0 = time.monotonic()
                if on_event is not None:
                    on_event(
                        "agent.tool_started",
                        {"step": step, "tool": tc.name},
                    )
                allowed, reason = pre_tool_hook(tc.name, tc.arguments)
                if not allowed:
                    output = f"BLOCKED: {reason}"
                    status = "blocked"
                else:
                    output = toolkit.execute(tc.name, tc.arguments)
                    status = "error" if output.startswith("Error:") else "ok"
                duration_ms = int((time.monotonic() - t0) * 1000)
                receipt_events.append(
                    {
                        "kind": "pre_tool_blocked" if status == "blocked" else "tool_end",
                        "tool": tc.name,
                        "is_error": status == "error",
                        "duration_ms": duration_ms,
                    }
                )
                if on_event is not None:
                    on_event(
                        "agent.tool_finished",
                        {
                            "step": step,
                            "tool": tc.name,
                            "status": status,
                            "duration_ms": duration_ms,
                            "error_signature": "" if status == "ok" else output[:120],
                        },
                    )
                self._write_trace(
                    request.trace_path,
                    {
                        "event": "tool_end",
                        "step": step,
                        "tool": tc.name,
                        "status": status,
                        "duration_ms": duration_ms,
                        "arguments": tc.arguments,
                        "output": output,
                    },
                )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=output,
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )

        return _make_outcome(
            completed=False,
            stop_reason="max_steps_exceeded",
            final_content="",
        )


def make_mock_provider_driver(ctx: ExternalDriverContext) -> MockProviderTestDriver:
    if ctx.provider is None:
        raise ValueError("MockProviderTestDriver requires a MockLLMProvider instance")
    return MockProviderTestDriver(
        provider=ctx.provider,
        store=ctx.store,
        run_id=ctx.run_id,
        model_provider=ctx.model_provider,
    )
