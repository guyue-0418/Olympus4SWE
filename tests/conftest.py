"""Shared pytest fixtures for offline control-plane unit tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from olympus.harness.driver import (
    _is_external_driver_eligible,
    register_external_driver,
    unregister_external_driver,
)
from olympus.providers.base import LLMProvider
from tests.support.fake_driver import make_mock_provider_driver


def _is_mock_provider(provider: LLMProvider | None) -> bool:
    return provider is not None and not _is_external_driver_eligible(provider)


@pytest.fixture(autouse=True)
def _register_test_mock_driver(request: pytest.FixtureRequest) -> Iterator[None]:
    """Bind test-only ``MockProviderTestDriver`` for ``MockLLMProvider`` unit tests.

    Tests marked with ``@pytest.mark.real_driver_resolution`` opt out so they
    can exercise production ``auto`` resolution and failure modes unmodified.
    """
    if request.node.get_closest_marker("real_driver_resolution") is not None:
        yield
        return
    register_external_driver(
        "test_mock",
        make_mock_provider_driver,
        is_available=_is_mock_provider,
    )
    try:
        yield
    finally:
        unregister_external_driver("test_mock")
