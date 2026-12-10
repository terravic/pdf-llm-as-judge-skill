"""Shared pytest fixtures for isolating ambient credentials, endpoints, proxies, and subprocesses."""

from __future__ import annotations

import pytest

from pdf_consensus_evaluator.gemini_client import GeminiClient

_ISOLATED_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "CLOUD_ML_API_KEY",
    "GOOGLE_OAUTH_ACCESS_TOKEN",
    "ACCESS_TOKEN",
    "GOOGLE_CLOUD_PROJECT",
    "VERTEX_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "VERTEX_LOCATION",
    "GEMINI_API_BASE_URL",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_auth_resolution: allow GeminiClient._resolve_access_token/_resolve_project_id to run (with test mocks)",
    )


@pytest.fixture(autouse=True)
def isolate_ambient_auth_and_proxy(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Clears ambient auth/endpoint/proxy environment variables and disables live ADC/gcloud probes."""
    for var in _ISOLATED_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    if "real_auth_resolution" not in request.keywords:
        monkeypatch.setattr(GeminiClient, "_resolve_access_token", lambda self: None)
        monkeypatch.setattr(GeminiClient, "_resolve_project_id", lambda self: None)
