"""Unit tests for GeminiClient authentication precedence, headers, retries, JSON parsing, and Windows gcloud resolution."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from pdf_consensus_evaluator.dashboard_generator import _discover_available_models
from pdf_consensus_evaluator.gemini_client import GeminiClient


def test_ambient_auth_and_proxy_env_isolated():
    """Verifies conftest.py clears ambient auth, endpoint, and proxy variables."""
    for var in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "CLOUD_ML_API_KEY",
        "GOOGLE_OAUTH_ACCESS_TOKEN",
        "GOOGLE_CLOUD_PROJECT",
        "VERTEX_PROJECT",
        "GEMINI_API_BASE_URL",
        "HTTP_PROXY",
        "HTTPS_PROXY",
    ):
        assert var not in os.environ


def test_explicit_api_key_overrides_ambient_vertex_and_uses_header_only(monkeypatch):
    """Explicit api_key must beat ambient Vertex/OAuth env vars, respect base_url, and never put ?key= in URL."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "ambient-prod-proj")
    monkeypatch.setenv("VERTEX_PROJECT", "ambient-vertex-proj")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "ambient-oauth-token")
    monkeypatch.setenv("GEMINI_API_BASE_URL", "https://custom.proxy.example/v1beta/models/")

    client = GeminiClient(api_key="explicit-secret-key")
    assert client.api_key == "explicit-secret-key"
    assert client.oauth_token is None
    assert client.project_id is None
    assert client.base_url == "https://custom.proxy.example/v1beta/models"

    endpoint, headers = client._build_endpoint_and_headers("gemini-3.8-flash")
    assert endpoint == "https://custom.proxy.example/v1beta/models/gemini-3.8-flash:generateContent"
    assert "?key=" not in endpoint
    assert "explicit-secret-key" not in endpoint
    assert headers["x-goog-api-key"] == "explicit-secret-key"
    assert "Authorization" not in headers


def test_env_api_key_overrides_ambient_vertex_and_skips_adc_probes(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-api-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "ambient-proj")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "ambient-oauth")

    client = GeminiClient()
    endpoint, headers = client._build_endpoint_and_headers("gemini-3.8-flash")
    assert endpoint == f"{GeminiClient.DEFAULT_BASE_URL}/gemini-3.8-flash:generateContent"
    assert "?key=" not in endpoint
    assert headers["x-goog-api-key"] == "env-api-key"
    assert "Authorization" not in headers


@pytest.mark.parametrize("bad_key", ["", "   ", "\t\n"])
def test_explicit_empty_api_key_fails_closed_even_when_env_set(monkeypatch, bad_key):
    monkeypatch.setenv("GEMINI_API_KEY", "ambient-env-key")
    with pytest.raises(ValueError, match="non-empty"):
        GeminiClient(api_key=bad_key)


@pytest.mark.parametrize("bad_url", ["", "   ", "ftp://example.com/v1", "not-a-url", "file:///etc/passwd"])
def test_invalid_base_url_fails_closed(bad_url):
    with pytest.raises(ValueError, match="base_url"):
        GeminiClient(api_key="test-key", base_url=bad_url)


def test_vertex_oauth_route_when_no_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-gcp-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "fake-oauth-access-token")

    client = GeminiClient()
    endpoint, headers = client._build_endpoint_and_headers("gemini-3.8-flash")
    assert endpoint == (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/my-gcp-project/"
        "locations/us-central1/publishers/google/models/gemini-3.8-flash:generateContent"
    )
    assert headers["Authorization"] == "Bearer fake-oauth-access-token"
    assert "x-goog-api-key" not in headers


def test_vertex_route_rejects_malformed_project_or_location(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "bad/project?evil=1")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "fake-oauth-access-token")
    client = GeminiClient()
    with pytest.raises(ValueError, match="project ID"):
        client._build_endpoint_and_headers("gemini-3.8-flash")


def test_missing_credentials_raises_value_error():
    client = GeminiClient()
    with pytest.raises(ValueError, match="Authentication required"):
        client._build_endpoint_and_headers("gemini-3.8-flash")


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_non_retryable_4xx_fails_immediately_without_retries_or_key_leak(status_code):
    client = GeminiClient(api_key="super-secret-api-key", max_retries=3, backoff_factor=2.0)

    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.text = "Invalid request payload"

    with patch("requests.post", return_value=mock_resp) as mock_post, patch("time.sleep") as mock_sleep:
        with pytest.raises(RuntimeError) as exc_info:
            client.generate_content(model="gemini-3.8-flash", system_instruction=None, prompt="hi")

    assert mock_post.call_count == 1
    assert mock_sleep.call_count == 0
    assert str(status_code) in str(exc_info.value)
    assert "super-secret-api-key" not in str(exc_info.value)


@pytest.mark.parametrize("status_code", [429, 503])
def test_retryable_status_retries_without_final_sleep_and_preserves_error(status_code):
    client = GeminiClient(api_key="test-key", max_retries=3, backoff_factor=2.0)

    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.text = "Service temporarily unavailable"

    with patch("requests.post", return_value=mock_resp) as mock_post, patch("time.sleep") as mock_sleep:
        with pytest.raises(RuntimeError) as exc_info:
            client.generate_content(model="gemini-3.8-flash", system_instruction=None, prompt="hi")

    assert mock_post.call_count == 3
    # Sleep only between attempts (attempts 1 and 2), never after final attempt 3
    assert mock_sleep.call_count == 2
    err_msg = str(exc_info.value)
    assert f"HTTP {status_code}" in err_msg
    assert "None" not in err_msg


def test_response_json_false_returns_raw_text_without_json_parsing():
    client = GeminiClient(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Plain non-JSON answer."}]}}]
    }

    with patch("requests.post", return_value=mock_resp):
        result = client.generate_content(
            model="gemini-3.8-flash",
            system_instruction=None,
            prompt="Say hi",
            response_json=False,
        )

    assert result == {"text": "Plain non-JSON answer."}


def test_clean_and_parse_json_edge_cases():
    client = GeminiClient(api_key="test-key")

    # Embedded triple backticks inside JSON string must not be corrupted
    embedded = '{"snippet": "```python\\nprint(1)\\n```", "ok": true}'
    assert client._clean_and_parse_json(embedded) == {
        "snippet": "```python\nprint(1)\n```",
        "ok": True,
    }

    # Fenced JSON containing embedded triple backticks
    fenced_embedded = '```json\n{"snippet": "```py\\nx=1\\n```"}\n```'
    assert client._clean_and_parse_json(fenced_embedded) == {"snippet": "```py\nx=1\n```"}

    # Preamble before fenced JSON
    preamble = 'Here is the extracted JSON:\n```json\n{"field": "value"}\n```'
    assert client._clean_and_parse_json(preamble) == {"field": "value"}

    # Non-dict JSON payloads must fail closed with ValueError
    for non_dict in ("[]", "[1, 2]", "null", '"hello"', "42"):
        with pytest.raises(ValueError, match="Expected JSON object"):
            client._clean_and_parse_json(non_dict)


@pytest.mark.real_auth_resolution
def test_gcloud_resolution_uses_shutil_which_for_windows_compatibility():
    """Verifies _resolve_access_token and _resolve_project_id resolve gcloud via shutil.which."""
    fake_proc = MagicMock(returncode=0, stdout="tok-from-gcloud-cmd\n")
    fake_proj_proc = MagicMock(returncode=0, stdout="proj-from-gcloud-cmd\n")

    with patch("shutil.which", return_value=r"C:\Google\CloudSDK\gcloud.cmd") as mock_which, \
         patch("subprocess.run", side_effect=[fake_proc, fake_proj_proc]) as mock_run, \
         patch.dict("sys.modules", {"google.auth": None}):
        client = GeminiClient()

    assert client.oauth_token == "tok-from-gcloud-cmd"
    assert client.project_id == "proj-from-gcloud-cmd"
    assert mock_which.call_count == 2
    assert mock_run.call_args_list[0].args[0][0] == r"C:\Google\CloudSDK\gcloud.cmd"
    assert mock_run.call_args_list[1].args[0][0] == r"C:\Google\CloudSDK\gcloud.cmd"

    # When gcloud is absent on PATH, subprocess.run is never invoked
    with patch("shutil.which", return_value=None), \
         patch("subprocess.run") as mock_run_absent, \
         patch.dict("sys.modules", {"google.auth": None}):
        client2 = GeminiClient()
    assert client2.oauth_token is None
    assert client2.project_id is None
    assert mock_run_absent.call_count == 0


def test_discover_available_models_respects_explicit_api_key_and_header_auth(monkeypatch):
    """_discover_available_models must pass api_key in header only and beat ambient Vertex settings."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "ambient-proj")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "ambient-oauth")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [
            {
                "name": "models/gemini-4.0-flash",
                "supportedGenerationMethods": ["generateContent"],
            }
        ]
    }

    with patch("requests.get", return_value=mock_resp) as mock_get:
        models = _discover_available_models(
            active_models=["gemini-3.8-flash"],
            allow_network=True,
            api_key="explicit-discovery-key",
        )

    assert "gemini-4.0-flash" in models
    assert mock_get.call_count == 1
    called_url = mock_get.call_args.args[0]
    called_headers = mock_get.call_args.kwargs["headers"]
    assert "aiplatform.googleapis.com" not in called_url
    assert "key=" not in called_url
    assert "explicit-discovery-key" not in called_url
    assert called_headers == {"x-goog-api-key": "explicit-discovery-key"}


def test_discover_models_fails_closed_on_invalid_project_without_direct_oauth_fallback(monkeypatch):
    """Invalid project_id must NOT silently fall through to direct OAuth generativelanguage endpoint."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "bad/project?evil=1")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "fake-oauth-token")

    client = GeminiClient()
    with patch("requests.get") as mock_get:
        assert client.discover_models() == []
    assert mock_get.call_count == 0


def test_extract_response_result_handles_malformed_shapes_and_thought_parts():
    client = GeminiClient(api_key="test-key")

    for malformed in (
        {"candidates": None},
        {"candidates": ["not-a-dict"]},
        {"candidates": [{"content": None}]},
        {"candidates": [{"content": {"parts": None}}]},
    ):
        with pytest.raises(ValueError):
            client._extract_response_result(malformed, response_json=True)

    # Thinking parts must not corrupt answer JSON
    thinking_resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "Reasoning with {braces} inside thought..."},
                        {"text": '{"patient_full_name": "Jane Doe"}'},
                    ]
                }
            }
        ]
    }
    assert client._extract_response_result(thinking_resp, response_json=True) == {
        "patient_full_name": "Jane Doe"
    }

    # Preamble containing non-JSON braces before valid JSON object
    assert client._clean_and_parse_json('Format {field} note:\n{"ok": true}') == {"ok": True}


def test_client_rejects_nan_and_bool_numeric_config():
    for bad_timeout in (float("nan"), float("inf"), 0, -1, True):
        with pytest.raises(ValueError, match="timeout"):
            GeminiClient(api_key="test-key", timeout=bad_timeout)
    with pytest.raises(ValueError, match="max_retries"):
        GeminiClient(api_key="test-key", max_retries=True)
    for bad_backoff in (float("nan"), -1.0, False):
        with pytest.raises(ValueError, match="backoff_factor"):
            GeminiClient(api_key="test-key", backoff_factor=bad_backoff)

