"""Gemini multimodal client supporting thinking budget controls and direct API execution."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

logger = logging.getLogger("pdf_consensus_evaluator.client")

_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:-]*$")
_LOCATION_RE = re.compile(r"^[A-Za-z0-9-]+$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FENCE_OPEN_RE = re.compile(r"\A```(?:json)?\s*\n?")
_FENCE_CLOSE_RE = re.compile(r"\n?\s*```\Z")
_FENCE_EXTRACT_RE = re.compile(r"```(?:json)?\s*\n?([\s\S]*)\n?\s*```")


def _first_env(*names: str) -> Optional[str]:
    """Returns the first non-empty stripped environment variable value from names."""
    for name in names:
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    return None


class GeminiClient:
    """Multimodal Gemini API client with thinking budget configuration and retry resilience."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
    ):
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 1:
            raise ValueError(f"max_retries must be an int >= 1, got {max_retries!r}")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(f"timeout must be a finite number > 0, got {timeout!r}")
        if (
            isinstance(backoff_factor, bool)
            or not isinstance(backoff_factor, (int, float))
            or not math.isfinite(backoff_factor)
            or backoff_factor < 0
        ):
            raise ValueError(
                f"backoff_factor must be a finite number >= 0, got {backoff_factor!r}"
            )

        if api_key is not None:
            if not isinstance(api_key, str) or not api_key.strip():
                raise ValueError("Explicit api_key must be a non-empty string.")
            self.api_key: Optional[str] = api_key.strip()
        else:
            self.api_key = _first_env("GEMINI_API_KEY", "GOOGLE_API_KEY", "CLOUD_ML_API_KEY")

        if base_url is not None:
            raw_base_url = base_url.strip() if isinstance(base_url, str) else ""
            if not raw_base_url:
                raise ValueError("Explicit base_url must be a non-empty http:// or https:// URL.")
        else:
            raw_base_url = _first_env("GEMINI_API_BASE_URL") or self.DEFAULT_BASE_URL

        parsed_base = urlparse(raw_base_url)
        if parsed_base.scheme not in ("http", "https") or not parsed_base.netloc:
            raise ValueError(
                f"Invalid base_url (expected http:// or https:// URL): {raw_base_url!r}"
            )
        self.base_url = raw_base_url.rstrip("/")

        self.location = _first_env("GOOGLE_CLOUD_LOCATION", "VERTEX_LOCATION") or "us-central1"
        self._adc_project_id: Optional[str] = None

        # Only resolve ambient ADC/gcloud credentials when API key auth is not selected
        if self.api_key:
            self.oauth_token: Optional[str] = None
            self.project_id: Optional[str] = None
        else:
            self.oauth_token = (
                _first_env("GOOGLE_OAUTH_ACCESS_TOKEN", "ACCESS_TOKEN")
                or self._resolve_access_token()
            )
            self.project_id = (
                _first_env("GOOGLE_CLOUD_PROJECT", "VERTEX_PROJECT")
                or self._resolve_project_id()
            )

        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

    @staticmethod
    def _run_gcloud(*args: str) -> Optional[str]:
        """Invokes gcloud resolved via shutil.which (handles Windows .cmd wrappers)."""
        gcloud_bin = shutil.which("gcloud")
        if not gcloud_bin:
            return None
        try:
            result = subprocess.run(
                [gcloud_bin, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            output = result.stdout.strip()
            if result.returncode == 0 and output:
                return output
        except Exception:
            pass
        return None

    def _resolve_access_token(self) -> Optional[str]:
        """Attempts to dynamically obtain an OAuth access token from the environment."""
        try:
            import google.auth
            import google.auth.transport.requests

            credentials, default_project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if default_project:
                self._adc_project_id = default_project
            auth_req = google.auth.transport.requests.Request()
            credentials.refresh(auth_req)
            if credentials.token:
                return credentials.token
        except Exception:
            pass

        return self._run_gcloud("auth", "print-access-token")

    def _resolve_project_id(self) -> Optional[str]:
        """Attempts to dynamically obtain the Cloud Project ID."""
        if self._adc_project_id:
            return self._adc_project_id

        try:
            import google.auth

            _, default_project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if default_project:
                return default_project
        except Exception:
            pass

        project = self._run_gcloud("config", "get-value", "project")
        if project and "(unset)" not in project:
            return project
        return None

    SUPPORTED_MIME_TYPES = {
        ".pdf": "application/pdf",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".heic": "image/heic",
        ".heif": "image/heif",
        ".gif": "image/gif",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".bmp": "image/bmp",
    }

    @classmethod
    def detect_mime_type(cls, file_path: str) -> str:
        """Determines the MIME type based on file extension or content type detection."""
        _, ext = os.path.splitext(file_path.lower())
        if ext in cls.SUPPORTED_MIME_TYPES:
            return cls.SUPPORTED_MIME_TYPES[ext]
        import mimetypes

        guessed, _ = mimetypes.guess_type(file_path)
        if guessed:
            return guessed
        return "application/octet-stream"

    def encode_document(self, document_path: str, mime_type: Optional[str] = None) -> Tuple[str, str]:
        """Encodes document (PDF or image) file to base64 string and returns (base64_data, mime_type)."""
        if not os.path.exists(document_path):
            raise FileNotFoundError(f"Document file not found at path: {document_path}")
        if not os.path.isfile(document_path):
            raise IsADirectoryError(f"Document path is not a regular file: {document_path}")
        if not mime_type:
            mime_type = self.detect_mime_type(document_path)
        with open(document_path, "rb") as f:
            data = f.read()
        b64_str = base64.b64encode(data).decode("utf-8")
        return b64_str, mime_type

    def encode_pdf(self, pdf_path: str) -> Tuple[str, str]:
        """Encodes PDF file to base64 string and returns (base64_data, mime_type). Backward-compatible alias."""
        return self.encode_document(pdf_path)

    def discover_models(self, timeout: float = 2.0) -> List[str]:
        """Lists generateContent-capable Gemini models using the client's auth precedence."""
        # Match generateContent auth precedence: API key -> Cloud OAuth -> Direct OAuth
        if self.api_key:
            return self._fetch_generativelanguage_models(
                headers={"x-goog-api-key": self.api_key},
                timeout=timeout,
            )
        if self.project_id and self.oauth_token:
            # Fail closed when project/location are invalid; never fall through to direct OAuth
            if not (
                _PROJECT_ID_RE.fullmatch(self.project_id)
                and _LOCATION_RE.fullmatch(self.location)
            ):
                return []
            url = (
                f"https://{self.location}-aiplatform.googleapis.com/v1beta1/"
                f"publishers/google/models"
            )
            headers = {
                "Authorization": f"Bearer {self.oauth_token}",
                "x-goog-user-project": self.project_id,
            }
            resp = requests.get(
                url, params={"pageSize": 100}, headers=headers, timeout=timeout
            )
            try:
                if resp.status_code != 200:
                    return []
                payload = resp.json()
            finally:
                resp.close()
            if not isinstance(payload, dict):
                return []
            pub_models = payload.get("publisherModels")
            if not isinstance(pub_models, list):
                return []
            return [
                str(item.get("name", ""))
                for item in pub_models
                if isinstance(item, dict) and "gemini" in str(item.get("name", "")).lower()
            ]
        if self.oauth_token:
            return self._fetch_generativelanguage_models(
                headers={"Authorization": f"Bearer {self.oauth_token}"},
                timeout=timeout,
            )
        return []

    def _fetch_generativelanguage_models(
        self,
        headers: Dict[str, str],
        timeout: float,
    ) -> List[str]:
        resp = requests.get(
            self.base_url,
            params={"pageSize": 100},
            headers=headers,
            timeout=timeout,
        )
        try:
            if resp.status_code != 200:
                return []
            payload = resp.json()
        finally:
            resp.close()
        if not isinstance(payload, dict):
            return []
        models = payload.get("models")
        if not isinstance(models, list):
            return []
        discovered: List[str] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", ""))
            methods = item.get("supportedGenerationMethods") or []
            if not isinstance(methods, list):
                methods = []
            if ("generateContent" in methods or not methods) and "gemini" in name.lower():
                discovered.append(name)
        return discovered

    @staticmethod
    def validate_model_id(model: str) -> str:
        """Validates and normalizes a Gemini model identifier (strips optional 'models/' prefix)."""
        if not isinstance(model, str):
            raise ValueError(f"Invalid model identifier: {model!r}")
        cleaned = model.strip().removeprefix("models/")
        if not cleaned or not _MODEL_ID_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid model identifier: {model!r}")
        return cleaned

    def _build_endpoint_and_headers(self, model: str) -> Tuple[str, Dict[str, str]]:
        """Constructs the appropriate API endpoint URL and authentication headers."""
        cleaned_model = self.validate_model_id(model)

        headers = {"Content-Type": "application/json"}

        # API key takes explicit precedence over ambient Vertex/ADC settings
        if self.api_key:
            endpoint = f"{self.base_url}/{cleaned_model}:generateContent"
            headers["x-goog-api-key"] = self.api_key
            return endpoint, headers

        # Vertex AI OAuth endpoint when project_id and OAuth token are configured
        if self.project_id and self.oauth_token:
            if not _PROJECT_ID_RE.fullmatch(self.project_id):
                raise ValueError(f"Invalid Cloud project ID: {self.project_id!r}")
            if not _LOCATION_RE.fullmatch(self.location):
                raise ValueError(f"Invalid Cloud location: {self.location!r}")
            endpoint = (
                f"https://{self.location}-aiplatform.googleapis.com/v1/projects/"
                f"{self.project_id}/locations/{self.location}/publishers/google/models/{cleaned_model}:generateContent"
            )
            headers["Authorization"] = f"Bearer {self.oauth_token}"
            return endpoint, headers

        if self.oauth_token:
            endpoint = f"{self.base_url}/{cleaned_model}:generateContent"
            headers["Authorization"] = f"Bearer {self.oauth_token}"
            return endpoint, headers

        raise ValueError(
            "Authentication required: Please set the GEMINI_API_KEY environment variable, "
            "provide an OAuth access token, or log in via Application Default Credentials."
        )

    def _build_request_payload(
        self,
        system_instruction: Optional[str],
        prompt: str,
        target_path: Optional[str],
        target_b64: Optional[str],
        mime_type: Optional[str],
        thinking_budget: int,
        temperature: float,
        response_json: bool,
    ) -> Dict[str, Any]:
        parts: List[Dict[str, Any]] = []
        if target_path:
            b64_data, detected_mime = self.encode_document(target_path, mime_type=mime_type)
            parts.append({"inlineData": {"mimeType": detected_mime, "data": b64_data}})
        elif target_b64:
            parts.append({
                "inlineData": {
                    "mimeType": mime_type or "application/pdf",
                    "data": target_b64,
                }
            })
        parts.append({"text": prompt})

        generation_config: Dict[str, Any] = {"temperature": temperature}
        if response_json:
            generation_config["responseMimeType"] = "application/json"
        if thinking_budget is not None:
            generation_config["thinkingConfig"] = {"thinkingBudget": thinking_budget}

        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": generation_config,
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        return payload

    def _extract_response_result(self, data: Any, response_json: bool) -> Dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError(
                f"Expected JSON object in Gemini API response, got {type(data).__name__}"
            )
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("No candidates returned from Gemini API response.")
        first_candidate = candidates[0]
        if not isinstance(first_candidate, dict):
            raise ValueError(
                f"Expected candidate object in Gemini API response, got {type(first_candidate).__name__}"
            )
        content = first_candidate.get("content")
        if not isinstance(content, dict):
            raise ValueError("Missing content object in Gemini API response.")
        content_parts = content.get("parts")
        if not isinstance(content_parts, list):
            raise ValueError("Missing content parts list in Gemini API response.")

        non_thought_texts = [
            p["text"]
            for p in content_parts
            if isinstance(p, dict)
            and not p.get("thought")
            and isinstance(p.get("text"), str)
        ]
        if non_thought_texts:
            text = "".join(non_thought_texts)
        else:
            text = "".join(
                p["text"]
                for p in content_parts
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
        if not response_json:
            return {"text": text}
        return self._clean_and_parse_json(text)

    def generate_content(
        self,
        model: str,
        system_instruction: Optional[str],
        prompt: str,
        pdf_path: Optional[str] = None,
        pdf_b64: Optional[str] = None,
        document_path: Optional[str] = None,
        document_b64: Optional[str] = None,
        mime_type: Optional[str] = None,
        thinking_budget: int = 0,
        temperature: float = 0.1,
        response_json: bool = True,
    ) -> Dict[str, Any]:
        """Synchronous generation call with retries and structured payload handling."""
        endpoint, headers = self._build_endpoint_and_headers(model)
        payload = self._build_request_payload(
            system_instruction=system_instruction,
            prompt=prompt,
            target_path=document_path or pdf_path,
            target_b64=document_b64 or pdf_b64,
            mime_type=mime_type,
            thinking_budget=thinking_budget,
            temperature=temperature,
            response_json=response_json,
        )
        payload_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    endpoint,
                    data=payload_bytes,
                    headers=headers,
                    timeout=self.timeout,
                )
                try:
                    if response.status_code == 200:
                        return self._extract_response_result(response.json(), response_json)

                    body_snippet = str(getattr(response, "text", ""))[:300]
                    status_code = response.status_code
                finally:
                    response.close()

                if status_code in (429, 500, 502, 503, 504):
                    last_error = RuntimeError(
                        f"HTTP {status_code}: {body_snippet}"
                    )
                    logger.warning(
                        "Gemini API returned status %d (attempt %d/%d). Retrying...",
                        status_code,
                        attempt,
                        self.max_retries,
                    )
                    if attempt < self.max_retries:
                        time.sleep(self.backoff_factor ** attempt)
                    continue

                raise RuntimeError(
                    f"Non-retryable Gemini API HTTP {status_code}: {body_snippet}"
                )

            except (requests.RequestException, ValueError) as err:
                last_error = err
                logger.warning(
                    "Network/Parsing error on attempt %d/%d: %s",
                    attempt,
                    self.max_retries,
                    str(err),
                )
                if attempt < self.max_retries:
                    time.sleep(self.backoff_factor ** attempt)

        raise RuntimeError(
            f"Failed to generate content after {self.max_retries} attempts: {last_error}"
        )

    async def generate_content_async(
        self,
        model: str,
        system_instruction: Optional[str],
        prompt: str,
        pdf_path: Optional[str] = None,
        pdf_b64: Optional[str] = None,
        document_path: Optional[str] = None,
        document_b64: Optional[str] = None,
        mime_type: Optional[str] = None,
        thinking_budget: int = 0,
        temperature: float = 0.1,
        response_json: bool = True,
    ) -> Dict[str, Any]:
        """Asynchronous wrapper for generate_content running in worker thread."""
        return await asyncio.to_thread(
            self.generate_content,
            model=model,
            system_instruction=system_instruction,
            prompt=prompt,
            pdf_path=pdf_path,
            pdf_b64=pdf_b64,
            document_path=document_path,
            document_b64=document_b64,
            mime_type=mime_type,
            thinking_budget=thinking_budget,
            temperature=temperature,
            response_json=response_json,
        )

    @staticmethod
    def _decode_json_relaxed(text: str) -> Any:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        candidate = text
        if candidate.startswith("```"):
            candidate = _FENCE_OPEN_RE.sub("", candidate)
            candidate = _FENCE_CLOSE_RE.sub("", candidate).strip()
        else:
            fence_match = _FENCE_EXTRACT_RE.search(candidate)
            if fence_match:
                candidate = fence_match.group(1).strip()

        try:
            return json.loads(candidate)
        except json.JSONDecodeError as first_err:
            decoder = json.JSONDecoder()
            search_from = 0
            while True:
                brace_idx = text.find("{", search_from)
                if brace_idx == -1:
                    raise first_err
                try:
                    parsed, _ = decoder.raw_decode(text, brace_idx)
                    return parsed
                except json.JSONDecodeError:
                    search_from = brace_idx + 1

    def _clean_and_parse_json(self, raw_text: str) -> Dict[str, Any]:
        """Strips optional markdown fences or preamble and parses a JSON object safely."""
        parsed = self._decode_json_relaxed(raw_text.strip())
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected JSON object (dict) from Gemini response, got {type(parsed).__name__}"
            )
        return parsed
