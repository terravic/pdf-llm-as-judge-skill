"""Gemini multimodal client supporting thinking budget controls and direct API execution."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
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
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")

        if api_key is not None:
            if not isinstance(api_key, str) or not api_key.strip():
                raise ValueError("Explicit api_key must be a non-empty string.")
            self.api_key: Optional[str] = api_key.strip()
        else:
            self.api_key = None
            for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "CLOUD_ML_API_KEY"):
                val = (os.environ.get(env_var) or "").strip()
                if val:
                    self.api_key = val
                    break

        if base_url is not None:
            raw_base_url = base_url.strip() if isinstance(base_url, str) else ""
            if not raw_base_url:
                raise ValueError("Explicit base_url must be a non-empty http:// or https:// URL.")
        else:
            raw_base_url = (os.environ.get("GEMINI_API_BASE_URL") or "").strip() or self.DEFAULT_BASE_URL

        parsed_base = urlparse(raw_base_url)
        if parsed_base.scheme not in ("http", "https") or not parsed_base.netloc:
            raise ValueError(
                f"Invalid base_url (expected http:// or https:// URL): {raw_base_url!r}"
            )
        self.base_url = raw_base_url.rstrip("/")

        self.location = (
            (os.environ.get("GOOGLE_CLOUD_LOCATION") or "").strip()
            or (os.environ.get("VERTEX_LOCATION") or "").strip()
            or "us-central1"
        )

        # Only resolve ambient ADC/gcloud credentials when API key auth is not selected
        if self.api_key:
            self.oauth_token: Optional[str] = None
            self.project_id: Optional[str] = None
        else:
            self.oauth_token = (
                (os.environ.get("GOOGLE_OAUTH_ACCESS_TOKEN") or "").strip()
                or (os.environ.get("ACCESS_TOKEN") or "").strip()
                or self._resolve_access_token()
            )
            self.project_id = (
                (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
                or (os.environ.get("VERTEX_PROJECT") or "").strip()
                or self._resolve_project_id()
            )

        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

    def _resolve_access_token(self) -> Optional[str]:
        """Attempts to dynamically obtain an OAuth access token from the environment."""
        try:
            import google.auth
            import google.auth.transport.requests

            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            auth_req = google.auth.transport.requests.Request()
            credentials.refresh(auth_req)
            if credentials.token:
                return credentials.token
        except Exception:
            pass

        gcloud_bin = shutil.which("gcloud")
        if not gcloud_bin:
            return None

        try:
            result = subprocess.run(
                [gcloud_bin, "auth", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except Exception:
            pass

        return None

    def _resolve_project_id(self) -> Optional[str]:
        """Attempts to dynamically obtain the Cloud Project ID."""
        project = (
            (os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
            or (os.environ.get("VERTEX_PROJECT") or "").strip()
        )
        if project:
            return project

        try:
            import google.auth

            _, default_project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if default_project:
                return default_project
        except Exception:
            pass

        gcloud_bin = shutil.which("gcloud")
        if not gcloud_bin:
            return None

        try:
            result = subprocess.run(
                [gcloud_bin, "config", "get-value", "project"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip() and "(unset)" not in result.stdout:
                return result.stdout.strip()
        except Exception:
            pass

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
        return self.encode_document(pdf_path, mime_type="application/pdf" if pdf_path.lower().endswith(".pdf") else None)

    def _build_endpoint_and_headers(self, model: str) -> Tuple[str, Dict[str, str]]:
        """Constructs the appropriate API endpoint URL and authentication headers."""
        cleaned_model = (model or "").strip()
        if cleaned_model.startswith("models/"):
            cleaned_model = cleaned_model[len("models/") :]
        if not cleaned_model or not _MODEL_ID_RE.fullmatch(cleaned_model):
            raise ValueError(f"Invalid model identifier: {model!r}")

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

        parts: List[Dict[str, Any]] = []

        target_path = document_path or pdf_path
        target_b64 = document_b64 or pdf_b64

        if target_path:
            b64_data, detected_mime = self.encode_document(target_path, mime_type=mime_type)
            parts.append({
                "inlineData": {
                    "mimeType": detected_mime,
                    "data": b64_data,
                }
            })
        elif target_b64:
            parts.append({
                "inlineData": {
                    "mimeType": mime_type or "application/pdf",
                    "data": target_b64,
                }
            })

        parts.append({"text": prompt})

        generation_config: Dict[str, Any] = {
            "temperature": temperature,
        }

        if response_json:
            generation_config["responseMimeType"] = "application/json"

        # Thinking configuration
        if thinking_budget is not None:
            generation_config["thinkingConfig"] = {
                "thinkingBudget": thinking_budget
            }

        payload: Dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": generation_config,
        }

        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )

                if response.status_code == 200:
                    data = response.json()
                    if not isinstance(data, dict):
                        raise ValueError(
                            f"Expected JSON object in Gemini API response, got {type(data).__name__}"
                        )
                    candidates = data.get("candidates", [])
                    if not candidates:
                        raise ValueError("No candidates returned from Gemini API response.")
                    content_parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(
                        p.get("text", "") for p in content_parts if isinstance(p, dict)
                    )
                    if not response_json:
                        return {"text": text}
                    return self._clean_and_parse_json(text)

                body_snippet = str(getattr(response, "text", ""))[:300]
                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = RuntimeError(
                        f"HTTP {response.status_code}: {body_snippet}"
                    )
                    logger.warning(
                        "Gemini API returned status %d (attempt %d/%d). Retrying...",
                        response.status_code,
                        attempt,
                        self.max_retries,
                    )
                    if attempt < self.max_retries:
                        time.sleep(self.backoff_factor ** attempt)
                    continue

                raise RuntimeError(
                    f"Non-retryable Gemini API HTTP {response.status_code}: {body_snippet}"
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

    def _clean_and_parse_json(self, raw_text: str) -> Dict[str, Any]:
        """Strips optional markdown fences or preamble and parses a JSON object safely."""
        text = raw_text.strip()
        parsed: Any = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            candidate = text
            if candidate.startswith("```"):
                candidate = re.sub(r"\A```(?:json)?\s*\n?", "", candidate)
                candidate = re.sub(r"\n?\s*```\Z", "", candidate).strip()
            else:
                fence_match = re.search(r"```(?:json)?\s*\n?([\s\S]*)\n?\s*```", candidate)
                if fence_match:
                    candidate = fence_match.group(1).strip()

            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                brace_idx = text.find("{")
                if brace_idx == -1:
                    raise
                parsed, _ = json.JSONDecoder().raw_decode(text, brace_idx)

        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected JSON object (dict) from Gemini response, got {type(parsed).__name__}"
            )
        return parsed
