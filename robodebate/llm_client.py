"""Google Gemini client wrapper with deterministic simulator-backed fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _extract_json(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from an LLM response (handles fenced code blocks)."""
    if not text:
        return None
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class GeminiReasoner:
    """Wraps Google Gemini (`google-genai`) with safe JSON parsing and fallback handling."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        force_offline: bool = False,
    ) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if self.api_key == "your_gemini_api_key_here":
            self.api_key = ""
        self.model_name = (model_name or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash").strip()
        self.force_offline = force_offline
        self._client = None
        self.last_error: str | None = None

        if not self.force_offline and self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:  # pragma: no cover - defensive import guard
                self.last_error = str(exc)
                self._client = None

    @property
    def is_live_gemini(self) -> bool:
        return self._client is not None and not self.force_offline

    def generate_json(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any] | None, str]:
        """Call Gemini and return `(parsed_json, source)`.

        Returns `(None, 'offline_reasoner')` if offline or if the API call fails,
        so callers can fall back seamlessly to deterministic evidence-based reasoning.
        """
        if not self.is_live_gemini or self._client is None:
            return None, "offline_reasoner"

        try:
            from google.genai import types

            response = self._client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.35,
                    response_mime_type="application/json",
                ),
            )
            raw_text = getattr(response, "text", "") or ""
            parsed = _extract_json(raw_text)
            if parsed is not None:
                return parsed, "gemini"
            self.last_error = "Gemini returned non-JSON text; used fallback reasoner."
            return None, "offline_reasoner"
        except Exception as exc:
            self.last_error = f"Gemini API error ({exc}); used fallback reasoner."
            return None, "offline_reasoner"
