"""
client.py

Thin wrapper around the Gemini API.

Why this exists: this is the ONLY module in the codebase that talks to
Gemini directly. Every other component asks this module for a completion
and gets plain text back.
"""

from __future__ import annotations

import os

from google import genai
from google.genai import types


class LLMClient:
    """
    Wraps the Gemini API behind a minimal interface.

    Deliberately dumb: it takes a system prompt and a user message, and
    returns raw text. It has no knowledge of email classification, YAML
    prompt versions, or Pydantic schemas — those are the caller's concern.
    """

    def __init__(
        self,
        model: str = "gemini-flash-latest",
        temperature: float = 0.0,
        api_key: str | None = None,
    ) -> None:
        """
        Args:
            model: Gemini model identifier to use for generation.
            temperature: Sampling temperature. Defaults to 0.0 for
                deterministic, reproducible output.
            api_key: Optional explicit API key. Falls back to the
                GEMINI_API_KEY environment variable if not provided.
        """
        self.model = model
        self.temperature = temperature
        self._client = genai.Client(
            api_key=api_key or os.environ.get("GEMINI_API_KEY")
        )

    def complete(self, system_prompt: str, user_message: str) -> str:
        """
        Send a single-turn generation request and return raw text.

        Args:
            system_prompt: The system-level instructions for the model.
            user_message: The user-facing content (e.g. the raw customer
                email, plus any few-shot examples folded in by the caller).

        Returns:
            The raw text content of the model's response. NOT parsed or
            validated — that's the caller's responsibility.
        """
        response = self._client.models.generate_content(
            model=self.model,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""