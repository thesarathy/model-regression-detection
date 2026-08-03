"""
email_classifier.py

Orchestration layer: ties together a versioned prompt, the LLM client,
and the Pydantic validation schema into a single classify() call.

Why this exists: PromptConfig, LLMClient, and EmailClassification are each
useful in isolation but do nothing on their own. This module is the one
place that knows how to combine all three — load a prompt, call the model,
validate the result — so callers (and later, the eval pipeline) interact
with one clean function instead of wiring these pieces themselves.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from src.config.prompt_config import PromptConfig
from src.llm.client import LLMClient
from src.schemas.email_classification import EmailClassification


class EmailClassifier:
    """
    Classifies raw customer support emails using a versioned prompt.

    Usage:
        prompt = PromptConfig.from_yaml("prompts/v1.yaml")
        classifier = EmailClassifier(prompt_config=prompt, llm_client=LLMClient())
        result = classifier.classify(email_text)
    """

    def __init__(self, prompt_config: PromptConfig, llm_client: LLMClient) -> None:
        """
        Args:
            prompt_config: The loaded, versioned prompt to use for this
                classifier instance. Swapping prompt versions means
                constructing the classifier with a different PromptConfig —
                the classifier's own logic never changes.
            llm_client: The LLM wrapper used to make the actual API call.
                Injected rather than constructed internally, so tests can
                substitute a fake client without touching this class.
        """
        self.prompt_config = prompt_config
        self.llm_client = llm_client

    def classify(self, email_text: str) -> EmailClassification:
        """
        Classify a single raw customer email.

        Args:
            email_text: The raw, unprocessed customer email text.

        Returns:
            A validated EmailClassification instance.

        Raises:
            ValueError: If the LLM response is not valid JSON, or does not
                conform to the EmailClassification schema. Raised (not
                swallowed) because a validation failure is a meaningful
                signal — e.g. of a prompt regression — not something to
                hide behind a default value.
        """
        user_message = self._build_user_message(email_text)

        raw_response = self.llm_client.complete(
            system_prompt=self.prompt_config.system_prompt,
            user_message=user_message,
        )

        return self._parse_and_validate(raw_response)

    def _build_user_message(self, email_text: str) -> str:
        """
        Assemble the user-facing message: few-shot examples followed by
        the actual email to classify.

        Kept separate from classify() so the message-formatting logic can
        be tested or tweaked independently of the API call itself.
        """
        parts: list[str] = []

        for i, example in enumerate(self.prompt_config.few_shot_examples, start=1):
            parts.append(f"Example {i} input:\n{example.input}")
            example_output = json.dumps(
                {"category": example.output_category, "summary": example.output_summary}
            )
            parts.append(f"Example {i} output:\n{example_output}")

        parts.append(f"Now classify this email:\n{email_text}")

        return "\n\n".join(parts)

    def _parse_and_validate(self, raw_response: str) -> EmailClassification:
        """
        Parse the raw LLM text as JSON and validate it against the schema.

        Two distinct failure modes are handled separately here so error
        messages are precise: malformed JSON vs. valid JSON that doesn't
        match the expected shape are different problems with different
        likely causes.
        """
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"LLM response was not valid JSON. Raw response: {raw_response!r}"
            ) from exc

        try:
            return EmailClassification.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(
                f"LLM response did not match EmailClassification schema: {exc}"
            ) from exc