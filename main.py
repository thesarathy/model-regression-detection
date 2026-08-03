"""
main.py

Example entrypoint demonstrating the email classifier end to end:
load a prompt version, classify a sample email, print the validated result.

This file exists to prove the pieces actually connect — PromptConfig,
LLMClient, and EmailClassifier are each independently testable, but this
is where you can see the full path from raw email text to a validated
EmailClassification object.
"""

from __future__ import annotations

from dotenv import load_dotenv

from src.classifiers.email_classifier import EmailClassifier
from src.config.prompt_config import PromptConfig
from src.llm.client import LLMClient

# Load OPENAI_API_KEY (and any other env vars) from a local .env file.
load_dotenv()

SAMPLE_EMAIL = """\
Subject: Unable to access my dashboard

Hi team, I've been trying to log into my dashboard since yesterday but
keep getting a "500 Internal Server Error". I've cleared my cache and
tried a different browser with no luck. Can someone take a look?
"""


def main() -> None:
    # Load the versioned prompt. Changing which version is used to
    # classify emails is a one-line change here — nothing else in the
    # codebase needs to know or care which version is active.
    prompt_config = PromptConfig.from_yaml("prompts/v1.yaml")

    llm_client = LLMClient(temperature=0.0)
    classifier = EmailClassifier(prompt_config=prompt_config, llm_client=llm_client)

    result = classifier.classify(SAMPLE_EMAIL)

    print(f"Prompt version used: {prompt_config.version}")
    print(f"Category: {result.category}")
    print(f"Summary:  {result.summary}")


if __name__ == "__main__":
    main()