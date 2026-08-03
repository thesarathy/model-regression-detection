"""
prompt_config.py

Typed loader for versioned prompt YAML files.

Why this exists: prompt files are just YAML on disk — there's no guarantee
their structure is correct until something tries to read them. This module
is the single place responsible for parsing that YAML into typed Python
objects, so the rest of the codebase never touches raw dicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import yaml


@dataclass(frozen=True)
class FewShotExample:
    """A single input/output pair used to steer the model's output format."""

    input: str
    output_category: str
    output_summary: str


@dataclass(frozen=True)
class PromptConfig:
    """
    Typed representation of a versioned prompt file.

    Attributes:
        version: Identifier for this prompt version (e.g. "v1"). Used to
            trace which prompt produced a given classification, and later
            to compare behavior across versions for regression detection.
        timestamp: When this prompt version was authored.
        system_prompt: The instruction block sent to the model.
        few_shot_examples: Example input/output pairs included in the request
            to anchor the model's output format.
    """

    version: str
    timestamp: str
    system_prompt: str
    few_shot_examples: List[FewShotExample]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PromptConfig":
        """
        Load and validate a prompt YAML file into a PromptConfig.

        Args:
            path: Path to the prompt YAML file (e.g. "prompts/v1.yaml").

        Returns:
            A populated, immutable PromptConfig instance.

        Raises:
            FileNotFoundError: If the path doesn't exist.
            KeyError: If a required field is missing from the YAML.
        """
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        examples = [
            FewShotExample(
                input=example["input"],
                output_category=example["output"]["category"],
                output_summary=example["output"]["summary"],
            )
            for example in raw.get("few_shot_examples", [])
        ]

        return cls(
            version=raw["version"],
            timestamp=raw["timestamp"],
            system_prompt=raw["system_prompt"],
            few_shot_examples=examples,
        )