"""
email_classification.py

Pydantic schema defining the validated output contract for the email
classifier.

Why this exists: an LLM can be instructed to return JSON in a specific
shape, but instructions are not guarantees. This schema is the boundary
that either lets a response through as trustworthy, typed data, or rejects
it — nothing downstream should ever touch an unvalidated LLM response.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Single source of truth for allowed categories. Defined once here so the
# prompt YAML's stated categories and this schema's enforced categories
# can be kept in sync deliberately, not by coincidence.
Category = Literal["billing", "technical", "account", "general"]


class EmailClassification(BaseModel):
    """
    Validated structure of a single email classification result.

    Attributes:
        category: One of the four allowed support categories.
        summary: A short, non-empty, one-sentence summary of the issue.
    """

    category: Category
    summary: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Concise one-sentence summary of the customer's issue.",
    )

    model_config = {
        # Reject any unexpected extra fields (e.g. the model adding
        # "confidence" or "reasoning" on its own) rather than silently
        # dropping them. Fail loud, fail early.
        "extra": "forbid"
    }