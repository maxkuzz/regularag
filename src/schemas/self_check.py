from __future__ import annotations

from pydantic import BaseModel, Field


class SelfCheckResult(BaseModel):
    supported: bool = Field(
        ...,
        description="True if the answer is fully supported by the provided citations and chunks.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims from the answer that are not supported by the provided evidence.",
    )
    missing_citations: list[str] = Field(
        default_factory=list,
        description="Claims that need citations but do not have sufficient citation support.",
    )
    notes: str = Field(
        default="",
        description="Short high-level explanation of the self-check result.",
    )