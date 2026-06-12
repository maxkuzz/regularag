from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


CLASSIFICATION_LEVELS = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
    "secret": 4,
}


@dataclass(frozen=True)
class AccessContext:
    principal: str
    clearance: str = "public"
    roles: frozenset[str] = field(default_factory=frozenset)


PUBLIC_ASSISTANT_CONTEXT = AccessContext(
    principal="public_compliance_assistant",
    clearance="public",
)


def can_access_document(
    item: dict[str, Any],
    context: AccessContext = PUBLIC_ASSISTANT_CONTEXT,
) -> bool:
    """
    Apply a small ABAC policy for corpus documents and retrieved chunks.

    Public assistant requests are deny-by-default for non-public documents.
    Higher-clearance callers must also satisfy any role restriction.
    """
    classification = str(item.get("classification", "public")).strip().lower()
    required_roles = {
        str(role).strip()
        for role in item.get("allowed_roles", [])
        if str(role).strip()
    }

    if classification not in CLASSIFICATION_LEVELS:
        return False

    if context.clearance not in CLASSIFICATION_LEVELS:
        return False

    if CLASSIFICATION_LEVELS[context.clearance] < CLASSIFICATION_LEVELS[classification]:
        return False

    if required_roles and not required_roles.issubset(context.roles):
        return False

    return True
