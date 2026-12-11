"""Shared Pydantic v2 schemas and error types for EditProof."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

Verdict = Literal["Pass", "Review", "Reject"]
CheckResult = Literal["Pass", "Review", "Reject", "NotApplicable"]
ZoneName = Literal["core", "band", "background", "mask", "thin_region", "artifact"]
ErrorCode = Literal[
    "INVALID_INPUT",
    "UNSUPPORTED_IMAGE",
    "ATTEMPT_LIMIT",
    "NOT_PASSED",
    "STALE_ARTIFACT",
    "SANDBOX_UNAVAILABLE",
]


class Finding(BaseModel):
    """Single deterministic check result (Proposal Appendix B)."""

    model_config = ConfigDict(frozen=True)

    check: str
    zone: ZoneName
    result: CheckResult
    measured: dict[str, Any]
    threshold: dict[str, Any]
    method: str
    limitation: str


class EditProofError(Exception):
    """Domain error carrying a stable Appendix B error code."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message: str = message
