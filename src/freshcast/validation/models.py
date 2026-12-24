"""Result types shared by all validation checks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Severity(StrEnum):
    """What a violation of this check means."""

    HARD = "hard"  # blocks the validated layer; command exits non-zero
    WARNING = "warning"  # reported, data still promoted
    INFO = "info"  # descriptive only, never violated


class Status(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class CheckResult(BaseModel):
    name: str
    split: str  # "train", "eval" or "train+eval"
    severity: Severity
    status: Status
    message: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    examples: list[dict[str, Any]] = Field(default_factory=list)


def make_result(
    name: str,
    split: str,
    severity: Severity,
    violated: bool,
    message: str,
    metrics: dict[str, Any] | None = None,
    examples: list[dict[str, Any]] | None = None,
) -> CheckResult:
    if not violated or severity is Severity.INFO:
        status = Status.PASS
    elif severity is Severity.HARD:
        status = Status.FAIL
    else:
        status = Status.WARN
    return CheckResult(
        name=name,
        split=split,
        severity=severity,
        status=status,
        message=message,
        metrics=metrics or {},
        examples=examples or [],
    )


@dataclass(frozen=True)
class CheckConfig:
    hourly_sum_abs_tol: float = 1e-3
    max_examples: int = 5
