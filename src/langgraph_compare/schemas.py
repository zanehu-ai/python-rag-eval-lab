"""Pydantic contracts shared by the LangGraph workflow and lightweight Harness."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ProposalActionType = Literal["promote_distributor", "adjust_mandate_cap"]


class ProposalInput(BaseModel):
    """Structured operational proposal submitted by an AI copilot or operator."""

    tenant_id: str = Field(min_length=1)
    actor_id: str = Field(min_length=1)
    action: ProposalActionType
    target_id: str = Field(min_length=1)
    proposed_level: int | None = Field(default=None, ge=1, le=5)
    proposed_cap_minor: int | None = Field(default=None, gt=0)
    eligible_orders_90d: int = Field(default=12, ge=0)
    reason: str = Field(min_length=2)


class ValidationCheckResult(BaseModel):
    """Deterministic business guardrail validation outcome."""

    passed: bool
    retryable: bool
    error_code: str | None = None
    message: str


class HumanDecision(BaseModel):
    """Human reviewer decision payload provided when resuming an interrupted proposal."""

    decision: Literal["approve", "reject"]
    reviewer_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=4)
    comment: str = ""


class ProposalExecutionReceipt(BaseModel):
    """Immutable receipt returned after execution, rejection, escalation, or replay."""

    status: Literal["awaiting_human", "committed", "rejected", "escalated_to_human", "replayed"]
    thread_id: str
    idempotency_key: str | None = None
    audit_record_id: str | None = None
    retry_count: int = 0
    applied_cap_minor: int | None = None
    applied_level: int | None = None
    message: str


# 合规硬边界常量（双实现共享同一套风控参数）
MAX_AUTO_CAP_MINOR = 500_000
MAX_DISTRIBUTOR_LEVEL = 2
MIN_ORDERS_FOR_LEVEL_2 = 10


def validate_proposal_rules(proposal: ProposalInput) -> ValidationCheckResult:
    """Validate business invariants deterministically across both implementations."""
    if proposal.action == "promote_distributor":
        if proposal.proposed_level is None:
            return ValidationCheckResult(
                passed=False,
                retryable=False,
                error_code="MISSING_LEVEL",
                message="promote_distributor requires proposed_level",
            )
        if proposal.proposed_level > MAX_DISTRIBUTOR_LEVEL:
            return ValidationCheckResult(
                passed=False,
                retryable=True,
                error_code="LEVEL_EXCEEDS_POLICY",
                message=f"proposed_level={proposal.proposed_level} exceeds max allowed {MAX_DISTRIBUTOR_LEVEL}",
            )
        if proposal.eligible_orders_90d < MIN_ORDERS_FOR_LEVEL_2:
            return ValidationCheckResult(
                passed=False,
                retryable=False,
                error_code="INSUFFICIENT_90D_ORDERS",
                message=f"eligible_orders_90d={proposal.eligible_orders_90d} < {MIN_ORDERS_FOR_LEVEL_2}",
            )
        return ValidationCheckResult(passed=True, retryable=False, message="distributor promotion validated")

    # adjust_mandate_cap
    if proposal.proposed_cap_minor is None:
        return ValidationCheckResult(
            passed=False,
            retryable=False,
            error_code="MISSING_CAP",
            message="adjust_mandate_cap requires proposed_cap_minor",
        )
    if proposal.proposed_cap_minor > MAX_AUTO_CAP_MINOR:
        return ValidationCheckResult(
            passed=False,
            retryable=True,
            error_code="CAP_EXCEEDS_AUTO_LIMIT",
            message=f"proposed_cap_minor={proposal.proposed_cap_minor} exceeds ceiling {MAX_AUTO_CAP_MINOR}",
        )
    return ValidationCheckResult(passed=True, retryable=False, message="mandate cap validated")
