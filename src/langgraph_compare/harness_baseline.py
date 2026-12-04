"""Lightweight deterministic Harness baseline (HMAC Proposal Token + single SQLite transaction)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sqlite3
import time
import uuid
from pathlib import Path

from .schemas import (
    MAX_AUTO_CAP_MINOR,
    MAX_DISTRIBUTOR_LEVEL,
    HumanDecision,
    ProposalExecutionReceipt,
    ProposalInput,
    validate_proposal_rules,
)


class LightweightHarness:
    """Zero-framework deterministic HITL harness modeled after x-forge / Copilot Proposal Tokens."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        signing_secret: str = "offline-lab-harness-secret-key",
        max_retries: int = 1,
        token_ttl_s: int = 300,
    ) -> None:
        self.db_path = str(db_path)
        self._secret = signing_secret.encode("utf-8")
        self.max_retries = max_retries
        self.token_ttl_s = token_ttl_s
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_tables()

    def close(self) -> None:
        self._conn.close()

    def _init_tables(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS harness_business_proposals (
                    audit_record_id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    applied_level INTEGER,
                    applied_cap_minor INTEGER,
                    status TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS harness_idempotency_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def _sign_token(self, claims: dict) -> str:
        payload_bytes = json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload_b64}.{sig}"

    def _verify_token(self, token: str, tenant_id: str, now: int | None = None) -> dict:
        try:
            payload_b64, sig = token.split(".", 1)
        except ValueError as exc:
            raise ValueError("Malformed proposal token") from exc

        expected_sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise PermissionError("Invalid proposal token signature")

        padding = "=" * (-len(payload_b64) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64 + padding).decode("utf-8"))
        current_ts = int(time.time()) if now is None else now
        if current_ts > int(claims["exp"]):
            raise PermissionError("Proposal token expired")
        if claims["tenant_id"] != tenant_id:
            raise PermissionError("Cross-tenant proposal token rejected")
        return claims

    def create_proposal(
        self,
        proposal: ProposalInput,
        now: int | None = None,
    ) -> tuple[ProposalExecutionReceipt, str | None]:
        """Validate rules (with bounded deterministic retry) and issue a signed Proposal Token."""
        pid = f"prop_{uuid.uuid4().hex[:10]}"
        current = proposal.model_copy()
        retry_count = 0

        while True:
            check = validate_proposal_rules(current)
            if check.passed:
                break
            if check.retryable and retry_count < self.max_retries:
                retry_count += 1
                if current.action == "adjust_mandate_cap" and current.proposed_cap_minor:
                    current.proposed_cap_minor = min(current.proposed_cap_minor, MAX_AUTO_CAP_MINOR)
                if current.action == "promote_distributor" and current.proposed_level:
                    current.proposed_level = min(current.proposed_level, MAX_DISTRIBUTOR_LEVEL)
                continue
            receipt = ProposalExecutionReceipt(
                status="escalated_to_human",
                thread_id=pid,
                retry_count=retry_count,
                message=f"Validation failed and escalated: {check.error_code}: {check.message}",
            )
            return receipt, None

        issued_at = int(time.time()) if now is None else now
        claims = {
            "v": 1,
            "proposal_id": pid,
            "tenant_id": current.tenant_id,
            "actor_id": current.actor_id,
            "retry_count": retry_count,
            "proposal": current.model_dump(),
            "exp": issued_at + self.token_ttl_s,
            "nonce": uuid.uuid4().hex[:12],
        }
        token = self._sign_token(claims)
        receipt = ProposalExecutionReceipt(
            status="awaiting_human",
            thread_id=pid,
            retry_count=retry_count,
            applied_cap_minor=current.proposed_cap_minor,
            applied_level=current.proposed_level,
            message="Signed Proposal Token issued; awaiting human confirmation.",
        )
        return receipt, token

    def execute_proposal(
        self,
        proposal_token: str,
        tenant_id: str,
        decision: HumanDecision,
        now: int | None = None,
    ) -> ProposalExecutionReceipt:
        """Verify signed token and commit atomically inside a single SQLite BEGIN IMMEDIATE transaction."""
        claims = self._verify_token(proposal_token, tenant_id=tenant_id, now=now)
        proposal = ProposalInput.model_validate(claims["proposal"])
        pid = str(claims["proposal_id"])
        retry_count = int(claims["retry_count"])

        # 单事务原子检查幂等键 + 写入业务与审计表
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT receipt_json FROM harness_idempotency_ledger WHERE idempotency_key = ?",
                (decision.idempotency_key,),
            ).fetchone()
            if row:
                self._conn.rollback()
                existing = ProposalExecutionReceipt.model_validate(json.loads(row[0]))
                return existing.model_copy(update={"status": "replayed"})

            if decision.decision == "reject":
                receipt = ProposalExecutionReceipt(
                    status="rejected",
                    thread_id=pid,
                    idempotency_key=decision.idempotency_key,
                    retry_count=retry_count,
                    message=f"Rejected by {decision.reviewer_id}: {decision.comment or 'no comment'}",
                )
            else:
                audit_id = f"har_aud_{uuid.uuid4().hex[:12]}"
                receipt = ProposalExecutionReceipt(
                    status="committed",
                    thread_id=pid,
                    idempotency_key=decision.idempotency_key,
                    audit_record_id=audit_id,
                    retry_count=retry_count,
                    applied_cap_minor=proposal.proposed_cap_minor,
                    applied_level=proposal.proposed_level,
                    message=f"Approved by {decision.reviewer_id} and committed via single DB tx.",
                )
                self._conn.execute(
                    """
                    INSERT INTO harness_business_proposals (
                        audit_record_id, proposal_id, tenant_id, actor_id, action,
                        target_id, applied_level, applied_cap_minor, status, reviewer_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        audit_id,
                        pid,
                        proposal.tenant_id,
                        proposal.actor_id,
                        proposal.action,
                        proposal.target_id,
                        proposal.proposed_level,
                        proposal.proposed_cap_minor,
                        "committed",
                        decision.reviewer_id,
                    ),
                )

            self._conn.execute(
                "INSERT INTO harness_idempotency_ledger (idempotency_key, proposal_id, receipt_json) VALUES (?, ?, ?)",
                (decision.idempotency_key, pid, receipt.model_dump_json()),
            )
            self._conn.commit()
            return receipt
        except Exception:
            self._conn.rollback()
            raise

    def count_committed_rows(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM harness_business_proposals").fetchone()
        return int(row[0]) if row else 0
