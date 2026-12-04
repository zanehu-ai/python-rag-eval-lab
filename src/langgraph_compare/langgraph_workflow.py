"""Cyclic LangGraph compliance workflow with SqliteSaver checkpoints, interrupt() HITL, and idempotency."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .schemas import (
    MAX_AUTO_CAP_MINOR,
    MAX_DISTRIBUTOR_LEVEL,
    HumanDecision,
    ProposalExecutionReceipt,
    ProposalInput,
    validate_proposal_rules,
)


class GraphState(TypedDict):
    """Typed graph state persisted across LangGraph checkpoints."""

    thread_id: str
    proposal: dict[str, Any]
    retry_count: int
    max_retries: int
    validation_passed: bool
    validation_retryable: bool
    validation_error: str | None
    human_decision: dict[str, Any] | None
    receipt: dict[str, Any] | None


class ComplianceProposalGraph:
    """Real LangGraph StateGraph implementation with SQLite checkpointing and interrupt() HITL."""

    def __init__(self, db_path: str | Path = ":memory:", max_retries: int = 1) -> None:
        self.db_path = str(db_path)
        self.max_retries = max_retries
        # 业务连接与 LangGraph Checkpointer 连接必须隔离，防止 SqliteSaver.cursor() 与业务事务互相提交冲突
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_business_tables()

        self._cp_conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._cp_conn.execute("PRAGMA busy_timeout=5000")
        self._checkpointer = SqliteSaver(self._cp_conn)
        self._checkpointer.setup()
        self._graph = self._build_graph().compile(checkpointer=self._checkpointer)

    def close(self) -> None:
        """Close underlying SQLite connections."""
        self._conn.close()
        self._cp_conn.close()

    def _init_business_tables(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_business_proposals (
                    audit_record_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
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
                CREATE TABLE IF NOT EXISTS lg_idempotency_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(GraphState)
        builder.add_node("validate_proposal", self._node_validate)
        builder.add_node("auto_repair", self._node_auto_repair)
        builder.add_node("escalate_manual", self._node_escalate_manual)
        builder.add_node("human_approval", self._node_human_approval)
        builder.add_node("commit_proposal", self._node_commit_proposal)
        builder.add_node("reject_proposal", self._node_reject_proposal)

        builder.add_edge(START, "validate_proposal")
        builder.add_conditional_edges(
            "validate_proposal",
            self._route_after_validation,
            {
                "approved_for_hitl": "human_approval",
                "retry_repair": "auto_repair",
                "escalate": "escalate_manual",
            },
        )
        # 有环回流：参数钳位修复后重新回到 validate_proposal 校验
        builder.add_edge("auto_repair", "validate_proposal")
        builder.add_edge("escalate_manual", END)
        builder.add_conditional_edges(
            "human_approval",
            self._route_after_human,
            {
                "commit": "commit_proposal",
                "reject": "reject_proposal",
            },
        )
        builder.add_edge("commit_proposal", END)
        builder.add_edge("reject_proposal", END)
        return builder

    @staticmethod
    def _node_validate(state: GraphState) -> dict[str, Any]:
        proposal = ProposalInput.model_validate(state["proposal"])
        check = validate_proposal_rules(proposal)
        return {
            "validation_passed": check.passed,
            "validation_retryable": check.retryable,
            "validation_error": None if check.passed else f"{check.error_code}: {check.message}",
        }

    @staticmethod
    def _route_after_validation(
        state: GraphState,
    ) -> Literal["approved_for_hitl", "retry_repair", "escalate"]:
        if state["validation_passed"]:
            return "approved_for_hitl"
        if state["validation_retryable"] and state["retry_count"] < state["max_retries"]:
            return "retry_repair"
        return "escalate"

    @staticmethod
    def _node_auto_repair(state: GraphState) -> dict[str, Any]:
        # 对可自动回流钳位的超限额或超层级参数做保守修正后重试
        updated = dict(state["proposal"])
        if updated.get("action") == "adjust_mandate_cap" and updated.get("proposed_cap_minor"):
            updated["proposed_cap_minor"] = min(int(updated["proposed_cap_minor"]), MAX_AUTO_CAP_MINOR)
        if updated.get("action") == "promote_distributor" and updated.get("proposed_level"):
            updated["proposed_level"] = min(int(updated["proposed_level"]), MAX_DISTRIBUTOR_LEVEL)
        return {
            "proposal": updated,
            "retry_count": state["retry_count"] + 1,
        }

    @staticmethod
    def _node_escalate_manual(state: GraphState) -> dict[str, Any]:
        receipt = ProposalExecutionReceipt(
            status="escalated_to_human",
            thread_id=state["thread_id"],
            retry_count=state["retry_count"],
            message=f"Validation failed and escalated: {state['validation_error']}",
        )
        return {"receipt": receipt.model_dump()}

    @staticmethod
    def _node_human_approval(state: GraphState) -> dict[str, Any]:
        proposal = ProposalInput.model_validate(state["proposal"])
        # LangGraph 原生 interrupt()：在此持久化 Checkpoint 并等待管理员恢复
        decision_raw = interrupt(
            {
                "thread_id": state["thread_id"],
                "action": proposal.action,
                "tenant_id": proposal.tenant_id,
                "target_id": proposal.target_id,
                "proposed_level": proposal.proposed_level,
                "proposed_cap_minor": proposal.proposed_cap_minor,
                "retry_count": state["retry_count"],
                "reason": proposal.reason,
            }
        )
        decision = HumanDecision.model_validate(decision_raw)
        return {"human_decision": decision.model_dump()}

    @staticmethod
    def _route_after_human(state: GraphState) -> Literal["commit", "reject"]:
        decision = state.get("human_decision") or {}
        return "commit" if decision.get("decision") == "approve" else "reject"

    def _node_commit_proposal(self, state: GraphState) -> dict[str, Any]:
        proposal = ProposalInput.model_validate(state["proposal"])
        decision = HumanDecision.model_validate(state["human_decision"])

        # 二次防重放保护：即使在并发或绕过外层校验进入此节点，仍按 idempotency_key 唯一约束防重复落库
        existing = self._lookup_idempotency(decision.idempotency_key)
        if existing is not None:
            replayed = existing.model_copy(update={"status": "replayed"})
            return {"receipt": replayed.model_dump()}

        audit_id = f"lg_aud_{uuid.uuid4().hex[:12]}"
        receipt = ProposalExecutionReceipt(
            status="committed",
            thread_id=state["thread_id"],
            idempotency_key=decision.idempotency_key,
            audit_record_id=audit_id,
            retry_count=state["retry_count"],
            applied_cap_minor=proposal.proposed_cap_minor,
            applied_level=proposal.proposed_level,
            message=f"Approved by {decision.reviewer_id} and committed via LangGraph.",
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO lg_business_proposals (
                    audit_record_id, thread_id, tenant_id, actor_id, action,
                    target_id, applied_level, applied_cap_minor, status, reviewer_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    state["thread_id"],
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
                "INSERT INTO lg_idempotency_ledger (idempotency_key, thread_id, receipt_json) VALUES (?, ?, ?)",
                (decision.idempotency_key, state["thread_id"], receipt.model_dump_json()),
            )
        return {"receipt": receipt.model_dump()}

    def _node_reject_proposal(self, state: GraphState) -> dict[str, Any]:
        decision = HumanDecision.model_validate(state["human_decision"])
        existing = self._lookup_idempotency(decision.idempotency_key)
        if existing is not None:
            replayed = existing.model_copy(update={"status": "replayed"})
            return {"receipt": replayed.model_dump()}

        receipt = ProposalExecutionReceipt(
            status="rejected",
            thread_id=state["thread_id"],
            idempotency_key=decision.idempotency_key,
            retry_count=state["retry_count"],
            message=f"Rejected by {decision.reviewer_id}: {decision.comment or 'no comment'}",
        )
        with self._conn:
            self._conn.execute(
                "INSERT INTO lg_idempotency_ledger (idempotency_key, thread_id, receipt_json) VALUES (?, ?, ?)",
                (decision.idempotency_key, state["thread_id"], receipt.model_dump_json()),
            )
        return {"receipt": receipt.model_dump()}

    def _lookup_idempotency(self, idempotency_key: str) -> ProposalExecutionReceipt | None:
        row = self._conn.execute(
            "SELECT receipt_json FROM lg_idempotency_ledger WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if not row:
            return None
        return ProposalExecutionReceipt.model_validate(json.loads(row[0]))

    def submit_proposal(self, proposal: ProposalInput, thread_id: str | None = None) -> tuple[ProposalExecutionReceipt, dict[str, Any] | None]:
        """Run graph from START until it interrupts for human approval or escalates to END."""
        tid = thread_id or f"thr_{uuid.uuid4().hex[:10]}"
        initial_state: GraphState = {
            "thread_id": tid,
            "proposal": proposal.model_dump(),
            "retry_count": 0,
            "max_retries": self.max_retries,
            "validation_passed": False,
            "validation_retryable": False,
            "validation_error": None,
            "human_decision": None,
            "receipt": None,
        }
        result = self._graph.invoke(initial_state, config={"configurable": {"thread_id": tid}})
        interrupts = result.get("__interrupt__")
        if interrupts:
            payload = dict(interrupts[0].value)
            receipt = ProposalExecutionReceipt(
                status="awaiting_human",
                thread_id=tid,
                retry_count=payload.get("retry_count", 0),
                applied_cap_minor=payload.get("proposed_cap_minor"),
                applied_level=payload.get("proposed_level"),
                message="Workflow paused at interrupt() awaiting human approval.",
            )
            return receipt, payload

        receipt = ProposalExecutionReceipt.model_validate(result["receipt"])
        return receipt, None

    def resume_proposal(self, thread_id: str, decision: HumanDecision) -> ProposalExecutionReceipt:
        """Resume an interrupted thread with idempotency protection against replay attacks."""
        existing = self._lookup_idempotency(decision.idempotency_key)
        if existing is not None:
            return existing.model_copy(update={"status": "replayed"})

        # 检查当前 thread 是否正处于挂起状态，避免对已完成/不存在的 thread 盲目 resume
        snapshot = self._graph.get_state(config={"configurable": {"thread_id": thread_id}})
        if not snapshot.next:
            raise ValueError(f"Thread '{thread_id}' has no pending interrupt to resume")

        result = self._graph.invoke(
            Command(resume=decision.model_dump()),
            config={"configurable": {"thread_id": thread_id}},
        )
        return ProposalExecutionReceipt.model_validate(result["receipt"])

    def count_committed_rows(self) -> int:
        """Return total committed business records for test verification."""
        row = self._conn.execute("SELECT COUNT(*) FROM lg_business_proposals").fetchone()
        return int(row[0]) if row else 0
