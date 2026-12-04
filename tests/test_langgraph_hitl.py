"""Unit tests for LangGraph cyclic HITL workflow (Checkpoint, interrupt, resume, replay) and Harness."""

from pathlib import Path

import pytest

from langgraph_compare.harness_baseline import LightweightHarness
from langgraph_compare.langgraph_workflow import ComplianceProposalGraph
from langgraph_compare.schemas import HumanDecision, ProposalInput


def test_langgraph_cyclic_retry_checkpoint_and_approve_with_replay_guard(tmp_path: Path) -> None:
    db_file = tmp_path / "lg_state.sqlite"
    graph = ComplianceProposalGraph(db_path=db_file, max_retries=1)

    # 1. 提交超过 500,000 自动上线限额的提案 -> 有环回流 auto_repair 钳位至 500,000 -> interrupt() 挂起
    proposal = ProposalInput(
        tenant_id="t_alpha",
        actor_id="copilot",
        action="adjust_mandate_cap",
        target_id="cust_01",
        proposed_cap_minor=750_000,
        reason="Raise daily cap for seasonal shipment peak",
    )
    receipt, interrupt_payload = graph.submit_proposal(proposal, thread_id="thr_approve_01")
    assert receipt.status == "awaiting_human"
    assert receipt.retry_count == 1
    assert receipt.applied_cap_minor == 500_000
    assert interrupt_payload is not None and interrupt_payload["proposed_cap_minor"] == 500_000
    graph.close()

    # 2. 模拟进程重启，重新打开同 SQLite 数据库，从 Checkpoint 恢复并通过人工确认
    restarted_graph = ComplianceProposalGraph(db_path=db_file, max_retries=1)
    decision = HumanDecision(
        decision="approve",
        reviewer_id="admin_alice",
        idempotency_key="idem-approve-001",
        comment="Verified customer KYC",
    )
    committed = restarted_graph.resume_proposal("thr_approve_01", decision)
    assert committed.status == "committed"
    assert committed.applied_cap_minor == 500_000
    assert committed.audit_record_id is not None
    assert restarted_graph.count_committed_rows() == 1

    # 3. 同一幂等键重放攻击必须返回 replayed 且数据库不增加第二条写入
    replayed = restarted_graph.resume_proposal("thr_approve_01", decision)
    assert replayed.status == "replayed"
    assert replayed.audit_record_id == committed.audit_record_id
    assert restarted_graph.count_committed_rows() == 1
    restarted_graph.close()


def test_langgraph_human_reject_and_non_retryable_escalation() -> None:
    graph = ComplianceProposalGraph(":memory:", max_retries=1)

    # 1. 人工拒绝路径
    prop_ok = ProposalInput(
        tenant_id="t_beta",
        actor_id="copilot",
        action="promote_distributor",
        target_id="cust_02",
        proposed_level=2,
        eligible_orders_90d=15,
        reason="Promote qualified partner",
    )
    paused, _ = graph.submit_proposal(prop_ok, thread_id="thr_reject_01")
    assert paused.status == "awaiting_human"

    rejected = graph.resume_proposal(
        "thr_reject_01",
        HumanDecision(
            decision="reject",
            reviewer_id="admin_bob",
            idempotency_key="idem-reject-001",
            comment="Wait until quarterly audit finishes",
        ),
    )
    assert rejected.status == "rejected"
    assert graph.count_committed_rows() == 0

    # 2. 不可自动修正的规则违例（近 90 天订单数不足 10 票）直接转人工升级结束
    prop_bad = ProposalInput(
        tenant_id="t_beta",
        actor_id="copilot",
        action="promote_distributor",
        target_id="cust_03",
        proposed_level=2,
        eligible_orders_90d=3,
        reason="Insufficient orders test",
    )
    escalated, payload = graph.submit_proposal(prop_bad, thread_id="thr_esc_01")
    assert escalated.status == "escalated_to_human"
    assert payload is None
    assert "INSUFFICIENT_90D_ORDERS" in escalated.message
    graph.close()


def test_lightweight_harness_token_security_and_atomic_idempotency() -> None:
    harness = LightweightHarness(":memory:", signing_secret="unit-test-secret", max_retries=1)
    prop = ProposalInput(
        tenant_id="t_gamma",
        actor_id="copilot",
        action="adjust_mandate_cap",
        target_id="cust_88",
        proposed_cap_minor=900_000,
        reason="VIP cap boost",
    )
    receipt, token = harness.create_proposal(prop, now=1_000_000)
    assert receipt.status == "awaiting_human"
    assert receipt.retry_count == 1
    assert receipt.applied_cap_minor == 500_000
    assert token is not None

    # 跨租户防越权校验
    with pytest.raises(PermissionError, match="Cross-tenant"):
        harness.execute_proposal(
            token,
            tenant_id="t_other",
            decision=HumanDecision(decision="approve", reviewer_id="evil", idempotency_key="idem-1"),
            now=1_000_010,
        )

    # Token 过期校验
    with pytest.raises(PermissionError, match="expired"):
        harness.execute_proposal(
            token,
            tenant_id="t_gamma",
            decision=HumanDecision(decision="approve", reviewer_id="admin", idempotency_key="idem-2"),
            now=1_001_000,
        )

    # 正常单事务提交与防重放
    ok_decision = HumanDecision(decision="approve", reviewer_id="admin_gamma", idempotency_key="idem-har-001")
    committed = harness.execute_proposal(token, tenant_id="t_gamma", decision=ok_decision, now=1_000_020)
    assert committed.status == "committed"
    assert harness.count_committed_rows() == 1

    replayed = harness.execute_proposal(token, tenant_id="t_gamma", decision=ok_decision, now=1_000_030)
    assert replayed.status == "replayed"
    assert replayed.audit_record_id == committed.audit_record_id
    assert harness.count_committed_rows() == 1
    harness.close()
