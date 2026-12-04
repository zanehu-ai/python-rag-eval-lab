"""Benchmark & behavioral demo comparing LangGraph cyclic HITL vs Lightweight Harness."""

from __future__ import annotations

import time
import uuid

from .harness_baseline import LightweightHarness
from .langgraph_workflow import ComplianceProposalGraph
from .schemas import HumanDecision, ProposalInput


def benchmark_implementations(iterations: int = 25) -> dict[str, float]:
    """Measure end-to-end propose -> cyclic retry -> human approve latency for both engines."""
    sample_proposal = ProposalInput(
        tenant_id="tenant_demo",
        actor_id="copilot_bot",
        action="adjust_mandate_cap",
        target_id="cust_9001",
        proposed_cap_minor=800_000,  # 超出 500,000 自动上线，触发 1 次有环回流修正
        reason="VIP customer requests higher daily AI mandate cap",
    )

    lg = ComplianceProposalGraph(":memory:")
    t0 = time.perf_counter_ns()
    for i in range(iterations):
        receipt, _ = lg.submit_proposal(sample_proposal, thread_id=f"bench_lg_{i}")
        assert receipt.status == "awaiting_human"
        res = lg.resume_proposal(
            receipt.thread_id,
            HumanDecision(decision="approve", reviewer_id="admin_1", idempotency_key=f"idem_lg_{i}_{uuid.uuid4().hex[:6]}"),
        )
        assert res.status == "committed"
    lg_ms = (time.perf_counter_ns() - t0) / 1_000_000.0 / iterations
    lg.close()

    harness = LightweightHarness(":memory:")
    t1 = time.perf_counter_ns()
    for i in range(iterations):
        receipt, token = harness.create_proposal(sample_proposal)
        assert receipt.status == "awaiting_human" and token is not None
        res = harness.execute_proposal(
            token,
            tenant_id="tenant_demo",
            decision=HumanDecision(decision="approve", reviewer_id="admin_1", idempotency_key=f"idem_har_{i}_{uuid.uuid4().hex[:6]}"),
        )
        assert res.status == "committed"
    harness_ms = (time.perf_counter_ns() - t1) / 1_000_000.0 / iterations
    harness.close()

    return {
        "iterations": float(iterations),
        "langgraph_avg_ms": round(lg_ms, 3),
        "harness_avg_ms": round(harness_ms, 3),
        "speedup_ratio": round(lg_ms / harness_ms, 2) if harness_ms > 0 else 0.0,
    }


def main() -> None:
    stats = benchmark_implementations(iterations=25)
    print("=== LangGraph HITL vs Lightweight Harness Benchmark ===")
    print(f"Iterations per engine : {int(stats['iterations'])}")
    print(f"LangGraph + SqliteSaver: {stats['langgraph_avg_ms']:.3f} ms / workflow")
    print(f"Lightweight Harness    : {stats['harness_avg_ms']:.3f} ms / workflow")
    print(f"Latency Speedup        : {stats['speedup_ratio']:.2f}x faster (Harness vs LangGraph)")


if __name__ == "__main__":
    main()
