"""Unit tests for Eval engine metric formulas and end-to-end offline benchmark smoke test."""

import math
from pathlib import Path

from rag_lab.eval_engine import (
    compute_citation_anchor_rate,
    compute_evidence_coverage,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
    dedupe_doc_ids,
    load_golden_set,
)
from rag_lab.models import Chunk, RetrievedChunk
from rag_lab.run_benchmark import run_all_baselines


def _make_hit(doc_id: str, rank: int, text: str) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"{doc_id}::sec::{rank}",
        doc_id=doc_id,
        doc_title=doc_id,
        section_path="条款",
        text=text,
        char_start=0,
        char_end=len(text),
        strategy="markdown_section",
    )
    return RetrievedChunk(
        chunk=chunk,
        score=1.0 / rank,
        rank=rank,
        source_retriever="test",
        citation=f"[{doc_id}#条款]",
    )


def test_ir_metrics_math_exactness() -> None:
    hits = [
        _make_hit("doc_a", 1, "不相关噪音片段"),
        _make_hit("doc_b", 2, "核心规则 48 小时 内完成"),
        _make_hit("doc_b", 3, "补充条件 SHA-256 验证"),
        _make_hit("doc_c", 4, "相关文档二号"),
    ]
    unique_docs = dedupe_doc_ids(hits)
    assert unique_docs == ["doc_a", "doc_b", "doc_c"]

    relevant = ["doc_b", "doc_c"]
    assert compute_recall_at_k(unique_docs, relevant, k=3) == 1.0
    assert compute_recall_at_k(unique_docs, relevant, k=1) == 0.0
    assert compute_reciprocal_rank(unique_docs, relevant, k=5) == 0.5

    expected_dcg = (1.0 / math.log2(2 + 1)) + (1.0 / math.log2(3 + 1))
    expected_idcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1))
    assert math.isclose(compute_ndcg_at_k(unique_docs, relevant, k=5), expected_dcg / expected_idcg, rel_tol=1e-6)

    cov, missing = compute_evidence_coverage(hits, ["48小时", "SHA-256", "缺失条款"], context_chunk_limit=3)
    assert math.isclose(cov, 2 / 3, rel_tol=1e-6)
    assert missing == ["缺失条款"]
    assert compute_citation_anchor_rate(hits, limit=3) == 1.0


def test_golden_set_and_four_baselines_end_to_end() -> None:
    project_root = Path(__file__).resolve().parents[1]
    samples = load_golden_set(project_root / "data" / "golden_set.jsonl")
    assert len(samples) == 30

    reports = run_all_baselines(project_root)
    assert len(reports) == 4
    # 验证所有基线全部产出有效合法指标且离线零 API 跑通
    for rep in reports:
        assert 0.0 <= rep.avg_recall_at_3 <= 1.0
        assert 0.0 <= rep.avg_recall_at_5 <= 1.0
        assert 0.0 <= rep.mrr <= 1.0
        assert 0.0 <= rep.ndcg_at_5 <= 1.0
        assert rep.avg_citation_anchor_rate == 1.0
    # 结构切分 + RRF + Rerank 的 Top-3 证据溯源覆盖率显著高于固定切分基线
    assert reports[3].avg_evidence_coverage > reports[0].avg_evidence_coverage
    assert reports[3].avg_evidence_coverage > reports[1].avg_evidence_coverage
