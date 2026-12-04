"""Deterministic RAG evaluation engine (Recall@k, MRR, nDCG@5, and Citation Evidence Coverage)."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Protocol, Sequence

from .models import GoldenSample, PipelineReport, QueryEvalResult, RetrievedChunk

_WHITESPACE_RE = re.compile(r"\s+")
_CITATION_RE = re.compile(r"^\[[^\[\]#]+#[^\[\]]+\]$")


class RetrieverProtocol(Protocol):
    """Minimal retriever contract consumed by the evaluation engine."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return up to top_k ranked chunks."""


def load_golden_set(path: Path) -> list[GoldenSample]:
    """Load golden evaluation samples from a JSONL file."""
    samples: list[GoldenSample] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        samples.append(GoldenSample.model_validate(json.loads(line)))
    return samples


def dedupe_doc_ids(results: Sequence[RetrievedChunk]) -> list[str]:
    """Extract unique doc_ids ordered by their first appearance in ranked chunks."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in results:
        if item.chunk.doc_id not in seen:
            seen.add(item.chunk.doc_id)
            ordered.append(item.chunk.doc_id)
    return ordered


def compute_recall_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int) -> float:
    """Compute document-level Recall@k."""
    rel_set = set(relevant_doc_ids)
    if not rel_set or k <= 0:
        return 0.0
    hits = len(set(retrieved_doc_ids[:k]) & rel_set)
    return hits / len(rel_set)


def compute_reciprocal_rank(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    """Compute Reciprocal Rank (1 / first_relevant_rank) within top-k unique documents."""
    rel_set = set(relevant_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Sequence[str], k: int = 5) -> float:
    """Compute binary-relevance nDCG@k over unique ranked document IDs."""
    rel_set = set(relevant_doc_ids)
    if not rel_set or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _normalize_compact(text: str) -> str:
    return _WHITESPACE_RE.sub("", text).lower()


def compute_evidence_coverage(
    chunks: Sequence[RetrievedChunk],
    required_terms: Sequence[str],
    context_chunk_limit: int = 3,
) -> tuple[float, list[str]]:
    """Measure how many required evidence facts appear in the top-N retrieved context chunks.

    Acts as a deterministic, zero-LLM Faithfulness / Grounding proxy.
    """
    if not required_terms:
        return 1.0, []
    combined_compact = _normalize_compact("\n".join(item.chunk.text for item in chunks[:context_chunk_limit]))
    matched = 0
    missing: list[str] = []
    for term_spec in required_terms:
        alternatives = [alt.strip() for alt in term_spec.split("|") if alt.strip()]
        if any(_normalize_compact(alt) in combined_compact for alt in alternatives):
            matched += 1
        else:
            missing.append(term_spec)
    return matched / len(required_terms), missing


def compute_citation_anchor_rate(chunks: Sequence[RetrievedChunk], limit: int = 3) -> float:
    """Verify the fraction of top chunks carrying a valid [doc_id#section] provenance anchor."""
    window = chunks[:limit]
    if not window:
        return 0.0
    valid = sum(1 for item in window if _CITATION_RE.match(item.citation))
    return valid / len(window)


def evaluate_pipeline(
    pipeline_name: str,
    chunk_strategy: str,
    num_chunks: int,
    retriever: RetrieverProtocol,
    samples: Sequence[GoldenSample],
    retrieve_chunk_top_k: int = 5,
) -> PipelineReport:
    """Run deterministic evaluation over all golden samples and aggregate metrics."""
    if not samples:
        raise ValueError("Golden sample list cannot be empty")

    results: list[QueryEvalResult] = []
    per_cat_scores: dict[str, list[float]] = {}

    start_ns = time.perf_counter_ns()
    for sample in samples:
        # 多取几个 chunk 以确保去重后至少能覆盖到 top-5 不同文档
        retrieved = retriever.retrieve(sample.query, top_k=retrieve_chunk_top_k)
        unique_docs = dedupe_doc_ids(retrieved)

        r3 = compute_recall_at_k(unique_docs, sample.relevant_doc_ids, k=3)
        r5 = compute_recall_at_k(unique_docs, sample.relevant_doc_ids, k=5)
        rr = compute_reciprocal_rank(unique_docs, sample.relevant_doc_ids, k=5)
        ndcg5 = compute_ndcg_at_k(unique_docs, sample.relevant_doc_ids, k=5)
        ev_cov, missing_ev = compute_evidence_coverage(retrieved, sample.required_evidence_terms, context_chunk_limit=3)
        cit_rate = compute_citation_anchor_rate(retrieved, limit=3)

        per_cat_scores.setdefault(sample.category, []).append(r5)
        results.append(
            QueryEvalResult(
                sample_id=sample.id,
                category=sample.category,
                difficulty=sample.difficulty,
                query=sample.query,
                relevant_doc_ids=sample.relevant_doc_ids,
                retrieved_doc_ids=unique_docs[:5],
                recall_at_3=round(r3, 4),
                recall_at_5=round(r5, 4),
                reciprocal_rank=round(rr, 4),
                ndcg_at_5=round(ndcg5, 4),
                evidence_coverage=round(ev_cov, 4),
                citation_anchor_rate=round(cit_rate, 4),
                missing_evidence_terms=missing_ev,
                top_citations=[item.citation for item in retrieved[:3]],
            )
        )
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

    n = len(results)
    per_category_recall_5 = {
        cat: round(sum(vals) / len(vals), 4) for cat, vals in sorted(per_cat_scores.items())
    }

    return PipelineReport(
        pipeline_name=pipeline_name,
        chunk_strategy=chunk_strategy,
        num_chunks=num_chunks,
        avg_recall_at_3=round(sum(r.recall_at_3 for r in results) / n, 4),
        avg_recall_at_5=round(sum(r.recall_at_5 for r in results) / n, 4),
        mrr=round(sum(r.reciprocal_rank for r in results) / n, 4),
        ndcg_at_5=round(sum(r.ndcg_at_5 for r in results) / n, 4),
        avg_evidence_coverage=round(sum(r.evidence_coverage for r in results) / n, 4),
        avg_citation_anchor_rate=round(sum(r.citation_anchor_rate for r in results) / n, 4),
        latency_ms_per_query=round(elapsed_ms / n, 3),
        per_category_recall_5=per_category_recall_5,
        query_results=results,
    )
