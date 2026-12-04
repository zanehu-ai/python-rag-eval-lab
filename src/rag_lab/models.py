"""Strongly typed Pydantic models for corpus documents, chunks, retrieval, and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    """Normalized source document loaded from the Markdown knowledge corpus."""

    doc_id: str
    title: str
    content: str
    source_path: str


class Chunk(BaseModel):
    """A text slice produced by a chunking strategy."""

    chunk_id: str
    doc_id: str
    doc_title: str
    section_path: str
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    strategy: Literal["fixed", "markdown_section"]


class RetrievedChunk(BaseModel):
    """A ranked chunk returned by a retriever or reranker with provenance citation."""

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    source_retriever: str
    citation: str


class GoldenSample(BaseModel):
    """One labeled evaluation query from the golden dataset."""

    id: str
    category: str
    difficulty: str
    query: str
    relevant_doc_ids: list[str]
    required_evidence_terms: list[str]


class QueryEvalResult(BaseModel):
    """Per-query evaluation breakdown for one retrieval pipeline."""

    sample_id: str
    category: str
    difficulty: str
    query: str
    relevant_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float
    evidence_coverage: float
    citation_anchor_rate: float
    missing_evidence_terms: list[str]
    top_citations: list[str]


class PipelineReport(BaseModel):
    """Aggregate evaluation metrics across all golden samples."""

    pipeline_name: str
    chunk_strategy: str
    num_chunks: int
    avg_recall_at_3: float
    avg_recall_at_5: float
    mrr: float
    ndcg_at_5: float
    avg_evidence_coverage: float
    avg_citation_anchor_rate: float
    latency_ms_per_query: float
    per_category_recall_5: dict[str, float]
    query_results: list[QueryEvalResult]


def format_citation(chunk: Chunk) -> str:
    """Build a canonical provenance citation anchor from a chunk."""
    return f"[{chunk.doc_id}#{chunk.section_path}]"


def finalize_ranked_chunks(
    scored_chunks: list[tuple[Chunk, float]],
    source_retriever: str,
    top_k: int,
) -> list[RetrievedChunk]:
    """Sort candidates deterministically by descending score and build RetrievedChunk list."""
    ordered = sorted(scored_chunks, key=lambda pair: (-pair[1], pair[0].chunk_id))
    return [
        RetrievedChunk(
            chunk=chunk,
            score=round(float(score), 6),
            rank=idx + 1,
            source_retriever=source_retriever,
            citation=format_citation(chunk),
        )
        for idx, (chunk, score) in enumerate(ordered[:top_k])
    ]
