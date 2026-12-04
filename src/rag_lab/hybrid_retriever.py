"""Reciprocal Rank Fusion (RRF) hybrid retriever merging lexical BM25 and dense vector ranks."""

from __future__ import annotations

from .bm25_retriever import BM25Retriever
from .models import Chunk, RetrievedChunk, finalize_ranked_chunks
from .vector_retriever import VectorRetriever


class RRFHybridRetriever:
    """Combines sparse BM25 and dense vector retrieval via Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.bm25 = bm25_retriever
        self.vector = vector_retriever
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def retrieve(self, query: str, top_k: int = 5, candidate_k: int | None = None) -> list[RetrievedChunk]:
        """Fuse ranked lists from BM25 and Vector retrievers using RRF."""
        if top_k <= 0:
            return []
        pool_size = candidate_k or max(top_k * 4, 24)
        bm25_hits = self.bm25.retrieve(query, top_k=pool_size)
        vec_hits = self.vector.retrieve(query, top_k=pool_size)

        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, Chunk] = {}

        for hit in bm25_hits:
            cid = hit.chunk.chunk_id
            chunk_lookup[cid] = hit.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + self.bm25_weight / (self.rrf_k + hit.rank)

        for hit in vec_hits:
            cid = hit.chunk.chunk_id
            chunk_lookup[cid] = hit.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + self.vector_weight / (self.rrf_k + hit.rank)

        scored = [(chunk_lookup[cid], score) for cid, score in fused_scores.items()]
        return finalize_ranked_chunks(scored, "hybrid_rrf", top_k)
