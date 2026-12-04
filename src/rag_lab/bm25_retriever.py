"""BM25 lexical retriever tailored for mixed Chinese/English technical queries."""

from __future__ import annotations

from typing import Sequence

from rank_bm25 import BM25Okapi

from .models import Chunk, RetrievedChunk, finalize_ranked_chunks
from .tokenizer import tokenize_bilingual


class BM25Retriever:
    """Offline BM25Okapi retriever powered by deterministic bilingual tokenization."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("chunks cannot be empty")
        self.chunks = list(chunks)
        self._corpus_tokens = [tokenize_bilingual(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens, k1=k1, b=b)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Rank chunks using BM25 relevance scores."""
        if top_k <= 0:
            return []
        query_tokens = tokenize_bilingual(query)
        if not query_tokens:
            return finalize_ranked_chunks([(c, 0.0) for c in self.chunks], "bm25", top_k)

        scores = self._bm25.get_scores(query_tokens)
        scored = list(zip(self.chunks, (float(s) for s in scores), strict=True))
        return finalize_ranked_chunks(scored, "bm25", top_k)
