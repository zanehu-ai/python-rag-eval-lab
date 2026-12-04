"""Cross-feature reranker and optional HTTP rerank API adapter."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol, Sequence, runtime_checkable

from .hybrid_retriever import RRFHybridRetriever
from .models import Chunk, RetrievedChunk, finalize_ranked_chunks
from .tokenizer import extract_identifiers, tokenize_bilingual


@runtime_checkable
class RerankProvider(Protocol):
    """Protocol for pluggable second-stage rerankers."""

    name: str

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Re-score and sort candidate chunks for a query."""


class CrossFeatureReranker:
    """Offline deterministic reranker combining exact identifier alignment, title overlap, and proximity."""

    name = "cross_feature_rerank"

    def __init__(
        self,
        base_weight: float = 0.30,
        coverage_weight: float = 0.25,
        header_weight: float = 0.15,
        identifier_weight: float = 0.22,
        proximity_weight: float = 0.08,
    ) -> None:
        self.base_weight = base_weight
        self.coverage_weight = coverage_weight
        self.header_weight = header_weight
        self.identifier_weight = identifier_weight
        self.proximity_weight = proximity_weight

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or not candidates:
            return []

        max_base = max(c.score for c in candidates) or 1.0
        q_tokens = list(dict.fromkeys(tokenize_bilingual(query)))
        q_token_set = set(q_tokens)
        q_identifiers = extract_identifiers(query)

        scored_chunks: list[tuple[Chunk, float]] = []
        for cand in candidates:
            chunk = cand.chunk
            norm_base = cand.score / max_base

            # 1. 查询词覆盖率（Query Token Coverage）
            c_tokens = set(tokenize_bilingual(chunk.text))
            coverage = len(q_token_set & c_tokens) / len(q_token_set) if q_token_set else 0.0

            # 2. 标题与小节路径语义命中率
            header_tokens = set(tokenize_bilingual(f"{chunk.doc_title} {chunk.section_path}"))
            header_align = len(q_token_set & header_tokens) / len(q_token_set) if q_token_set else 0.0

            # 3. 规则编号 / 报错码 / 数值精确匹配率
            c_identifiers = extract_identifiers(chunk.text)
            if q_identifiers:
                exact_id_ratio = len(q_identifiers & c_identifiers) / len(q_identifiers)
            else:
                exact_id_ratio = coverage

            # 4. 查询核心词对紧密度（Pairwise Proximity）
            proximity = _pairwise_proximity_score(q_tokens, chunk.text)

            final_score = (
                self.base_weight * norm_base
                + self.coverage_weight * coverage
                + self.header_weight * header_align
                + self.identifier_weight * exact_id_ratio
                + self.proximity_weight * proximity
            )
            scored_chunks.append((chunk, final_score))

        return finalize_ranked_chunks(scored_chunks, self.name, top_k)


def _pairwise_proximity_score(query_tokens: list[str], text: str, window_chars: int = 60) -> float:
    """Measure how tightly distinct query tokens co-occur in the chunk body."""
    if len(query_tokens) < 2:
        return 0.0
    lowered = text.lower()
    positions: dict[str, list[int]] = {}
    for tok in query_tokens:
        if len(tok) < 2:
            continue
        idx = lowered.find(tok)
        if idx != -1:
            positions.setdefault(tok, []).append(idx)
            # 最多采样前 3 次出现位置，控制复杂度
            for _ in range(2):
                nxt = lowered.find(tok, idx + len(tok))
                if nxt == -1:
                    break
                positions[tok].append(nxt)
                idx = nxt

    present_tokens = list(positions.keys())
    if len(present_tokens) < 2:
        return 0.0

    close_pairs = 0
    total_pairs = 0
    for i in range(len(present_tokens)):
        for j in range(i + 1, len(present_tokens)):
            total_pairs += 1
            pos_a = positions[present_tokens[i]]
            pos_b = positions[present_tokens[j]]
            min_dist = min(abs(a - b) for a in pos_a for b in pos_b)
            if min_dist <= window_chars:
                close_pairs += 1

    return close_pairs / total_pairs if total_pairs else 0.0


class ExternalHTTPRerankProvider:
    """Optional Cohere / Jina / BGE-Rerank compatible HTTP API adapter (never called offline)."""

    name = "external_http_rerank"

    def __init__(
        self,
        endpoint_url: str | None = None,
        api_key: str | None = None,
        model: str = "BAAI/bge-reranker-v2-m3",
        timeout_s: float = 15.0,
    ) -> None:
        self.endpoint_url = endpoint_url or os.getenv("RERANK_API_URL", "")
        self.api_key = api_key or os.getenv("RERANK_API_KEY", "")
        if not self.endpoint_url or not self.api_key:
            raise ValueError("RERANK_API_URL and RERANK_API_KEY are required for ExternalHTTPRerankProvider")
        self.model = model
        self.timeout_s = timeout_s

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or not candidates:
            return []
        payload = json.dumps(
            {
                "model": self.model,
                "query": query,
                "documents": [c.chunk.text for c in candidates],
                "top_n": min(top_k, len(candidates)),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url=self.endpoint_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        scored = [(candidates[item["index"]].chunk, float(item["relevance_score"])) for item in body["results"]]
        return finalize_ranked_chunks(scored, self.name, top_k)


class RerankedHybridRetriever:
    """Two-stage retrieval pipeline: RRF hybrid candidate recall followed by second-stage reranking."""

    def __init__(
        self,
        hybrid_retriever: RRFHybridRetriever,
        reranker: RerankProvider | None = None,
        fetch_k: int = 15,
    ) -> None:
        self.hybrid = hybrid_retriever
        self.reranker = reranker or CrossFeatureReranker()
        self.fetch_k = fetch_k

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Fetch top-N candidates from RRF hybrid retrieval and re-rank them to top_k."""
        if top_k <= 0:
            return []
        candidates = self.hybrid.retrieve(query, top_k=max(self.fetch_k, top_k))
        return self.reranker.rerank(query, candidates, top_k=top_k)
