"""Pluggable dense vector retriever with deterministic offline SVD/LSA default."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .models import Chunk, RetrievedChunk, finalize_ranked_chunks
from .tokenizer import tokenize_bilingual


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for pluggable dense embedding backends (offline SVD, OpenAI, Ollama, etc.)."""

    name: str

    def fit_and_embed_corpus(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized 2D float matrix of shape (n_texts, dim)."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return an L2-normalized 1D float vector of shape (dim,)."""


class OfflineSVDEmbeddingProvider:
    """Zero-key deterministic offline dense embedder using bilingual TF-IDF + TruncatedSVD (LSA)."""

    name = "offline_svd_lsa"

    def __init__(
        self,
        n_components: int = 24,
        random_state: int = 42,
        min_df: int | None = None,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.min_df = min_df
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def fit_and_embed_corpus(self, texts: Sequence[str]) -> np.ndarray:
        # 大语料采用 min_df=2 模拟通用稠密向量对孤立私有编码(OOV)的弱感知，小测试集自动降为 1 防止词表剪空
        effective_min_df = self.min_df if self.min_df is not None else (2 if len(texts) >= 20 else 1)
        effective_max_df = 0.80 if len(texts) >= 20 else 1.0
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize_bilingual,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
            min_df=effective_min_df,
            max_df=effective_max_df,
        )
        tfidf_matrix = self._vectorizer.fit_transform(texts)
        max_dim = max(2, min(self.n_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=max_dim, random_state=self.random_state)
        dense = self._svd.fit_transform(tfidf_matrix)
        return normalize(dense, norm="l2", copy=False)

    def embed_query(self, text: str) -> np.ndarray:
        if self._svd is None or self._vectorizer is None:
            raise RuntimeError("OfflineSVDEmbeddingProvider must fit corpus before embedding queries")
        tfidf_vec = self._vectorizer.transform([text])
        dense = self._svd.transform(tfidf_vec)
        return normalize(dense, norm="l2", copy=False)[0]


class OpenAIEmbeddingAdapter:
    """Optional OpenAI-compatible HTTP embedding adapter (requires API key; never called offline)."""

    name = "openai_http"

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required when instantiating OpenAIEmbeddingAdapter")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s

    def _call_api(self, inputs: list[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": inputs}).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        vectors = np.array([item["embedding"] for item in body["data"]], dtype=np.float32)
        return normalize(vectors, norm="l2", copy=False)

    def fit_and_embed_corpus(self, texts: Sequence[str]) -> np.ndarray:
        return self._call_api(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._call_api([text])[0]


class OllamaEmbeddingAdapter:
    """Optional local Ollama embedding adapter (requires local Ollama daemon)."""

    name = "ollama_http"

    def __init__(
        self,
        model: str = "bge-m3",
        base_url: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout_s = timeout_s

    def _embed_one(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["embedding"]

    def fit_and_embed_corpus(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.array([self._embed_one(t) for t in texts], dtype=np.float32)
        return normalize(vectors, norm="l2", copy=False)

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array([self._embed_one(text)], dtype=np.float32)
        return normalize(vec, norm="l2", copy=False)[0]


class VectorRetriever:
    """Dense cosine-similarity retriever supporting offline SVD or external embedding providers."""

    def __init__(self, chunks: Sequence[Chunk], provider: EmbeddingProvider | None = None) -> None:
        if not chunks:
            raise ValueError("chunks cannot be empty")
        self.chunks = list(chunks)
        self.provider = provider or OfflineSVDEmbeddingProvider()
        self._matrix = self.provider.fit_and_embed_corpus([c.text for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Rank chunks by cosine similarity in dense embedding space."""
        if top_k <= 0:
            return []
        query_vec = self.provider.embed_query(query)
        similarities = self._matrix @ query_vec
        scored = list(zip(self.chunks, (float(s) for s in similarities), strict=True))
        return finalize_ranked_chunks(scored, f"vector:{self.provider.name}", top_k)
