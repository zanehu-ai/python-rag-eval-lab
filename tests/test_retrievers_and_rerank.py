"""Unit tests for bilingual tokenizer, BM25, offline SVD vector, RRF hybrid, and reranking."""

from rag_lab.bm25_retriever import BM25Retriever
from rag_lab.hybrid_retriever import RRFHybridRetriever
from rag_lab.models import Chunk
from rag_lab.reranker import CrossFeatureReranker, RerankedHybridRetriever
from rag_lab.tokenizer import extract_identifiers, tokenize_bilingual
from rag_lab.vector_retriever import OfflineSVDEmbeddingProvider, VectorRetriever


def _build_test_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="doc_err::sec::0",
            doc_id="doc_err",
            doc_title="[ERR-DICT] 错误码说明",
            section_path="核心错误码",
            text="[文档: 错误码说明 | 小节: 核心错误码] 返回 ERR-4292 表示收货地址 SHA-256 指纹校验失败，需降级人工 checkout_url。",
            char_start=0,
            char_end=90,
            strategy="markdown_section",
        ),
        Chunk(
            chunk_id="doc_li::sec::0",
            doc_id="doc_li",
            doc_title="[CUST-BAT] 锂电池空运规范",
            section_path="UN3480 限制",
            text="[文档: 锂电池空运规范 | 小节: UN3480 限制] 纯锂电池 UN3480 单箱毛重上限 10 kg，且须粘贴 9 类危险品标签。",
            char_start=0,
            char_end=90,
            strategy="markdown_section",
        ),
        Chunk(
            chunk_id="doc_rent::sec::0",
            doc_id="doc_rent",
            doc_title="[FEE-RENT] 海外仓仓储费",
            section_path="滞纳阶梯费率",
            text="[文档: 海外仓仓储费 | 小节: 滞纳阶梯费率] 免租期 14 天，超出后第 15 天起每日收取 1.50 CNY 仓储占用费。",
            char_start=0,
            char_end=90,
            strategy="markdown_section",
        ),
        Chunk(
            chunk_id="doc_noise::sec::0",
            doc_id="doc_noise",
            doc_title="[WH-PACK] 普通打包指南",
            section_path="日常打包",
            text="[文档: 普通打包指南 | 小节: 日常打包] 仓库收到普通包裹后提供免费防潮缠绕膜和纸箱打包。",
            char_start=0,
            char_end=80,
            strategy="markdown_section",
        ),
    ]


def test_bilingual_tokenizer_preserves_codes_and_cjk_bigrams() -> None:
    tokens = tokenize_bilingual("触发 ERR-4292 后如何通过 checkout_url 降级？")
    assert "err-4292" in tokens
    assert "4292" in tokens
    assert "checkout" in tokens
    assert "降级" in tokens

    ids = extract_identifiers("触发 DG-LIQ-202 和 UN3480 限制 5000")
    assert "dg-liq-202" in ids
    assert "un3480" in ids
    assert "5000" in ids


def test_bm25_and_vector_and_rrf_and_rerank_pipeline() -> None:
    chunks = _build_test_chunks()
    bm25 = BM25Retriever(chunks)
    vec = VectorRetriever(chunks, provider=OfflineSVDEmbeddingProvider(n_components=3, random_state=42))
    hybrid = RRFHybridRetriever(bm25, vec, rrf_k=60)
    reranked = RerankedHybridRetriever(hybrid, CrossFeatureReranker(), fetch_k=4)

    bm25_hits = bm25.retrieve("ERR-4292 指纹校验", top_k=2)
    assert bm25_hits[0].chunk.doc_id == "doc_err"
    assert bm25_hits[0].citation == "[doc_err#核心错误码]"

    vec_hits = vec.retrieve("仓储费占用费第15天", top_k=2)
    assert len(vec_hits) == 2

    rrf_hits = hybrid.retrieve("UN3480 纯锂电池毛重上限", top_k=2)
    assert rrf_hits[0].chunk.doc_id == "doc_li"

    final_hits = reranked.retrieve("ERR-4292 SHA-256 指纹失败降级 checkout_url", top_k=2)
    assert final_hits[0].chunk.doc_id == "doc_err"
    assert final_hits[0].rank == 1
    assert final_hits[0].source_retriever == "cross_feature_rerank"
