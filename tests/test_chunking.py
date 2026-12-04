"""Unit tests for fixed-length and Markdown section chunking strategies."""

from pathlib import Path

import pytest

from rag_lab.chunking import FixedLengthChunker, MarkdownSectionChunker, load_corpus
from rag_lab.models import Document


def test_fixed_length_chunker_splits_with_overlap() -> None:
    doc = Document(
        doc_id="sample_doc",
        title="Sample Rule",
        content="A" * 250,
        source_path="sample.md",
    )
    chunker = FixedLengthChunker(chunk_size=100, overlap=20)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 3
    assert chunks[0].char_start == 0 and chunks[0].char_end == 100
    assert chunks[1].char_start == 80 and chunks[1].char_end == 180
    assert chunks[2].char_start == 160 and chunks[2].char_end == 250
    assert all(c.strategy == "fixed" for c in chunks)


def test_fixed_length_chunker_validates_bounds() -> None:
    with pytest.raises(ValueError):
        FixedLengthChunker(chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        FixedLengthChunker(chunk_size=100, overlap=100)


def test_markdown_section_chunker_preserves_breadcrumbs() -> None:
    content = (
        "# [RULE-01] 跨境清关规则\n\n"
        "## 适用范围\n"
        "适用于所有空运及海运包裹。\n\n"
        "## 核心条款\n"
        + ("禁止夹带高压气雾罐与未备案锂电池。\n" * 15)
    )
    doc = Document(
        doc_id="rule_01",
        title="[RULE-01] 跨境清关规则",
        content=content,
        source_path="rule_01.md",
    )
    chunker = MarkdownSectionChunker(max_chunk_chars=200, overlap_chars=40)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 3
    assert chunks[0].section_path == "适用范围"
    assert "[文档: [RULE-01] 跨境清关规则 | 小节: 适用范围]" in chunks[0].text
    assert any(c.section_path == "核心条款" for c in chunks)
    # 确保即使大节拆成子块，每个子块仍然保留主标题与小节上下文面包屑
    core_chunks = [c for c in chunks if c.section_path == "核心条款"]
    assert len(core_chunks) >= 2
    for sub in core_chunks:
        assert "[文档: [RULE-01] 跨境清关规则 | 小节: 核心条款]" in sub.text


def test_load_corpus_reads_all_curated_docs() -> None:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    docs = load_corpus(corpus_dir)
    assert 36 <= len(docs) <= 45
    assert all(doc.doc_id and doc.title and doc.content for doc in docs)
