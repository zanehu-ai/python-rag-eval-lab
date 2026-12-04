"""Document loading and chunking strategies (Fixed-length vs Markdown Section)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from .models import Chunk, Document

_H1_PATTERN = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_H2_H3_PATTERN = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load all Markdown corpus files sorted deterministically by filename."""
    docs: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        h1_match = _H1_PATTERN.search(content)
        title = h1_match.group(1).strip() if h1_match else path.stem
        docs.append(
            Document(
                doc_id=path.stem,
                title=title,
                content=content,
                source_path=str(path),
            )
        )
    return docs


class BaseChunker(ABC):
    """Abstract base interface for document chunkers."""

    strategy_name: str

    @abstractmethod
    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single document into ordered chunks."""

    def chunk_corpus(self, docs: list[Document]) -> list[Chunk]:
        """Split an entire document list into chunks."""
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


class FixedLengthChunker(BaseChunker):
    """Naive fixed-character sliding-window chunker without structural boundary awareness."""

    strategy_name = "fixed"

    def __init__(self, chunk_size: int = 180, overlap: int = 30) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, doc: Document) -> list[Chunk]:
        text = doc.content
        if not text:
            return []

        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        start = 0
        part_idx = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            slice_text = text[start:end].strip()
            if slice_text:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::fixed::{part_idx}",
                        doc_id=doc.doc_id,
                        doc_title=doc.title,
                        section_path=f"offset_{start}_{end}",
                        text=slice_text,
                        char_start=start,
                        char_end=end,
                        strategy="fixed",
                    )
                )
                part_idx += 1
            if end == len(text):
                break
            start += step

        return chunks


class MarkdownSectionChunker(BaseChunker):
    """Structure-aware chunker that splits by Markdown headings and preserves title breadcrumbs."""

    strategy_name = "markdown_section"

    def __init__(self, max_chunk_chars: int = 520, overlap_chars: int = 60) -> None:
        if max_chunk_chars <= 80:
            raise ValueError("max_chunk_chars must exceed 80 to carry heading breadcrumbs")
        if overlap_chars < 0 or overlap_chars >= max_chunk_chars // 2:
            raise ValueError("overlap_chars must be non-negative and smaller than half max_chunk_chars")
        self.max_chunk_chars = max_chunk_chars
        self.overlap_chars = overlap_chars

    def chunk_document(self, doc: Document) -> list[Chunk]:
        content = doc.content
        if not content:
            return []

        headings = list(_H2_H3_PATTERN.finditer(content))
        if not headings:
            return self._split_section_body(
                doc=doc,
                section_title="全文",
                body=content,
                base_offset=0,
                start_index=0,
            )

        sections: list[tuple[str, int, int]] = []
        # 检查 H2 之前是否存在独立导语正文（不含 H1 标题自身）
        first_h2_pos = headings[0].start()
        intro_text = _H1_PATTERN.sub("", content[:first_h2_pos], count=1).strip()
        if intro_text:
            sections.append(("概览", 0, first_h2_pos))

        for idx, match in enumerate(headings):
            sec_title = match.group(2).strip()
            sec_start = match.start()
            sec_end = headings[idx + 1].start() if idx + 1 < len(headings) else len(content)
            sections.append((sec_title, sec_start, sec_end))

        chunks: list[Chunk] = []
        chunk_idx = 0
        for sec_title, sec_start, sec_end in sections:
            raw_body = content[sec_start:sec_end].strip()
            if not raw_body:
                continue
            sub_chunks = self._split_section_body(
                doc=doc,
                section_title=sec_title,
                body=raw_body,
                base_offset=sec_start,
                start_index=chunk_idx,
            )
            chunks.extend(sub_chunks)
            chunk_idx += len(sub_chunks)

        return chunks

    def _split_section_body(
        self,
        doc: Document,
        section_title: str,
        body: str,
        base_offset: int,
        start_index: int,
    ) -> list[Chunk]:
        header_prefix = f"[文档: {doc.title} | 小节: {section_title}]\n"
        budget = max(80, self.max_chunk_chars - len(header_prefix))

        if len(body) <= budget:
            return [
                Chunk(
                    chunk_id=f"{doc.doc_id}::sec::{start_index}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section_path=section_title,
                    text=f"{header_prefix}{body}",
                    char_start=base_offset,
                    char_end=base_offset + len(body),
                    strategy="markdown_section",
                )
            ]

        # 按自然换行/段落尽量不切断单条条款
        lines = body.splitlines(keepends=True)
        windows: list[str] = []
        current: list[str] = []
        current_len = 0

        for line in lines:
            if current and current_len + len(line) > budget:
                windows.append("".join(current).strip())
                # 保留末尾不超过 overlap_chars 的重叠尾部行
                tail: list[str] = []
                tail_len = 0
                for prev_line in reversed(current):
                    if tail_len + len(prev_line) > self.overlap_chars:
                        break
                    tail.insert(0, prev_line)
                    tail_len += len(prev_line)
                current = tail
                current_len = tail_len
            current.append(line)
            current_len += len(line)

        if current:
            windows.append("".join(current).strip())

        result: list[Chunk] = []
        for offset_idx, win_text in enumerate(windows):
            if not win_text:
                continue
            result.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::sec::{start_index + offset_idx}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section_path=section_title,
                    text=f"{header_prefix}{win_text}",
                    char_start=base_offset,
                    char_end=base_offset + len(body),
                    strategy="markdown_section",
                )
            )
        return result
