"""Main CLI runner executing the 4 offline RAG baselines over the golden dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bm25_retriever import BM25Retriever
from .chunking import FixedLengthChunker, MarkdownSectionChunker, load_corpus
from .eval_engine import evaluate_pipeline, load_golden_set
from .hybrid_retriever import RRFHybridRetriever
from .models import PipelineReport, QueryEvalResult
from .reranker import CrossFeatureReranker, RerankedHybridRetriever
from .vector_retriever import OfflineSVDEmbeddingProvider, VectorRetriever

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_all_baselines(project_root: Path = DEFAULT_PROJECT_ROOT) -> list[PipelineReport]:
    """Build corpora chunks and execute all four retrieval baselines deterministically."""
    corpus_dir = project_root / "data" / "corpus"
    golden_path = project_root / "data" / "golden_set.jsonl"

    docs = load_corpus(corpus_dir)
    samples = load_golden_set(golden_path)

    fixed_chunks = FixedLengthChunker(chunk_size=140, overlap=20).chunk_corpus(docs)
    section_chunks = MarkdownSectionChunker(max_chunk_chars=520, overlap_chars=60).chunk_corpus(docs)

    # Baseline 1: 固定切分 + BM25
    bm25_fixed = BM25Retriever(fixed_chunks)
    r1 = evaluate_pipeline(
        pipeline_name="1. Fixed-Chunk + BM25",
        chunk_strategy="fixed(140,20)",
        num_chunks=len(fixed_chunks),
        retriever=bm25_fixed,
        samples=samples,
    )

    # Baseline 2: 固定切分 + 离线 SVD 向量
    vec_fixed = VectorRetriever(fixed_chunks, provider=OfflineSVDEmbeddingProvider(n_components=24, random_state=42))
    r2 = evaluate_pipeline(
        pipeline_name="2. Fixed-Chunk + Offline-SVD-Vector",
        chunk_strategy="fixed(140,20)",
        num_chunks=len(fixed_chunks),
        retriever=vec_fixed,
        samples=samples,
    )

    # Baseline 3: 结构切分 + BM25/向量 RRF 混合
    bm25_sec = BM25Retriever(section_chunks)
    vec_sec = VectorRetriever(section_chunks, provider=OfflineSVDEmbeddingProvider(n_components=24, random_state=42))
    hybrid_sec = RRFHybridRetriever(bm25_sec, vec_sec, rrf_k=60)
    r3 = evaluate_pipeline(
        pipeline_name="3. Section-Chunk + BM25/Vector RRF Hybrid",
        chunk_strategy="markdown_section(520,60)",
        num_chunks=len(section_chunks),
        retriever=hybrid_sec,
        samples=samples,
    )

    # Baseline 4: 结构切分 + RRF 混合 + 交叉特征重排
    reranked_sec = RerankedHybridRetriever(
        hybrid_retriever=hybrid_sec,
        reranker=CrossFeatureReranker(),
        fetch_k=15,
    )
    r4 = evaluate_pipeline(
        pipeline_name="4. Section-Chunk + RRF Hybrid + Rerank",
        chunk_strategy="markdown_section(520,60)",
        num_chunks=len(section_chunks),
        retriever=reranked_sec,
        samples=samples,
    )

    return [r1, r2, r3, r4]


def find_notable_badcases(reports: list[PipelineReport]) -> dict[str, list[QueryEvalResult]]:
    """Collect imperfect queries from baselines for root-cause failure analysis."""
    by_pipeline: dict[str, list[QueryEvalResult]] = {}
    for rep in reports:
        imperfect = [
            q
            for q in rep.query_results
            if q.recall_at_5 < 1.0 or q.reciprocal_rank < 1.0 or q.evidence_coverage < 1.0
        ]
        by_pipeline[rep.pipeline_name] = sorted(
            imperfect,
            key=lambda x: (x.recall_at_5, x.reciprocal_rank, x.evidence_coverage, x.sample_id),
        )
    return by_pipeline


def format_markdown_summary(reports: list[PipelineReport]) -> str:
    """Format benchmark tables as concise Markdown."""
    lines = [
        "| Pipeline | Chunks | Recall@3 | Recall@5 | MRR | nDCG@5 | Evidence@3 | Latency (ms/q) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        lines.append(
            f"| {r.pipeline_name} | {r.num_chunks} | {r.avg_recall_at_3:.4f} | {r.avg_recall_at_5:.4f} "
            f"| {r.mrr:.4f} | {r.ndcg_at_5:.4f} | {r.avg_evidence_coverage:.4f} | {r.latency_ms_per_query:.3f} |"
        )
    lines.append("")
    lines.append("### Category Recall@5 Breakdown")
    categories = sorted(reports[0].per_category_recall_5.keys())
    lines.append("| Pipeline | " + " | ".join(categories) + " |")
    lines.append("| --- | " + " | ".join(["---:" for _ in categories]) + " |")
    for r in reports:
        vals = " | ".join(f"{r.per_category_recall_5[c]:.4f}" for c in categories)
        lines.append(f"| {r.pipeline_name} | {vals} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline reproducible RAG evaluation benchmark.")
    parser.add_argument("--json", action="store_true", help="Emit full evaluation report as JSON")
    parser.add_argument("--show-badcases", action="store_true", help="Print imperfect queries per pipeline")
    args = parser.parse_args()

    reports = run_all_baselines()
    if args.json:
        payload = {
            "reports": [r.model_dump() for r in reports],
            "badcases": {
                k: [q.model_dump() for q in v] for k, v in find_notable_badcases(reports).items()
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print(format_markdown_summary(reports))
    if args.show_badcases:
        print("\n### Imperfect / Badcase Inspection")
        badcases = find_notable_badcases(reports)
        for pname, items in badcases.items():
            print(f"\n[{pname}] count={len(items)}")
            for q in items[:8]:
                print(
                    f"  - {q.sample_id} ({q.category}): R@3={q.recall_at_3:.2f}, R@5={q.recall_at_5:.2f}, "
                    f"MRR={q.reciprocal_rank:.2f}, Ev@3={q.evidence_coverage:.2f} | "
                    f"expected={q.relevant_doc_ids} | got={q.retrieved_doc_ids[:3]} | missing_ev={q.missing_evidence_terms}"
                )


if __name__ == "__main__":
    main()
