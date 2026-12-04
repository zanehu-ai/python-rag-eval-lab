# Python 混合检索 RAG Eval 与 LangGraph HITL 对比实验室
# Offline-Reproducible Hybrid RAG + Eval & LangGraph HITL Benchmark Lab

一个 **100% 离线、零 API Key、完全确定性可复现** 的企业级 AI 工程实验仓，围绕跨境合规、零浮点账本与仓配运营场景，实证验证两大生产核心命题：

1. **实验 A（`src/rag_lab/`）**：企业级知识检索为何不能只靠“固定长度切分 + 纯向量检索”——通过 44 篇结构化脱敏业务文档与 30 道高难黄金评测集，量化对比 **4 条检索管线** 的 `Recall@3`、`Recall@5`、`MRR`、`nDCG@5` 与生成侧证据覆盖率（`Evidence@3`），并沉淀 5 条真实坏例归因。
2. **实验 B（`src/langgraph_compare/`）**：基于真实 `langgraph`（`StateGraph` + `SqliteSaver` + `interrupt()`）实现带**有环自动修正重试 + 断点持久化 + 人工确认防重放**的合规工作流，并与自研轻量确定性 Harness（HMAC `Proposal Token` + 单事务幂等账本）进行实测性能与架构取舍对比。

---

An **offline-reproducible, zero-API-key** AI engineering benchmark repository focused on cross-border compliance, no-float financial ledgers, and warehouse operations:

- **Experiment A (`src/rag_lab/`)**: Evaluates 4 progressive RAG baselines over 44 curated bilingual Markdown knowledge docs and 30 labeled golden queries (`Recall@3`, `Recall@5`, `MRR`, `nDCG@5`, and `Evidence@3` faithfulness proxy), complete with 5 documented failure root causes.
- **Experiment B (`src/langgraph_compare/`)**: Implements a cyclic validation + SQLite checkpoint + `interrupt()` HITL compliance workflow on real `langgraph` (`v1.x`) and benchmarks it against a lightweight HMAC-token single-transaction Harness.

---

## 1. 实测结果摘要 / Benchmark Summary

### 实验 A：四条 RAG 检索基线实测对比（30 道黄金集 / Top-5 切片预算）

| Pipeline | Chunks | Recall@3 | Recall@5 | MRR | nDCG@5 | Evidence@3 | Latency (ms/q) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Fixed-Chunk + BM25 | 192 | 1.0000 | 1.0000 | 0.9833 | 0.9877 | 0.7111 | ~0.42 |
| 2. Fixed-Chunk + Offline-SVD-Vector | 192 | 0.9667 | 0.9667 | 0.9000 | 0.9175 | 0.5889 | ~0.36 |
| 3. Section-Chunk + BM25/Vector RRF Hybrid | 108 | 0.9667 | 1.0000 | 0.8917 | 0.9160 | 0.8778 | ~0.69 |
| 4. Section-Chunk + RRF Hybrid + Rerank | 108 | 0.9667 | 1.0000 | 0.9583 | 0.9687 | 0.9444 | ~1.79 |

- **核心洞察**：固定切分虽然在文档级召回上靠字面词频获得高分，但切碎规则上下文导致实际喂给大模型的 `Evidence@3` 仅 **0.5889–0.7111**；结构化小节切分 + RRF 混合 + 交叉特征重排将 `Evidence@3` 提升至 **0.9444**（`nDCG@5 = 0.9687`, `MRR = 0.9583`）。详尽分析与 5 条真实 Badcase 见 [docs/EXPERIMENT-RESULTS.md](docs/EXPERIMENT-RESULTS.md)。

### 实验 B：LangGraph 有环 HITL vs 自研轻量 Harness 实测对比（25 轮端到端基准）

| 指标 | LangGraph (`SqliteSaver` + `interrupt()`) | 自研轻量 Harness (`Proposal Token` + 单事务) |
| --- | --- | --- |
| 平均工作流耗时 | **2.647 ms / workflow** | **0.037 ms / workflow**（快 ~71.8x） |
| 事务绑定能力 | Checkpointer 与业务 DB 连接需物理隔离，最终一致 | 校验、防重放与落库共享单一数据库原子事务 |

完整 6 维对比（代码复杂度、延迟、强类型契约、DB 事务一致性、HITL 幂等与可观测性）见 [docs/HARNESS-VS-LANGGRAPH.md](docs/HARNESS-VS-LANGGRAPH.md)。

---

## 2. 一键本地复现 / Quick Start (100% Offline)

```bash
# 1. 创建 Python 3.12 虚拟环境并安装依赖（支持 uv 或标准 pip）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. 运行全部单元测试（零密钥、全离线）
.venv/bin/pytest

# 3. 复现实验 A：四条 RAG 基线定量指标与 Badcase 输出
PYTHONPATH=src .venv/bin/python -m rag_lab.run_benchmark --show-badcases

# 4. 复现实验 B：LangGraph 有环 HITL vs 轻量 Harness 延迟基准
PYTHONPATH=src .venv/bin/python -m langgraph_compare.run_demo
```

### 可选外部模型接入（Plug-and-Play External Providers）

默认检索使用零密钥的确定性双语 BM25 与 `OfflineSVDEmbeddingProvider`（TF-IDF + TruncatedSVD LSA）以及 `CrossFeatureReranker`；代码中已按标准接口协议预留可插拔适配器：
- 嵌入向量适配器：`OpenAIEmbeddingAdapter`、`OllamaEmbeddingAdapter`（见 `src/rag_lab/vector_retriever.py`）
- 语义重排适配器：`ExternalHTTPRerankProvider`（兼容 Cohere / BGE / Jina `/rerank` 接口，见 `src/rag_lab/reranker.py`）

---

## 3. 仓库结构 / Repository Layout

```text
├── .github/workflows/ci.yml        # 离线零密钥 GitHub Actions CI
├── data/
│   ├── corpus/                     # 44 篇脱敏、结构化跨境合规/账本/仓配知识库
│   └── golden_set.jsonl            # 30 道五类黄金评测集
├── docs/
│   ├── EXPERIMENT-RESULTS.md       # 四基线定量评测与 5 条真实 Badcase 归因
│   └── HARNESS-VS-LANGGRAPH.md     # LangGraph vs Dify vs 自研 Harness 架构取舍
├── src/
│   ├── rag_lab/                    # 切分、双语分词、BM25、向量、RRF、Rerank 与 Eval 引擎
│   └── langgraph_compare/          # LangGraph Cyclic HITL 工作流与轻量 Harness 对比实现
└── tests/                          # 覆盖切分、检索重排、指标公式与 HITL 防重放的完整单测
```
