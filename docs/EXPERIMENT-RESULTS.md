# RAG 混合检索与自动化 Eval 实验结果报告

> 本文档中所有量化指标与坏例均来自本仓库 **100% 离线零密钥** 运行 `PYTHONPATH=src .venv/bin/python -m rag_lab.run_benchmark --show-badcases` 的真实输出。

## 1. 实验设置（Dataset & Baselines）

- **脱敏知识库（`data/corpus/`）**：44 篇虚构但贴近真实跨境商业规则的 Markdown 文档（覆盖清关与危险品合规、零浮点 FIFO 账本、仓配单号前缀与理赔、多租户风控与 HITL SOP、跨境税务与阶梯费率 5 大领域）。
- **黄金评测集（`data/golden_set.jsonl`）**：30 道人工标注评测样本，均衡分为 5 类高难场景（每类 6 题）：
  - `rule_code`（规则编号/监管代码精确查询）
  - `prefix_threshold`（单号前缀与关键阈值参数查询）
  - `bilingual_mixed`（中英混杂与错误码字典查询）
  - `paraphrase_semantic`（不带标题原词的口语近义改写）
  - `multi_constraint`（跨条款与易混淆干扰项约束）
- **评测窗口与代理指标**：
  - 检索阶段统一返回 **Top-5 Chunks**（`retrieve_chunk_top_k=5`）按首次出现顺序对 `doc_id` 去重后计算文档级 `Recall@3`、`Recall@5`、`MRR` 与 `nDCG@5`；
  - `Evidence@3`（Faithfulness / Grounding Proxy）：统计实际送入生成上下文的前 3 个切片（Top-3 Chunks）中包含标注 `required_evidence_terms` 的比例，用于捕获“虽然命中了正确文档编号，但核心参数被切分截断或漏掉关键小节”的真实生成风险；
  - `Citation@3`：验证 Top-3 切片是否全部携带规范溯源锚点 `[doc_id#section_path]`（所有基线均为 `1.0000`）。

---

## 2. 四条基线真实对比数据

| Pipeline | Chunks | Recall@3 | Recall@5 | MRR | nDCG@5 | Evidence@3 | Latency (ms/q) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Fixed-Chunk + BM25 (`fixed(140,20)`) | 192 | 1.0000 | 1.0000 | 0.9833 | 0.9877 | 0.7111 | ~0.42 |
| 2. Fixed-Chunk + Offline-SVD-Vector (`fixed(140,20)`) | 192 | 0.9667 | 0.9667 | 0.9000 | 0.9175 | 0.5889 | ~0.36 |
| 3. Section-Chunk + BM25/Vector RRF Hybrid (`markdown_section(520,60)`) | 108 | 0.9667 | 1.0000 | 0.8917 | 0.9160 | 0.8778 | ~0.69 |
| 4. Section-Chunk + RRF Hybrid + Rerank (`markdown_section(520,60)`) | 108 | 0.9667 | 1.0000 | 0.9583 | 0.9687 | 0.9444 | ~1.79 |

### 分题型 Recall@5 明细

| Pipeline | bilingual_mixed | multi_constraint | paraphrase_semantic | prefix_threshold | rule_code |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Fixed-Chunk + BM25 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2. Fixed-Chunk + Offline-SVD-Vector | 1.0000 | 1.0000 | 0.8333 | 1.0000 | 1.0000 |
| 3. Section-Chunk + BM25/Vector RRF Hybrid | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4. Section-Chunk + RRF Hybrid + Rerank | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

> **关键发现（打破“只看文档级 MRR”的假象）**：
> 1. **为什么 Baseline 1 (`Fixed + BM25`) 的文档级 MRR 高达 `0.9833`，但 `Evidence@3` 却暴跌至 `0.7111`？** 因为 `140` 字符的盲目滑动切分把条款前提和关键阈值撕裂成 192 个碎片，BM25 哪怕能凭关键词把“同一文档的某一片段”捞进 Top-1（使文档级 Recall@5 虚高为 1.0000），但前 3 个切片里**缺失近 29% 的关键答案证据**，直接喂给大模型会产生严重漏答或幻觉！
> 2. **为什么 Baseline 2 (`Fixed + Offline-SVD-Vector`) 整体垫底（`Evidence@3 = 0.5889`，`MRR = 0.9000`）？** 稠密降维既丢失了孤立缩写/数值精确边界，叠加固定硬切导致上下文破碎，在 `paraphrase_semantic`（`0.8333`）等需要准确实体边界的场景直接漏召回。
> 3. **为什么 Baseline 3 (`Section + RRF Hybrid`) 修复了覆盖率却拉低了 Top-1 精度（`MRR = 0.8917`），直到加上 Baseline 4 (`Rerank`) 才全面起飞（`MRR = 0.9583`, `nDCG@5 = 0.9687`, `Evidence@3 = 0.9444`）？** 等权 RRF 虽然补齐了全部文档召回（`Recall@5 = 1.0000`），但也把稠密向量的语义泛化噪声带进了前两名；引入二阶段 `CrossFeatureReranker` 后，`MRR` 跳升 **+0.0666**、`nDCG@5` 跳升 **+0.0527**、`Evidence@3` 跳升 **+0.0666**（较 Baseline 1 提升 **+23.33 个百分点**，较 Baseline 2 提升 **+35.55 个百分点**）。

---

## 3. 五条真实坏例（Badcase）深度归因与调优方向

以下 5 条坏例均直接采自脚本真实评估输出：

### Badcase 1：离线向量在“中文口语大写数字 + 英文缩写”上彻底漏召回（`q24` @ Baseline 2）
- **查询**：`往欧洲各国发不超过一百五十欧元的小商品走一站式清关，税号编码共几位且哪两字母打头？`
- **期望文档**：`38_tax_eu_ioss_format`（核心证据：`12 位`、`IM`、`150 EUR`）
- **Baseline 2 实测输出**：`Recall@3 = 0.00, Recall@5 = 0.00, MRR = 0.00, Evidence@3 = 0.3333`；Top-3 返回 `05_customs_personal_limit`、`01_customs_lithium_battery`、`07_customs_electronics_cert`。
- **归因**：文档写的是阿拉伯数字 `150 EUR` 和英文缩写 `IOSS` 与 `欧盟 27 国`，查询使用的是中文大写“一百五十欧元”、“欧洲”和“一站式清关”。低维稠密 LSA 在固定切分碎片上只捕捉到“欧洲/清关/包裹”等泛语义，完全偏离了 `38_tax_eu_ioss_format`。
- **解决验证**：Baseline 3/4 通过结构化小节面包屑与 BM25+RRF 混合后，`q24` 恢复至 `Recall@5 = 1.00`，经 Baseline 4 Rerank 直接升至 `MRR = 1.00, Evidence@3 = 1.00`。

### Badcase 2：固定长度切分撕裂数字条款导致生成侧严重失血（`q04` @ Baseline 1 & 2）
- **查询**：`CUSTOMS_INSPECTION_HOLD 多少天不回复进 CUST-HOLD-30D？`
- **期望文档**：`08_customs_hold_abandonment`（核心证据：`30 个自然日`、`第 31 天`、`CUST-HOLD-30D`）
- **Baseline 1/2 实测输出**：`Recall@5 = 1.00, MRR = 1.00`，但 `Evidence@3 = 0.3333`（缺失 `30 个自然日`、`第 31 天`），Top-3 切片为 `offset_0_140`、`offset_360_465`、`offset_120_260`。
- **归因**：查询关键词集中在文档开头与结尾的规则号 `CUST-HOLD-30D` 及状态名，而真正的天梯明细（1–10天 / 11–30天 / 第31天）夹在中间切片边缘。固定窗口把同一规则的标题与参数硬生生拆开，制造了“文档对了但答案不在上下文里”的假阳性高分。
- **解决验证**：切换到 `MarkdownSectionChunker`（Baseline 3/4）按完整规则小节聚合后，`q04` 的 `Evidence@3` 直接恢复满分 `1.0000`。

### Badcase 3：口语近义词撞车兄弟文档原词导致排位跌出 Top-3（`q21` @ Baseline 3 & 4）
- **查询**：`包裹寄到海外集运库里白放超过两星期之后，第三周起每天每件要交多少库位占用费？`
- **期望文档**：`36_fee_warehouse_rent_d14`（核心证据：`14 个自然日`、`1.50 CNY`、`3.00 CNY`）
- **Baseline 4 实测输出**：`Recall@3 = 0.00, Recall@5 = 1.00, MRR = 0.25, Evidence@3 = 0.00`；Top-3 被 `20_warehouse_unclaimed_parcels`、`43_warehouse_inbound_forecast`、`24_warehouse_wave_shortpick` 占据，`36` 排第 4。
- **归因**：这是一个非常典型的**跨词表碰撞坏例**：用户口语说“两星期”、“库位占用费”，而 `36` 写的是“14 个自然日”、“滞纳仓储费”；与此同时，干扰文档 `20`（无主件规则）刚好原文出现了“**库位占用费**”五字，干扰文档 `43` 出现了“**14 天免费仓储期**”与“**集运**”！离线字面特征 Reranker 被字面精准撞车误导。
- **工程调优方向**：接入基于深度语义的 Cross-Encoder 模型（如 `BAAI/bge-reranker-v2-m3`，本仓库已预留 `ExternalHTTPRerankProvider` 接口）识别“两星期=14天 / 库位占用费≈滞纳仓储费”，或在查询改写阶段维护受控的领域同义词词典。

### Badcase 4：“录像”与“视频”跨词错位导致排序屈居第二（`q19` @ Baseline 4）
- **查询**：`快递收到打开里面东西摔坏了，最晚几小时内必须发一镜到底录像找客服赔钱？`
- **期望文档**：`21_warehouse_damage_claim`
- **Baseline 4 实测输出**：`Recall@3 = 1.00, Recall@5 = 1.00, MRR = 0.50, Evidence@3 = 1.00`；第 1 名为 `24_warehouse_wave_shortpick`（`[24_warehouse_wave_shortpick#挂起处置与跨区找货 SLA]`），`21` 排第 2 与第 3 名。
- **归因**：`21` 文档整篇使用“开箱**视频**”和“48 小时内”；而干扰文档 `24` 恰好包含“监控**录像**”和“4 **小时内**”。因为离线分词没有“录像 ↔ 视频”语义向量映射，字面重排器把第 1 顺位让给了 `24`。
- **工程调优方向**：同样需要接入语义 Embedding（如 `bge-m3`）与语义 Reranker 消除同义名词鸿沟。

### Badcase 5：多小节独立竞争导致同文档关键参数小节落选 Top-3（`q23` & `q11` @ Baseline 4）
- **查询 (`q23`)**：`棉被羽绒服这种又大又轻的蓬松货怎么算计费公斤数，走国际特快航空按多少除数折算？`
- **期望文档**：`18_warehouse_volumetric_weight`（核心证据：`5000`、`6000`、`Express Air`）
- **Baseline 4 实测输出**：`Recall@3 = 1.00, MRR = 1.00`，但 `Evidence@3 = 0.6667`（缺失 `Express Air`）。Top-3 切片依次为：`[18#打包压缩建议]`、`[18#实重与体积重取大原则]`、`[41#航空危险品与弱磁货物分类]`。
- **归因**：文档 `18` 被切成了 3 个小节。查询前端包含的“羽绒服”仅出现在第 3 小节 `打包压缩建议` 中，“计费/实重”命中了第 1 小节，前两个切片直接抢走了 Top-2；第 3 个切片位被含“航空”的 `41` 夺走，导致真正包含 `Express Air` 与 `/5000` 的第 2 小节 `体积重除数标准` 被挤到 Top-3 之外！（`q11` 亦因第 2 小节落出 Top-3 而缺失 `72 小时`）。
- **工程调优方向**：采用 **Parent-Document / Small-to-Big Retrieval**：以小节 Chunk 做精细索引检索，当某篇文档进入 Top-2 时，自动聚合或回召该文档的相邻兄弟小节或整篇摘要送入生成器，即可在不扩大向量噪音的前提下把 `Evidence@3` 稳定推向 `1.00`。
