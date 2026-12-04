# LangGraph vs Dify vs 自研轻量 Harness 工程架构对比报告

> 本报告结合本仓 [src/langgraph_compare/](file:///Users/albert/SI-Workspaces/work/ops/python-rag-eval-lab/src/langgraph_compare/) 的真实对比实现（`langgraph==1.2.25` + `langgraph-checkpoint-sqlite==3.1.3` vs 零框架确定性 Harness）及实测数据，客观分析三类 AI Agent 编排底座在高合规商业系统中的真实工程取舍。

## 1. 本地实测对比数据（`python -m langgraph_compare.run_demo`）

对同一套合规运营提案业务逻辑（**参数超限校验失败 -> 有环自动钳位回流修正 -> 人工确认中断 HITL -> 同意落库 / 拒绝 / `Idempotency-Key` 防重放**）连续执行 25 次端到端流程的实测对比：

| 对比项 | LangGraph (`StateGraph` + `SqliteSaver` + `interrupt()`) | 自研轻量 Harness（HMAC `Proposal Token` + 单事务 DB 锁） |
| --- | --- | --- |
| **实现源码文件** | `src/langgraph_compare/langgraph_workflow.py`（315 行） | `src/langgraph_compare/harness_baseline.py`（228 行） |
| **依赖包体积 / 引入链** | 需引入 `langgraph`、`langchain-core`、`langgraph-checkpoint-sqlite`、`ormsgpack`、`langsmith` 等 20+ 传递依赖 | 仅依赖 Python 标准库（`hmac`/`hashlib`/`sqlite3`）+ `pydantic` |
| **实测单流程平均耗时** | **2.647 ms / workflow** | **0.037 ms / workflow**（快约 **71.8x**） |
| **状态持久化与事务模型** | `SqliteSaver` 独立维护 `checkpoints` / `writes` 二进制序列化表，与业务表**双连接、双事务最终一致** | 令牌无状态 HMAC 签名校验，确认落库与 `idempotency_ledger` 在**同一个数据库单事务**内原子提交 |
| **实测踩坑记录** | 初版试图让 `SqliteSaver` 与业务表复用同一个 `sqlite3.Connection` 时直接触发 `sqlite3.OperationalError: cannot commit - no transaction is active`（Checkpointer 内部自行提交打断业务事务），必须物理隔离两套连接并在节点内部显式补幂等表 | 天然共享单一数据库连接，支持 `BEGIN IMMEDIATE` / PostgreSQL `FOR UPDATE` + `SAVEPOINT` 原子级防并发重扣 |

---

## 2. 六维全景对比：LangGraph vs Dify vs 自研轻量 Harness

| 评估维度 | Dify（低代码编排平台） | LangGraph（通用图状态机框架） | 自研轻量 Harness（如 `x-forge` / Copilot） |
| --- | --- | --- | --- |
| **1. 代码与运维复杂度** | 低代码拖拽极快，但需部署维护独立容器群（API/Worker/Redis/Weaviate/PG），跨系统鉴权、灰度与 Git 代码审查困难 | 代码优先（Code-first），图节点与条件边清晰，但需管理 `TypedDict` 状态快照演进、序列化兼容与 `SqliteSaver`/`PostgresSaver` 运维表 | 极简纯代码（200–400 行核心），与现有 Web/API 进程同生共死，零外部中间件税，完美接入现有 Git PR / AST 架构门禁 |
| **2. 运行时编排延迟** | 较高（HTTP 网关跳数 + Redis 队列调度 + 节点日志序列化，通常增加 50–200ms 编排底噪） | 中低（本地进程图调度 + Msgpack Checkpoint 序列化 + 多次写库，本机实测 ~2.65 ms/流程） | 极低（内存函数调用 + 单次业务 SQL 事务，本机实测 ~0.037 ms/流程，适合高频网关护栏） |
| **3. 强类型契约（Pydantic / Zod）** | 偏弱（画布节点变量通过字典与 Jinja 模板拼接传递，缺乏编译期/部署前静态全链路契约校验） | 中等（图内部通道传统偏向 `TypedDict`，结合 Pydantic 需额外手写序列化转换，且 `interrupt()` 恢复值需人工二次验证） | 极强（端到端 `Zod` / `Pydantic` 输入输出白名单校验，支持 `scrubSensitive` 脱敏清洗与协议层自动拒绝未声明字段） |
| **4. 数据库事务强一致绑定** | 不支持（平台工作流黑盒运行，业务数据库写入只能通过外部 HTTP Webhook，无法共享事务锁或 `SAVEPOINT`） | 困难（框架内部 Checkpointer 自行控制 `commit()`，无法安全将“图恢复推进”与“钱包行锁扣款”包裹在同一个不可分割数据库事务里） | **原生强一致**（直接嵌入业务领域服务，与客户根锁 `FOR UPDATE`、零浮点账本、Outbox 发件箱共享单一事务原子提交/回滚） |
| **5. HITL 幂等与防越权** | 基础人工介入节点偏运营审核场景，缺少绑死当前登录主体、`tenant_id` 与防重放 `Idempotency-Key` 的金融级校验 | 提供原生 `interrupt()` + `Command(resume=...)` 与 `thread_id` 断点，但**重放同一个 `resume` 命令本身不自带业务幂等兜底**，必须在外部或提交节点另建幂等表 | 签名 `Proposal Token`（绑定 `tenant_id + principal_id + exp + nonce`）+ 唯一 `Idempotency-Key` 数据库唯一索引，天生防跨租户与并发重放 |
| **6. 可观测性与调试排错** | 图形化运行日志开箱即用，非研发运营人员也能直接查看调用链路 | 可直接回放任意 `checkpoint_id` 历史快照做 Time-Travel 调试，配合 LangSmith 可视化图执行轨迹 | 复用现成结构化日志、Prometheus 指标、Sentry 报错与不可变审计日志表（`AUDIT-APPEND-ONLY`），无外部 SaaS 隐私泄露风险 |

---

## 3. 生产架构选型决策指南（何时选谁？）

1. **什么时候直接选 Dify？**
   - 运营知识库问答 MVP、非研发团队快速试错 Prompt、内部周报总结等**不触及核心资金库写操作、允许分钟级调整、需要可视化拖拉拽交付**的边缘场景。
2. **什么时候必须选 LangGraph？**
   - 长程运行（分钟级到天级异步等待）、多步复杂状态回溯（Time-Travel）、需要**多轮有环自主规划与跨进程暂停恢复**（例如深度代码研究 Agent、长流程多方审批协同工作台），且外部工具调用本身已做好幂等封装的场景。
3. **什么时候坚决写自研轻量 Harness？**
   - **高合规核心业务写操作与资金/权限边界**（如 AI 代付护栏、分销层级修改、多租户 SaaS 运营 Copilot）：
     - 凡涉及账本金额、多租户防越权、RBAC 工具动态裁剪的场景，**框架的抽象反而会成为安全隔离与事务一致性的障碍**。此时用一个 200 行左右的确定性状态机 + `Zod/Pydantic` 契约 + 签名提案确认 + 单事务行锁，才是最稳健、零黑盒税的生产解法。
