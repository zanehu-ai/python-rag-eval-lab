# [RISK-HITL-02] 运营 Copilot 签名提案令牌与 HITL 幂等执行规范

## 只读查询与写操作隔离原则
AI 运营助手（Copilot）在会话中仅拥有经 RBAC 动态裁剪后的 **只读检索工具集**，绝对不允许模型直接调用修改数据库状态的写接口。

## Proposal Token 签名提案与防重放流程
当管理员需要通过自然语言发起高敏业务变更（如分销等级晋升、限额下调）时：
1. 模型调用提案生成工具，服务端签发包含 `{ tenantId, principalId, action, payload, exp, nonce }` 的 HMAC-SHA256 签名 **`Proposal Token`**（默认有效期 **300 秒**）；
2. 前端向管理员弹窗展示结构化变更卡片，管理员人工点击“确认执行”后，请求必须携带唯一 **`Idempotency-Key`** 调用执行接口；
3. 服务端严格校验 Token 签名、`exp` 未过期、当前登录人 `tenantId + principalId` 与 Token 绑定完全一致、且管理员具备写权限，并在数据库同一事务中记录 `Idempotency-Key` 防止二次重放扣改。
