# [RISK-AUDIT-06] 不可变审计日志触发器与强制记录字段（AUDIT-APPEND-ONLY）

## 只增不改合规要求
为满足三级等保与跨境资金审计监管，所有涉及资金账本、AI 决策放行/降级、人工审批、权限变更的记录表（如 `audit_logs`、`mandate_decision_audit`）必须满足 **`AUDIT-APPEND-ONLY`** 不可变规范：
- 数据库层挂载禁止 `UPDATE` 与 `DELETE` 的触发器，并且应用运行时数据库角色（`app_runtime_role`）只授予 `SELECT, INSERT` 权限，物理剥夺 `UPDATE/DELETE/TRUNCATE` 权限。

## 强制审计九要素字段
每条审计日志必须落库以下结构化字段（严禁落盘明文密码、Secret、Cookie 或完整身份证号）：
`event_id`、`tenant_id`、`actor_principal_id`、`action_type`、`resource_id`、`idempotency_key`、`request_sha256`、`decision_code`、`created_at_utc`。
