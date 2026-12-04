# [RISK-MT-01] 共享表多租户复合外键防越权规范（MT-FK-101）

## 共享表多租户物理模型
所有核心业务表（`customers`、`addresses`、`parcels`、`wallet_accounts`）采用 **共享数据库共享表 + `tenant_id` 分区键** 架构。所有 SQL 查询均需带 `tenant_id` 条件。

## 复合外键硬约束（MT-FK-101）
为了从数据库引擎底层彻底杜绝“应用层漏传或错拼租户 ID 导致跨租户关联越权”，规则 **`MT-FK-101`** 强制规定：
- 父表必须建立包含 `(tenant_id, id)` 的唯一约束 `UNIQUE (tenant_id, id)`；
- 子表引用父表时禁止只写单列外键 `REFERENCES customers(id)`，必须建立 **双列复合外键** `FOREIGN KEY (tenant_id, customer_id) REFERENCES customers(tenant_id, id)`；
- 当应用层试图把租户 A 的收货地址绑定到租户 B 的运单时，PostgreSQL 直接抛出 **`23503 foreign_key_violation`** 异常，拒绝提交。

## 私有化与多租户独立库差异
SaaS 共享表支持毫秒级新租户开通与统一迁移；若高合规政企客户要求物理隔离，则切换至独立实例私有化部署。
