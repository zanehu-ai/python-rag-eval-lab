# [LOCK-ORDER-03] 统一客户根锁顺序与 SAVEPOINT 事务保护

## 并发死锁隐患与统一锁序原则
在充值入账、修改收件地址与并发运单扣款同时到达数据库时，若不同链路按不同表顺序加行锁，极易触发 PostgreSQL 死锁（Deadlock `40P01`）。为此平台强制执行 **`LOCK-ORDER-03`** 固定锁序协议：
1. 第一步必须调用 `lock_customer(tenant_id, customer_id)`（或对客户主表行执行 `SELECT ... FOR UPDATE`）获取客户级根锁；
2. 第二步再按固定字典序获取钱包账户行锁 `wallet_account ... FOR UPDATE` 或包裹/账单行锁；
3. 第三步才允许校验或扣减余额。

## SAVEPOINT 局部回滚机制
在复杂业务事务内部调用 `post_wallet_entry` 记账时，入口处显式建立 **`SAVEPOINT cargo_wallet_post`**。若余额校验或 `CHECK(balance_minor >= 0)` 违反导致记账失败，仅回滚至该 `SAVEPOINT`，使外层事务能够安全记录一条 `fallback` 降级日志并返回友好的收银台指引，而不污染整条外层事务状态。
