# [LEDGER-NOFLOAT-01] 零浮点微单位账本规范（numeric(20,0) / BigInt）

## 禁止浮点数财务建模红线
跨境多币种资金账本（Wallet Ledger）严禁在数据库字段、API 载荷或中间结算逻辑中使用 `FLOAT`、`DOUBLE`、`IEEE-754 number` 进行金额计算，以彻底消除二进制舍入误差（如 `0.1 + 0.2 != 0.3`）导致的对账平账漂移。

## 微单位整数标准（Minor Units）
所有货币余额与流水明细统一存储为最小计价单位的精确整数：
- 数据库层采用 PostgreSQL **`numeric(20,0)`** 与约束 **`CHECK (balance_minor >= 0)`**；
- Node/TypeScript 服务端采用 `BigInt` 或十进制整数字符串传输，Python 对账脚本采用 `int` 与 `decimal.Decimal`（四舍五入策略严格显式指定 `ROUND_HALF_UP`）；
- 例如：`100.50 CNY` 记为 `10050`（分），`580.00 RUB` 记为 `58000`（戈比 / kopeks），`1000 JPY` 因无小数位直接记为 `1000`。

## 不可变追加审计约束
账本流水表仅允许 `INSERT`，数据库层挂载 `BEFORE UPDATE OR DELETE` 触发器强制拦截篡改，任何错账冲正必须通过追加反向红冲（Reversal Entry）完成。
