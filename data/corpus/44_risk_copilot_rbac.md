# [RISK-RBAC-09] 运营 Copilot RBAC 动态工具集裁剪与只读隔离

## 按角色动态裁剪可用工具（Dynamic Tool Pruning）
不同运营岗位的控制台会话在初始化 Copilot 上下文时，网关依据登录用户的 `actor.actions` 权限矩阵动态构建注入大模型的工具声明列表：
- 普通客服专员仅获得 `query_parcel`、`query_kb`、`suggest_handoff` 等 **只读工具**；
- 仅同时拥有高级管理员标旗 `isAdmin = true` 与对应写权限的运营主管，才会在上下文中看到发起 Tier 2 变更提案的工具定义。

## 越权提示词注入防御
即使攻击者通过工单备注或聊天内容构造 Prompt Injection 诱导模型调用高危写工具，由于未授权角色的模型会话上下文中根本未下发该工具 schema，且服务端执行网关还会复查 `Proposal Token` 签名与登录态角色权限，实现双层零信任拦截。
