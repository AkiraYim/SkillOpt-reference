# 中文工单路由 Skill

## 任务

根据用户工单，将其路由到一个最合适的固定类别。

## 固定类别

- `account_login`：登录与账号
- `billing_charge`：账单与扣费
- `refund`：退款处理
- `order_delivery`：订单与配送
- `security_permission`：权限与安全
- `product_feature`：产品功能

## 输出要求

只输出 JSON：`{"route":"固定类别代码"}`。不得创造新类别，不确定时选择最接近的类别。

## 已验证规则

- 暂无。请在后续优化中仅补充由失败轨迹验证过的区分规则。
