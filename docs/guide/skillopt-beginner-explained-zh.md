# 用会议待办 Demo 理解 SkillOpt

## Skill 是什么

在这个 Demo 中，Skill 是一份 Markdown 规则文档。Target 模型每次处理会议记录时，系统把“当前 Skill + 编号会议句子 + JSON 输出约束”一起发送给模型。

Skill 不是模型权重，也不是写死在 Python 里的分类器。它可以阅读、比较、保存为 v0、v1、v2，并追溯每次修改来源。

## SkillOpt 优化的是什么

SkillOpt 优化的是 Skill 文档本身：

```text
会议数据 → Target 按 v0 选择句子 → 与标准答案评分
        → Reflect 分析失败 → Aggregate 合并意见
        → Select 选择有限编辑 → Update 生成候选 Skill
        → 候选跑验证集 → Gate 采纳或拒绝
```

它不会在 Demo 中微调 `deepseek-v4-flash` 的参数。

## 为什么答案不能给 Target

Target 如果看到 `gold_lines`，只需照抄答案，指标就没有意义。因此 Target 只看到会议记录和 Skill。

标准答案、每句语义角色和判定依据只在 Reflect 阶段提供给 Optimizer，用于解释“为什么刚才错了”。测试会自动检查隐藏答案没有进入 Target 提示词。

## 五个关键阶段

### Rollout

让 Target 用当前 Skill 处理固定样例，保存原始输出、解析结果、正确率、错误原因、耗时与 Token。

### Reflect

从失败轨迹归纳通用缺陷。例如：当前 Skill 把“可以优化”当成承诺，没有区分建议语气与明确指派。

### Aggregate / Select / Update

多批 Reflect 可能产生重复或冲突意见。Aggregate 合并意见，Select 在编辑预算内挑选最有价值的修改，Update 应用到 Skill 并生成真实 diff。

### Gate

候选 Skill 必须重新跑固定验证集。Gate 依据真实分数决定是否进入正式版本历史。拒绝候选是正常结果。

### Final Test

训练失败用于优化，验证集用于 Gate，测试集只在最后使用。这样可以避免把“记住训练样例”误认为规则真正变好。

## 会议场景中的难点

真正待办通常同时具备：未完成、未来承诺、可执行动作和可追责负责人。期限有帮助但不是必要条件。

以下内容通常不应选择：

- 已完成历史；
- 单纯正在进行的状态；
- 建议、可能性和条件句；
- 尚未得到确认的问题；
- 被取消或被新安排替代的任务；
- 没有执行人的纯会议决定；
- 背景、感谢和“收到”。

但“李工：我明天提交报告”应选择，因为说话人就是负责人；“会议决定延期，张敏今天更新排期”也应选择，因为同一句里存在具体执行承诺。

## 如何判断优化是否有效

不要只看 F1。完整证据应该包括：

1. v0 在同一会议上的误选或漏选；
2. Reflect 对错误的通用诊断；
3. v0 到候选 Skill 的实际 diff；
4. 候选在同一验证样例上的变化；
5. Gate 的真实结论；
6. 独立测试集上的 v0 与 Best 对比。

零基础操作步骤见[会议待办 Demo 使用手册](meeting-actions-skillopt-demo-user-manual.md)。
