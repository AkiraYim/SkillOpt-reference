# 独立真实 SkillOpt 工单路由 Demo

本 Demo 独立于需求设计 Agent 与排障 Agent，只使用仓库内置的 48 条无敏感中文模拟工单，演示 SkillOpt 的真实 Rollout、Reflect、Aggregate、Select、Update、Gate 流程。

## 数据与运行边界

- 六个路由类别：登录账号、账单扣费、退款、订单配送、权限安全、产品功能。
- 固定拆分：训练集 24 条、验证集 12 条、测试集 12 条。每个类别分别为 4 / 2 / 2 条。
- Target 只看到工单、候选类别和当前 Skill；正确路由仅在反思阶段作为隐藏参考传给 Optimizer。
- 默认一轮：1 epoch、编辑上限 3、Target 并发 2、关闭 Slow Update 和 Meta Skill。
- Target 和 Optimizer 均为 `deepseek-v4-flash`。所有请求均为真实模型调用；Gate 可能合理地拒绝候选 Skill。

## 安装与本地配置

在仓库根目录安装项目依赖后，复制 `.env.example` 为 `.env`，并只在 `.env` 填入新的密钥：

```powershell
pip install -e ".[webui,dev]"
```

```powershell
Copy-Item .env.example .env
```

`.env` 至少需要以下字段，其中基地址必须是服务提供的完整 OpenAI-compatible `/v1` 路径：

```dotenv
AZURE_OPENAI_ENDPOINT=http://<host>:<port>/v1
AZURE_OPENAI_API_KEY=<new-api-key>
```

`.env` 已被忽略版本控制。不要把密钥写入 YAML、命令行历史、日志或报告。

## 预检与命令行复现

预检会发起一次极小的真实模型调用，只输出脱敏的连接结果：

```powershell
python scripts/preflight_ticket_routing.py
```

预检通过后运行一轮：

```powershell
python scripts/run_ticket_routing_demo.py
```

或者直接调用 Trainer：

```powershell
python scripts/train.py --config configs/ticket_routing/default.yaml
```

默认输出目录为 `outputs/ticket_routing_demo`。如需保留多轮记录，请用覆盖项指定一个新的目录：

```powershell
python scripts/train.py --config configs/ticket_routing/default.yaml --cfg-options env.out_root=outputs/ticket_routing_runs/manual_001
```

## WebUI

```powershell
python -m skillopt_webui.app
```

在浏览器打开 WebUI 的“工单路由实验”页：先点击“连接预检”，再点击“运行一轮真实优化”。页面会显示训练日志、版本评分、Gate 原因、失败工单、Skill Markdown 与编辑摘要。

页面底部可以输入一条模拟工单；它会分别调用 v0 和所选 Skill 版本并并列返回真实模型输出。

## 结果目录

- `skills/skill_v*.md`：初始与后续 Skill 版本。
- `history.json`：每一步的评分、编辑数量和 Gate 决策。
- `steps/step_*/candidate_skill.md`：该步候选 Skill。
- `steps/step_*/selection_eval/predictions/*/result.json`：验证集原始回复、解析路由、期望路由、耗时和错误。
- `steps/step_*/edit_apply_report.json`：被应用或跳过的编辑摘要。

原始 Target 回复会保存在运行目录，便于复盘；其中不写入 API 密钥、完整请求头或环境变量。

## 常见问题

- **提示缺少连接配置**：确认 `.env` 位于仓库根目录，且变量名为 `AZURE_OPENAI_ENDPOINT`、`AZURE_OPENAI_API_KEY`。
- **预检提示基地址格式错误**：基地址必须以 `/v1` 结尾，例如 `http://<host>:<port>/v1`。
- **预检或训练中断**：通常是额度、网络、模型名或服务端限流。已生成的轨迹与 Skill 文件会保留；修复连接后使用新的输出目录重跑。
- **候选被 Gate 拒绝**：这是正常真实结果，表示验证集没有支持该候选优于当前 Skill；请查看失败工单与编辑摘要，而不要把它视为演示失败。
