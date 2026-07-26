# 会议纪要真实待办筛选 Demo

这是一个独立、真实调用模型的 SkillOpt 演示。它不依赖需求分析 Agent 或排障 Agent，任务只有一个：从会议记录中筛出“会后仍需执行的真实待办”。

## 为什么选择这个场景

会议文本人人都能看懂，但仅靠关键词很容易出错：

- “已经完成”有动作词，但不是待办；
- “正在测试”是进度，不一定是新的后续承诺；
- “可以优化”“如果有时间”只是建议或条件；
- “是否让张三处理”是提问，未必已经决定；
- “原定由张三处理，现取消”必须排除；
- “我明天提交报告”没有显式姓名，但说话人就是负责人；
- 一句话可能同时包含会议决定和具体执行任务。

因此 v0 可以做出一部分正确判断，却会留下足够真实的失败轨迹供 SkillOpt 优化。

## 真实流程

1. `v0` 在 16 条训练样例和 8 条验证样例上真实调用 Target 模型。
2. SkillOpt `Reflect` 读取失败轨迹和隐藏标准答案，归纳通用错误。
3. `Aggregate → Select → Update` 合并、筛选并应用最多 3 个 Skill 编辑，生成候选版本。
4. 候选 Skill 在同一验证集上重新运行，`Gate` 根据真实 F1 决定采纳或拒绝。
5. `v0` 与 Best Skill 在 8 条从未参与优化的测试样例上比较。

Target 提示中不含 `gold_lines`、判定依据或答案；这些信息只在 Reflect 阶段提供给 Optimizer。

## 数据与配置

- 固定数据：16 train / 8 val / 8 test，共 32 条；每条 8 句。
- 模型：Target 与 Optimizer 均为 `deepseek-v4-flash`。
- 思考强度：`low`。
- 并发：Target 16，Optimizer 4，并开启可并行阶段。
- 输出目录：`outputs/meeting_actions_demo/<run_id>/`。
- 配置文件：`demos/meeting_actions/config.yaml`。

凭据只从本地 `.env` 读取，不写入数据、状态、日志和报告。

## 启动

双击仓库根目录的 `start-demo.bat`。关闭时双击 `stop-demo.bat`。

命令行方式：

```powershell
cd D:\Dev\Project\SkillOpt-reference
& "C:\Users\yimzh\AppData\Local\Programs\Python\Python312\python.exe" -m demos.meeting_actions.app
```

打开 `http://127.0.0.1:7860/`。

## 命令行复现

```powershell
$python = "C:\Users\yimzh\AppData\Local\Programs\Python\Python312\python.exe"
& $python -m demos.meeting_actions.cli preflight
& $python -m demos.meeting_actions.cli new
& $python -m demos.meeting_actions.cli baseline --run-id <RUN_ID>
& $python -m demos.meeting_actions.cli optimize --run-id <RUN_ID>
& $python -m demos.meeting_actions.cli gate --run-id <RUN_ID>
& $python -m demos.meeting_actions.cli final-test --run-id <RUN_ID>
```

## 结果证据

每次实验会保存：

- `skills/skill_v0000.md` 及后续版本；
- Target 原始回复、解析结果、标准答案、分数和耗时；
- Reflect patch、编辑来源、候选 Skill 和真实 diff；
- Gate 的采纳或拒绝理由；
- 最终测试报告与 Token/调用量统计。

候选不保证被采纳。验证集没有改善时，合理拒绝正是 Gate 的真实作用，而不是 Demo 失败。

## 测试

```powershell
$python = "C:\Users\yimzh\AppData\Local\Programs\Python\Python312\python.exe"
& $python -m pytest -q tests\meeting_actions
```

真实 API 预检测试默认跳过，需要显式设置 `SKILLOPT_RUN_REAL_API=1`。

详细的逐按钮说明见[零基础使用手册](meeting-actions-skillopt-demo-user-manual.md)。
