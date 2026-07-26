from __future__ import annotations

import html
import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr

from .model_runtime import REPO_ROOT, sanitize_error
from .report import highlighted_sentences, load_json
from .service import MeetingActionService
from .state import ActionStatus, Stage


SERVICE = MeetingActionService()
PROCESSES: dict[str, subprocess.Popen] = {}

DEFAULT_MEETING = """主持人：今天讨论新版客户门户的上线准备和遗留事项。
新版门户还需要补齐异常提示，目前用户体验不够完整。
上周已经完成支付接口联调，测试记录也已归档。
测试组正在整理回归结果，目前完成了百分之七十。
大家建议运营组在上线前准备一份用户引导说明。
如果供应商今晚确认窗口，李工明早可以提交发布申请。
原定王强在周五前整理旧接口文档，但因方案调整，此项不再执行。
是否请安全组明天完成生产权限复核？
陈晨：我会在今天下班前核对高风险客户名单并发到项目群。
会议决定暂缓启用新的搜索推荐模块。
请张敏会后联系供应商，确认最终证书更新时间和联系人。
客服组下周二前发布新版常见问题页面。
运维组后续可能需要再安排一次回滚演练。
主持人：收到，以上讨论我会记录到会议纪要。"""


def _tail(path: Path, max_chars: int = 12000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[-max_chars:]


def _metric_rows(state, *, compact: bool) -> list[list[Any]]:
    rows: list[list[Any]] = []
    splits = ("val", "test") if compact else ("train", "val", "test")
    for version, split_map in state.metrics.items():
        status = split_map.get(
            "status", "已采纳" if version in state.accepted_versions else "候选"
        )
        for split in splits:
            summary = split_map.get(split)
            if not summary:
                continue
            rows.append(
                [
                    version,
                    status,
                    split,
                    round(float(summary.get("precision", 0)), 3),
                    round(float(summary.get("recall", 0)), 3),
                    round(float(summary.get("f1", 0)), 3),
                    round(float(summary.get("exact_match", 0)), 3),
                    round(float(summary.get("json_valid_rate", 0)), 3),
                ]
            )
    return rows


def _reflect_content(run_dir: Path, round_number: int) -> tuple[str, str]:
    reflect_dir = run_dir / "rounds" / f"round_{round_number:03d}" / "reflect"
    patches = load_json(reflect_dir / "raw_patches.json", []) or []
    sources = load_json(reflect_dir / "edit_sources.json", {}) or {}
    conclusions: list[str] = []
    for index, row in enumerate(patches, start=1):
        if not isinstance(row, dict):
            continue
        patch = row.get("patch", {}) or {}
        reasoning = str(patch.get("reasoning", "")).strip()
        edits = patch.get("edits", []) or []
        conclusions.append(f"### 反思 {index}\n\n{reasoning or '模型未给出文字说明。'}")
        if edits:
            conclusions.extend(
                f"- `{edit.get('op', '')}`：{edit.get('content') or edit.get('target', '')}"
                for edit in edits
                if isinstance(edit, dict)
            )
    source_lines = [
        f"- `{name}` ← {', '.join(map(str, item_ids)) or '无记录'}"
        for name, item_ids in sources.items()
    ]
    return (
        "\n\n".join(conclusions) or "尚未运行 SkillOpt 优化。",
        "\n".join(source_lines) or "尚无编辑来源。",
    )


def _example_pair(run_dir: Path, state) -> tuple[str, str]:
    round_dir = run_dir / "rounds" / f"round_{state.round:03d}"
    baseline = load_json(round_dir / "baseline_val" / "results.json", []) or []
    candidate = load_json(round_dir / "candidate_val" / "results.json", []) or []
    base_row = next((row for row in baseline if not row.get("hard")), None)
    if base_row is None and baseline:
        base_row = baseline[0]
    candidate_row = next(
        (row for row in candidate if row.get("id") == (base_row or {}).get("id")), None
    )
    if candidate_row is None and candidate:
        candidate_row = candidate[0]
    return (
        highlighted_sentences(base_row) if base_row else "尚无 v0 验证案例。",
        highlighted_sentences(candidate_row) if candidate_row else "完成 Gate 后显示候选结果。",
    )


def _progress(stage: str) -> str:
    order = [
        Stage.INIT.value,
        Stage.BASELINE_DONE.value,
        Stage.CANDIDATE_READY.value,
        Stage.GATE_DONE.value,
        Stage.FINAL_TEST_DONE.value,
    ]
    current = order.index(stage) if stage in order else 0
    labels = ["运行 v0", "SkillOpt 优化", "候选验证与 Gate", "最终对比"]
    cells: list[str] = []
    for index, label in enumerate(labels, start=1):
        done = current > index - 1
        active = current == index - 1 and stage != Stage.FINAL_TEST_DONE.value
        css_class = "done" if done else ("active" if active else "pending")
        mark = "✓" if done else str(index)
        cells.append(
            f'<div class="step {css_class}"><span>{mark}</span><b>{html.escape(label)}</b></div>'
        )
    return '<div class="steps">' + "".join(cells) + "</div>"


def _empty_refresh():
    hidden = gr.update(visible=False)
    return (
        "",
        _progress(Stage.INIT.value),
        "新建实验后，从运行 v0 开始。",
        [],
        "",
        "",
        "",
        "尚未运行 SkillOpt 优化。",
        "尚无编辑来源。",
        "尚未执行 Gate。",
        "尚无 v0 验证案例。",
        "完成 Gate 后显示候选结果。",
        "尚未加载实验。",
        [],
        "",
        hidden,
        hidden,
        hidden,
        hidden,
        hidden,
        hidden,
    )


def refresh(run_id: str):
    if not run_id:
        latest = SERVICE.load_latest_run()
        if not latest:
            return _empty_refresh()
        run_id = latest.run_id
    try:
        state = SERVICE.load_state(run_id)
        run_dir = SERVICE.store.run_dir(run_id)
        preflight = load_json(SERVICE.store.output_root / "preflight.json", {}) or {}
        connection = "可调用" if preflight.get("model_callable") else "未预检或不可调用"
        model_name = str(SERVICE.config.get("model", {}).get("target", "未配置"))
        reasoning = str(SERVICE.config.get("model", {}).get("reasoning_effort", "默认"))
        sizes = (
            f"{len(SERVICE.loader.train_items)} / {len(SERVICE.loader.val_items)} / "
            f"{len(SERVICE.loader.test_items)}"
        )
        target_workers = int(SERVICE.demo_cfg.get("target_workers", 1))
        optimizer_workers = int(SERVICE.demo_cfg.get("analyst_workers", 1))
        idle = state.action_status not in {
            ActionStatus.RUNNING.value,
            ActionStatus.CANCEL_REQUESTED.value,
        }
        action_text = {
            Stage.INIT.value: "第一步：让原始 Skill v0 跑训练集和验证集，建立真实基线。",
            Stage.BASELINE_DONE.value: "第二步：让 SkillOpt 阅读失败轨迹并生成候选 Skill。",
            Stage.CANDIDATE_READY.value: "第三步：用候选 Skill 跑同一验证集，并由 Gate 决定是否采纳。",
            Stage.GATE_DONE.value: "第四步：在从未参与优化的测试集上比较 v0 与最佳版本。",
            Stage.FINAL_TEST_DONE.value: "本轮实验完成。可查看效果、Skill 改动和自定义会议体验。",
        }.get(state.stage, "查看技术信息了解当前状态。")
        if not idle:
            action_text = f"正在执行 `{state.active_action}`，页面会自动刷新，请稍候。"

        current_skill = SERVICE._read_skill(run_id, state.current_version)
        round_dir = SERVICE._round_dir(run_id, state.round)
        candidate_path = round_dir / "candidate_skill.md"
        candidate_skill = (
            candidate_path.read_text(encoding="utf-8") if candidate_path.exists() else ""
        )
        diff_path = round_dir / "candidate.diff"
        diff = diff_path.read_text(encoding="utf-8") if diff_path.exists() else ""
        reflect_md, edit_sources = _reflect_content(run_dir, state.round)
        gate = state.gate_result.get("reason", "尚未执行 Gate。") if state.gate_result else "尚未执行 Gate。"
        left, right = _example_pair(run_dir, state)
        tech = (
            f"**Run ID**：`{run_id}`  \n"
            f"**模型**：`{model_name}`；思考强度：`{reasoning}`；连接：{connection}  \n"
            f"**数据量（train / val / test）**：{sizes}  \n"
            f"**并发**：Target {target_workers}；Optimizer {optimizer_workers}；阶段并行 "
            f"{'开启' if SERVICE.parallel_stage_rollouts else '关闭'}  \n"
            f"**状态**：`{state.stage}` / `{state.action_status}`；轮次 {state.round}/{state.max_rounds}  \n"
            f"**当前 / Best**：`{state.current_version}` / `{state.best_version}`；"
            f"调用 {state.usage.get('calls', 0)} 次；Token {state.usage.get('total_tokens', 0)}；"
            f"累计动作耗时 {float(state.timing.get('total_action_seconds', 0.0)):.1f}s"
        )
        return (
            run_id,
            _progress(state.stage),
            action_text,
            _metric_rows(state, compact=True),
            current_skill,
            candidate_skill,
            diff,
            reflect_md,
            edit_sources,
            gate,
            left,
            right,
            tech,
            _metric_rows(state, compact=False),
            _tail(run_dir / "run.log"),
            gr.update(visible=state.stage == Stage.INIT.value, interactive=idle),
            gr.update(visible=state.stage == Stage.BASELINE_DONE.value, interactive=idle),
            gr.update(visible=state.stage == Stage.CANDIDATE_READY.value, interactive=idle),
            gr.update(visible=state.stage == Stage.GATE_DONE.value, interactive=idle),
            gr.update(
                visible=state.stage == Stage.GATE_DONE.value and state.round < state.max_rounds,
                interactive=idle,
            ),
            gr.update(visible=not idle, interactive=not idle),
        )
    except Exception as exc:  # noqa: BLE001
        safe = sanitize_error(exc)
        empty = list(_empty_refresh())
        empty[0] = run_id
        empty[2] = f"错误：{safe['message']}"
        return tuple(empty)


def new_run():
    return refresh(SERVICE.create_run().run_id)


def load_latest():
    state = SERVICE.load_latest_run()
    return refresh(state.run_id if state else "")


def _history_choices() -> list[tuple[str, str]]:
    stage_labels = {
        Stage.INIT.value: "未开始",
        Stage.BASELINE_DONE.value: "v0 已完成",
        Stage.CANDIDATE_READY.value: "候选已生成",
        Stage.GATE_DONE.value: "Gate 已完成",
        Stage.FINAL_TEST_DONE.value: "实验已完成",
    }
    choices: list[tuple[str, str]] = []
    for state in SERVICE.list_runs():
        try:
            updated = datetime.fromisoformat(state.updated_at).strftime("%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            updated = "时间未知"
        status = stage_labels.get(state.stage, state.stage)
        if state.action_status in {
            ActionStatus.RUNNING.value,
            ActionStatus.CANCEL_REQUESTED.value,
        }:
            status = "运行中"
        label = (
            f"{updated} · {status} · 第 {state.round}/{state.max_rounds} 轮 · "
            f"Best {state.best_version} · {state.run_id}"
        )
        choices.append((label, state.run_id))
    return choices


def refresh_history(run_id: str):
    choices = _history_choices()
    values = {value for _, value in choices}
    selected = run_id if run_id in values else (choices[0][1] if choices else None)
    return gr.update(choices=choices, value=selected)


def load_selected(run_id: str):
    return refresh(run_id)


def do_preflight() -> str:
    result = SERVICE.preflight()
    if result.get("model_callable"):
        return "连接正常：当前 API 与 deepseek-v4-flash 可真实调用。"
    return f"预检失败：{result.get('error_type') or 'unknown'}"


def start_action(run_id: str, action: str):
    if not run_id:
        run_id = SERVICE.create_run().run_id
    state = SERVICE.load_state(run_id)
    if state.action_status in {ActionStatus.RUNNING.value, ActionStatus.CANCEL_REQUESTED.value}:
        return run_id, "已有任务正在运行。"
    log_path = SERVICE.store.run_dir(run_id) / "run.log"
    log_file = open(log_path, "a", encoding="utf-8", buffering=1)
    kwargs: dict[str, Any] = {
        "cwd": str(REPO_ROOT),
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
        "text": True,
        "env": {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(
        [sys.executable, "-m", "demos.meeting_actions.worker", "--run-id", run_id, "--action", action],
        **kwargs,
    )
    log_file.close()
    PROCESSES[run_id] = proc
    return run_id, "任务已启动，页面将自动刷新。"


def _matches_worker_command(command_line: str, run_id: str) -> bool:
    command_line = str(command_line)
    module_pattern = re.compile(
        r"(?:^|\s)-m\s+demos\.meeting_actions\.worker(?:\s|$)"
    )
    if not module_pattern.search(command_line):
        return False
    run_pattern = re.compile(
        rf"--run-id(?:=|\s+)[\"']?{re.escape(run_id)}[\"']?(?:\s|$)"
    )
    return bool(run_pattern.search(command_line))


def _worker_process_matches(pid: int, run_id: str) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        query = (
            "$p = Get-CimInstance Win32_Process -Filter \"ProcessId = "
            f"{int(pid)}\" -ErrorAction SilentlyContinue; "
            "if ($p) { $p.CommandLine }"
        )
        completed = subprocess.run(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-Command", query],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return completed.returncode == 0 and _matches_worker_command(
            completed.stdout, run_id
        )
    try:
        command_line = (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(
            b"\x00", b" "
        ).decode("utf-8", errors="replace")
    except OSError:
        return False
    return _matches_worker_command(command_line, run_id)


def _mark_worker_interrupted(run_id: str) -> None:
    state = SERVICE.store.load(run_id, recover=False)
    state.action_status = ActionStatus.FAILED.value
    state.active_action = None
    state.worker_pid = None
    state.last_error = {
        "type": "interrupted",
        "message": "记录的 Worker 身份无法确认，未终止任何外部进程",
    }
    SERVICE.store.save(state)
    (SERVICE.store.run_dir(run_id) / ".action.lock").unlink(missing_ok=True)


def stop_action(run_id: str) -> str:
    if not run_id:
        return "没有可停止的实验。"
    state = SERVICE.cancel(run_id)
    proc = PROCESSES.get(run_id)
    if proc and proc.poll() is None:
        proc.terminate()
    elif state.worker_pid:
        if not _worker_process_matches(int(state.worker_pid), run_id):
            _mark_worker_interrupted(run_id)
            return "未终止任何进程：记录的 Worker 身份无法确认，实验已标记为中断。"
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(state.worker_pid), "/T", "/F"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
            else:
                os.kill(state.worker_pid, signal.SIGTERM)
        except OSError:
            pass
    return "已请求停止；正在进行的 HTTP 调用会在返回或超时后结束。"


def custom_compare(run_id: str, sentences: str):
    try:
        result = SERVICE.custom_compare(run_id, sentences)
        return (
            highlighted_sentences(result["v0"], has_gold=False),
            highlighted_sentences(result["best"], has_gold=False),
            json.dumps(
                {
                    "v0": result["v0"].get("predicted_lines", []),
                    result["best_version"]: result["best"].get("predicted_lines", []),
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
    except Exception as exc:  # noqa: BLE001
        safe = sanitize_error(exc)
        return "", "", f"错误：{safe['message']}"


CSS = """
* { font-family: Inter, "Microsoft YaHei", "Segoe UI", Arial, sans-serif; }
.gradio-container { max-width: 1120px !important; background: #f7f8fa; }
.app-title h1 { font-size: 26px; margin-bottom: 4px; color: #111827; }
.app-title p { color: #4b5563; margin-top: 0; }
.panel { background: #fff; border: 1px solid #dfe3e8; border-radius: 6px; padding: 18px; }
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 12px 0; }
.step { display: flex; align-items: center; gap: 8px; padding: 10px; border: 1px solid #dfe3e8; background: #fff; color: #6b7280; }
.step span { display: inline-flex; width: 24px; height: 24px; align-items: center; justify-content: center; border: 1px solid #9ca3af; border-radius: 50%; font-size: 13px; }
.step.active { border-color: #2563eb; color: #1d4ed8; }
.step.active span { border-color: #2563eb; }
.step.done { color: #166534; background: #f0fdf4; }
.step.done span { border-color: #16a34a; }
button.primary { background: #2563eb !important; border-color: #2563eb !important; }
.legend { color: #4b5563; font-size: 13px; }
@media (max-width: 760px) { .steps { grid-template-columns: 1fr 1fr; } }
"""


def build_app() -> gr.Blocks:
    initial_history = _history_choices()
    with gr.Blocks(title="SkillOpt 会议待办筛选 Demo") as app:
        gr.Markdown(
            "# SkillOpt 会议纪要真实待办筛选\n"
            "同一批会议记录先由原 Skill v0 处理，再让 SkillOpt 从失败中优化规则，最后用固定验证集 Gate 和独立测试集检验。",
            elem_classes="app-title",
        )
        with gr.Row():
            preflight_btn = gr.Button("连接预检")
            new_btn = gr.Button("新建实验")
            history = gr.Dropdown(
                label="实验历史",
                choices=initial_history,
                value=initial_history[0][1] if initial_history else None,
                interactive=True,
                scale=4,
            )
            load_btn = gr.Button("加载所选实验")
            stop_btn = gr.Button("停止运行", variant="stop", visible=False)
        action_note = gr.Markdown("")
        run_id = gr.Textbox(label="Run ID", interactive=False, visible=False)

        progress = gr.HTML(_progress(Stage.INIT.value))
        action_summary = gr.Markdown("新建实验后，从运行 v0 开始。", elem_classes="panel")
        baseline_btn = gr.Button("1. 运行原始 Skill v0", variant="primary", visible=False)
        optimize_btn = gr.Button("2. 使用 SkillOpt 优化并生成候选 Skill", variant="primary", visible=False)
        gate_btn = gr.Button("3. 运行候选 Skill 并执行 Gate", variant="primary", visible=False)
        final_btn = gr.Button("4. 运行独立测试集并完成对比", variant="primary", visible=False)

        gr.Markdown("## 一、效果对比")
        compact_metrics = gr.Dataframe(
            headers=["版本", "状态", "数据集", "Precision", "Recall", "F1", "Exact", "JSON Valid"],
            datatype=["str", "str", "str", "number", "number", "number", "number", "number"],
            interactive=False,
            label="验证集 / 测试集结果",
        )
        gr.Markdown(
            '<span class="legend">绿色：选对；红色：误选；黄色：漏选；灰色：无关。</span>'
        )
        with gr.Row():
            example_v0 = gr.HTML(label="同一会议 · v0")
            example_candidate = gr.HTML(label="同一会议 · 候选 / Best")
        gate_result = gr.Markdown("尚未执行 Gate。", elem_classes="panel")

        gr.Markdown("## 二、SkillOpt 做了什么")
        with gr.Tabs():
            with gr.Tab("Skill 对比"):
                with gr.Row():
                    current_skill = gr.Code(label="当前正式 Skill", language="markdown")
                    candidate_skill = gr.Code(label="候选 Skill", language="markdown")
                diff = gr.Code(label="真实修改 Diff", language=None)
            with gr.Tab("Reflect 结论"):
                reflect_md = gr.Markdown("尚未运行 SkillOpt 优化。")
            with gr.Tab("编辑来源"):
                edit_sources = gr.Markdown("尚无编辑来源。")

        gr.Markdown("## 三、输入自己的会议记录")
        gr.Markdown(
            "默认样例故意混入背景问题、进行中状态、建议、条件、取消项、提问和可能性。"
        )
        custom_input = gr.Textbox(
            label="复杂边界会议（每行一句）",
            lines=14,
            value=DEFAULT_MEETING,
        )
        custom_btn = gr.Button("用 v0 与 Best 真实比较")
        with gr.Row():
            custom_v0 = gr.HTML(label="v0 选中的句子")
            custom_best = gr.HTML(label="Best 选中的句子")
        custom_json = gr.Code(label="选中行号", language="json")

        with gr.Accordion("更多操作与技术信息", open=False):
            continue_btn = gr.Button("继续第二轮优化", visible=False)
            technical_status = gr.Markdown("尚未加载实验。")
            full_metrics = gr.Dataframe(
                headers=["版本", "状态", "数据集", "Precision", "Recall", "F1", "Exact", "JSON Valid"],
                datatype=["str", "str", "str", "number", "number", "number", "number", "number"],
                interactive=False,
                label="全部指标",
            )
            log = gr.Textbox(label="实时日志", lines=10, interactive=False)

        outputs = [
            run_id,
            progress,
            action_summary,
            compact_metrics,
            current_skill,
            candidate_skill,
            diff,
            reflect_md,
            edit_sources,
            gate_result,
            example_v0,
            example_candidate,
            technical_status,
            full_metrics,
            log,
            baseline_btn,
            optimize_btn,
            gate_btn,
            final_btn,
            continue_btn,
            stop_btn,
        ]
        new_btn.click(new_run, outputs=outputs).then(
            refresh_history, inputs=run_id, outputs=history
        )
        load_btn.click(load_selected, inputs=history, outputs=outputs).then(
            refresh_history, inputs=run_id, outputs=history
        )
        preflight_btn.click(do_preflight, outputs=action_note)
        baseline_btn.click(lambda rid: start_action(rid, "baseline"), inputs=run_id, outputs=[run_id, action_note])
        optimize_btn.click(lambda rid: start_action(rid, "optimize"), inputs=run_id, outputs=[run_id, action_note])
        gate_btn.click(lambda rid: start_action(rid, "gate"), inputs=run_id, outputs=[run_id, action_note])
        final_btn.click(lambda rid: start_action(rid, "final-test"), inputs=run_id, outputs=[run_id, action_note])
        continue_btn.click(lambda rid: start_action(rid, "continue"), inputs=run_id, outputs=[run_id, action_note])
        stop_btn.click(stop_action, inputs=run_id, outputs=action_note)
        custom_btn.click(custom_compare, inputs=[run_id, custom_input], outputs=[custom_v0, custom_best, custom_json])
        timer = gr.Timer(1.5)
        timer.tick(refresh, inputs=run_id, outputs=outputs)
        app.load(load_latest, outputs=outputs).then(
            refresh_history, inputs=run_id, outputs=history
        )
    return app


def main() -> None:
    build_app().queue(default_concurrency_limit=8).launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=False,
        css=CSS,
    )


if __name__ == "__main__":
    main()
