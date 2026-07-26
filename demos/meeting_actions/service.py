from __future__ import annotations

import difflib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from skillopt.evaluation.gate import evaluate_gate
from skillopt.gradient.aggregate import merge_patches
from skillopt.optimizer.clip import rank_and_select
from skillopt.optimizer.skill import apply_patch_with_report
from skillopt.utils.scoring import skill_hash

from .adapter import MeetingActionAdapter
from .dataloader import MeetingActionDataLoader
from .evaluation import summarize_results
from .model_runtime import (
    CONFIG_PATH,
    REPO_ROOT,
    configure_models,
    load_demo_config,
    preflight as run_preflight,
    sanitize_error,
    token_summary,
)
from .report import build_final_report, load_json, write_final_report
from .rollout import CancelledError
from .state import (
    ActionStatus,
    RunState,
    Stage,
    StateStore,
    atomic_write_json,
    atomic_write_text,
)


PACKAGE_DIR = Path(__file__).resolve().parent
SKILL_V0_PATH = PACKAGE_DIR / "skill_v0.md"


def _contains_fallback(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_fallback(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_fallback(item) for item in value)
    return "fallback" in str(value).lower()


class OfficialStageRuntime:
    """Thin facade over the official SkillOpt stage functions."""

    def reflect(
        self,
        adapter: MeetingActionAdapter,
        results: list[dict[str, Any]],
        skill_content: str,
        round_dir: Path,
        baseline_dir: Path,
        seed: int,
    ) -> list[dict | None]:
        return adapter.reflect(
            results,
            skill_content,
            str(round_dir / "reflect"),
            prediction_dir=str(baseline_dir / "predictions"),
            patches_dir=str(round_dir / "reflect" / "patches"),
            random_seed=seed,
            step_buffer_context="",
            meta_skill_context="",
        )

    def aggregate(
        self,
        skill_content: str,
        failure_patches: list[dict],
        success_patches: list[dict],
        *,
        merge_batch_size: int,
        workers: int,
    ) -> dict:
        return merge_patches(
            skill_content,
            failure_patches,
            success_patches,
            batch_size=merge_batch_size,
            verbose=True,
            workers=workers,
            update_mode="patch",
            meta_skill_context="",
        )

    def select(self, skill_content: str, merged_patch: dict, edit_budget: int) -> dict:
        return rank_and_select(
            skill_content,
            merged_patch,
            max_edits=edit_budget,
            update_mode="patch",
            meta_skill_context="",
        )

    def update(self, skill_content: str, ranked_patch: dict) -> tuple[str, list[dict]]:
        return apply_patch_with_report(skill_content, ranked_patch)

    def gate(
        self,
        *,
        candidate_skill: str,
        candidate_f1: float,
        current_skill: str,
        current_score: float,
        best_skill: str,
        best_score: float,
        global_step: int,
    ):
        return evaluate_gate(
            candidate_skill=candidate_skill,
            cand_hard=0.0,
            cand_soft=candidate_f1,
            current_skill=current_skill,
            current_score=current_score,
            best_skill=best_skill,
            best_score=best_score,
            best_step=max(global_step - 1, 0),
            global_step=global_step,
            metric="soft",
        )


class MeetingActionService:
    def __init__(
        self,
        *,
        config_path: str | Path = CONFIG_PATH,
        output_root: str | Path | None = None,
        chat_fn: Callable[..., tuple[str, dict[str, Any]]] | None = None,
        stage_runtime: Any | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config = load_demo_config(self.config_path)
        demo_cfg = self.config.get("demo", {})
        configured_root = Path(str(demo_cfg.get("output_root", "outputs/meeting_actions_demo")))
        root = Path(output_root) if output_root else (
            configured_root if configured_root.is_absolute() else REPO_ROOT / configured_root
        )
        self.store = StateStore(root)
        split_sizes = {
            "train": int(demo_cfg.get("train_size", 24)),
            "val": int(demo_cfg.get("val_size", 12)),
            "test": int(demo_cfg.get("test_size", 12)),
        }
        self.loader = MeetingActionDataLoader(
            seed=int(demo_cfg.get("seed", 42)),
            split_sizes=split_sizes,
        )
        target_workers = int(demo_cfg.get("target_workers", 1))
        if chat_fn is not None:
            target_workers = 1
        self.parallel_stage_rollouts = bool(
            demo_cfg.get("parallel_stage_rollouts", False)
        ) and chat_fn is None
        self.adapter = MeetingActionAdapter(
            dataloader=self.loader,
            analyst_workers=int(demo_cfg.get("analyst_workers", 1)),
            target_workers=target_workers,
            failure_only=bool(demo_cfg.get("failure_only", True)),
            minibatch_size=int(demo_cfg.get("reflect_minibatch_size", 6)),
            edit_budget=int(demo_cfg.get("edit_budget", 3)),
            timeout_seconds=int(demo_cfg.get("request_timeout_seconds", 60)),
            transient_retries=int(demo_cfg.get("target_transient_retries", 2)),
            retry_backoff_seconds=float(
                demo_cfg.get("target_retry_backoff_seconds", 1.0)
            ),
            consecutive_parse_failure_limit=int(
                demo_cfg.get("consecutive_parse_failure_limit", 3)
            ),
        )
        self.adapter.setup({
            "seed": int(demo_cfg.get("seed", 42)),
            "skill_update_mode": "patch",
            "train_size": split_sizes["train"],
            "val_size": split_sizes["val"],
            "test_size": split_sizes["test"],
        })
        self.chat_fn = chat_fn
        self.stage_runtime = stage_runtime or OfficialStageRuntime()

    @property
    def demo_cfg(self) -> dict[str, Any]:
        return self.config.get("demo", {})

    def _round_dir(self, run_id: str, round_number: int) -> Path:
        return self.store.run_dir(run_id) / "rounds" / f"round_{round_number:03d}"

    def _skill_path(self, run_id: str, version: str) -> Path:
        return self.store.run_dir(run_id) / "skills" / f"{version}.md"

    def _read_skill(self, run_id: str, version: str) -> str:
        return self._skill_path(run_id, version).read_text(encoding="utf-8")

    def _cancel_check(self, run_id: str) -> bool:
        return self.store.cancel_requested(run_id)

    def _prepare_models(self) -> None:
        if self.chat_fn is None:
            configure_models(self.config)
        from skillopt.model import reset_token_tracker

        reset_token_tracker()

    def _action_usage(self) -> dict[str, int]:
        total = token_summary().get("_total", {})
        return {
            "calls": int(total.get("calls", 0)),
            "prompt_tokens": int(total.get("prompt_tokens", 0)),
            "completion_tokens": int(total.get("completion_tokens", 0)),
            "total_tokens": int(total.get("total_tokens", 0)),
        }

    @staticmethod
    def _accumulate_usage(state: RunState, action_usage: dict[str, int]) -> None:
        for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
            state.usage[key] = int(state.usage.get(key, 0)) + int(action_usage.get(key, 0))

    def _reconcile_persisted_target_usage(self, state: RunState) -> None:
        persisted = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for path in self.store.run_dir(state.run_id).glob("**/predictions/*/result.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                usage = row.get("usage") or {}
            except (OSError, json.JSONDecodeError):
                continue
            persisted["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                persisted[key] += int(usage.get(key, 0) or 0)
        for key, value in persisted.items():
            state.usage[key] = max(int(state.usage.get(key, 0)), value)

    def _reconcile_persisted_target_timing(self, state: RunState) -> None:
        """Recover the measurable target-model latency after an interrupted worker."""
        target_seconds = 0.0
        for path in self.store.run_dir(state.run_id).glob("**/predictions/*/result.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                target_seconds += float(row.get("latency_ms", 0.0) or 0.0) / 1000.0
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue
        state.timing["target_model_seconds"] = round(target_seconds, 3)
        action_total = sum(
            float(value) for value in state.timing.setdefault("actions", {}).values()
        )
        state.timing["total_action_seconds"] = round(max(action_total, target_seconds), 3)

    def _ensure_budget(self, state: RunState, planned_calls: int) -> None:
        cap = int(self.demo_cfg.get("max_model_calls", 121))
        if int(state.usage.get("calls", 0)) + planned_calls > cap:
            raise RuntimeError(f"该动作会超过实验模型调用上限 {cap}")

    def _execute(self, run_id: str, action_name: str, callback: Callable[[RunState], Any]) -> Any:
        started = time.perf_counter()
        try:
            with self.store.action(run_id, action_name) as state:
                self._reconcile_persisted_target_usage(state)
                self._reconcile_persisted_target_timing(state)
                result = callback(state)
                self._accumulate_usage(state, self._action_usage())
                self._reconcile_persisted_target_usage(state)
                elapsed = round(time.perf_counter() - started, 3)
                action_key = f"{action_name}_r{state.round}"
                state.timing.setdefault("actions", {})[action_key] = round(
                    float(state.timing.get("actions", {}).get(action_key, 0.0)) + elapsed,
                    3,
                )
                self._reconcile_persisted_target_timing(state)
                state.action_status = ActionStatus.IDLE.value
                state.active_action = None
                state.worker_pid = None
                state.last_completed_action = action_name
                state.last_error = None
                self.store.save(state)
                return result
        except Exception as exc:
            state = self.store.load(run_id, recover=False)
            state.action_status = ActionStatus.FAILED.value
            state.active_action = None
            state.worker_pid = None
            if isinstance(exc, CancelledError):
                state.last_error = {"type": "cancelled", "message": str(exc)}
            else:
                state.last_error = sanitize_error(exc)
            self._accumulate_usage(state, self._action_usage())
            self._reconcile_persisted_target_usage(state)
            elapsed = round(time.perf_counter() - started, 3)
            failed_key = f"{action_name}_failed_r{state.round}"
            state.timing.setdefault("actions", {})[failed_key] = round(
                float(state.timing.get("actions", {}).get(failed_key, 0.0)) + elapsed,
                3,
            )
            self._reconcile_persisted_target_timing(state)
            self.store.save(state)
            raise

    def create_run(self) -> RunState:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        run_id = stamp
        state = RunState(
            run_id=run_id,
            max_rounds=int(self.demo_cfg.get("max_rounds", 2)),
        )
        self.store.create(state)
        run_dir = self.store.run_dir(run_id)
        atomic_write_text(self._skill_path(run_id, "v0"), SKILL_V0_PATH.read_text(encoding="utf-8"))
        atomic_write_text(run_dir / "skills" / "best.md", SKILL_V0_PATH.read_text(encoding="utf-8"))
        atomic_write_json(run_dir / "dataset_manifest.json", self.loader.manifest())
        model_cfg = self.config.get("model", {})
        redacted = {
            "model": {
                "optimizer": model_cfg.get("optimizer"),
                "target": model_cfg.get("target"),
                "optimizer_backend": model_cfg.get("optimizer_backend"),
                "target_backend": model_cfg.get("target_backend"),
                "reasoning_effort": model_cfg.get("reasoning_effort") or "服务端默认值",
                "temperature": "服务端默认值",
                "credentials": "<redacted>",
            },
            "demo": self.demo_cfg,
            "optimizer": self.config.get("optimizer", {}),
        }
        atomic_write_json(run_dir / "config.redacted.json", redacted)
        return state

    def load_state(self, run_id: str) -> RunState:
        state = self.store.load(run_id)
        before = (dict(state.usage), dict(state.timing))
        self._reconcile_persisted_target_usage(state)
        self._reconcile_persisted_target_timing(state)
        if (state.usage, state.timing) != before:
            self.store.save(state)
            if state.stage == Stage.FINAL_TEST_DONE.value:
                report_path = self.store.run_dir(run_id) / "final_test" / "report.json"
                if report_path.exists():
                    report = load_json(report_path, {}) or {}
                    report["usage"] = state.usage
                    report["timing"] = state.timing
                    atomic_write_json(report_path, report)
        return state

    def load_latest_run(self) -> RunState | None:
        run_id = self.store.latest_run_id()
        return self.load_state(run_id) if run_id else None

    def list_runs(self) -> list[RunState]:
        return self.store.list_runs()

    def preflight(self) -> dict[str, Any]:
        result = run_preflight(self.config)
        atomic_write_json(self.store.output_root / "preflight.json", result)
        return result

    def cancel(self, run_id: str) -> RunState:
        return self.store.request_cancel(run_id)

    def run_baseline(self, run_id: str) -> RunState:
        existing = self.store.load(run_id)
        if existing.stage != Stage.INIT.value:
            return existing

        def action(state: RunState) -> RunState:
            self._ensure_budget(state, len(self.loader.train_items) + len(self.loader.val_items))
            self._prepare_models()
            round_dir = self._round_dir(run_id, state.round)
            skill = self._read_skill(run_id, state.current_version)
            rollout_kwargs = {
                "skill_version": state.current_version,
                "chat_fn": self.chat_fn,
                "cancel_check": lambda: self._cancel_check(run_id),
            }
            if self.parallel_stage_rollouts:
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="meeting-actions-split") as executor:
                    train_future = executor.submit(
                        self.adapter.rollout,
                        self.loader.train_items,
                        skill,
                        str(round_dir / "baseline_train"),
                        **rollout_kwargs,
                    )
                    val_future = executor.submit(
                        self.adapter.rollout,
                        self.loader.val_items,
                        skill,
                        str(round_dir / "baseline_val"),
                        **rollout_kwargs,
                    )
                    train_results = train_future.result()
                    val_results = val_future.result()
            else:
                train_results = self.adapter.rollout(
                    self.loader.train_items,
                    skill,
                    str(round_dir / "baseline_train"),
                    **rollout_kwargs,
                )
                val_results = self.adapter.rollout(
                    self.loader.val_items,
                    skill,
                    str(round_dir / "baseline_val"),
                    **rollout_kwargs,
                )
            train_summary = summarize_results(train_results)
            val_summary = summarize_results(val_results)
            state.metrics[state.current_version] = {
                "train": train_summary,
                "val": val_summary,
            }
            state.current_score = float(val_summary["f1"])
            state.best_score = float(val_summary["f1"])
            state.stage = Stage.BASELINE_DONE.value
            return state

        self._execute(run_id, "baseline", action)
        return self.store.load(run_id)

    def _write_edit_sources(self, round_dir: Path, results: list[dict[str, Any]], seed: int) -> None:
        failures = [row for row in results if not row.get("hard")]
        random.Random(seed).shuffle(failures)
        batch_size = int(self.demo_cfg.get("reflect_minibatch_size", 6))
        sources = {
            f"minibatch_fail_{index:03d}.json": [str(row["id"]) for row in failures[offset: offset + batch_size]]
            for index, offset in enumerate(range(0, len(failures), batch_size))
        }
        atomic_write_json(round_dir / "reflect" / "edit_sources.json", sources)

    def optimize(self, run_id: str) -> RunState:
        existing = self.store.load(run_id)
        if existing.stage in {
            Stage.CANDIDATE_READY.value,
            Stage.GATE_DONE.value,
            Stage.FINAL_TEST_DONE.value,
        }:
            return existing
        if existing.stage != Stage.BASELINE_DONE.value:
            raise RuntimeError("当前状态不能生成候选 Skill")

        def action(state: RunState) -> RunState:
            reflect_calls = (
                len(self.loader.train_items)
                + int(self.demo_cfg.get("reflect_minibatch_size", 4))
                - 1
            ) // int(self.demo_cfg.get("reflect_minibatch_size", 4))
            self._ensure_budget(state, reflect_calls + 2)
            self._prepare_models()
            round_dir = self._round_dir(run_id, state.round)
            baseline_dir = round_dir / "baseline_train"
            results = load_json(baseline_dir / "results.json", [])
            if not results:
                raise RuntimeError("缺少当前正式版本的训练轨迹")
            skill = self._read_skill(run_id, state.current_version)
            seed = int(self.demo_cfg.get("seed", 42)) + state.round
            self._write_edit_sources(round_dir, results, seed)
            raw_patches = self.stage_runtime.reflect(
                self.adapter,
                results,
                skill,
                round_dir,
                baseline_dir,
                seed,
            )
            atomic_write_json(round_dir / "reflect" / "raw_patches.json", raw_patches)
            failure_patches: list[dict] = []
            success_patches: list[dict] = []
            for row in raw_patches:
                if not isinstance(row, dict) or not isinstance(row.get("patch"), dict):
                    continue
                if row.get("source_type") == "success":
                    success_patches.append(row["patch"])
                else:
                    failure_patches.append(row["patch"])
            if not failure_patches and not success_patches:
                raise RuntimeError("Optimizer 未生成可用 patch，候选 Skill 未创建")

            merged = self.stage_runtime.aggregate(
                skill,
                failure_patches,
                success_patches,
                merge_batch_size=int(self.demo_cfg.get("merge_batch_size", 6)),
                workers=int(self.demo_cfg.get("analyst_workers", 1)),
            )
            atomic_write_json(round_dir / "merged_patch.json", merged)
            if _contains_fallback(merged):
                raise RuntimeError("Aggregate 模型调用失败并进入 fallback；为保证真实性已停止")

            ranked = self.stage_runtime.select(
                skill,
                merged,
                int(self.demo_cfg.get("edit_budget", 3)),
            )
            atomic_write_json(round_dir / "ranked_patch.json", ranked)
            if _contains_fallback(ranked):
                raise RuntimeError("Select 模型调用失败并进入 fallback；为保证真实性已停止")

            candidate, apply_report = self.stage_runtime.update(skill, ranked)
            if not candidate.strip() or skill_hash(candidate) == skill_hash(skill):
                raise RuntimeError("Update 未产生与当前 Skill 不同的候选版本")
            candidate_id = f"candidate_r{state.round:02d}"
            atomic_write_text(round_dir / "candidate_skill.md", candidate)
            atomic_write_json(round_dir / "edit_apply_report.json", apply_report)
            diff = "".join(
                difflib.unified_diff(
                    skill.splitlines(keepends=True),
                    candidate.splitlines(keepends=True),
                    fromfile=state.current_version,
                    tofile=candidate_id,
                )
            )
            atomic_write_text(round_dir / "candidate.diff", diff)
            state.candidate_id = candidate_id
            state.stage = Stage.CANDIDATE_READY.value
            return state

        self._execute(run_id, "optimize", action)
        return self.store.load(run_id)

    def run_gate(self, run_id: str) -> RunState:
        existing = self.store.load(run_id)
        if existing.stage in {Stage.GATE_DONE.value, Stage.FINAL_TEST_DONE.value}:
            return existing
        if existing.stage != Stage.CANDIDATE_READY.value:
            raise RuntimeError("当前状态没有可执行 Gate 的候选 Skill")

        def action(state: RunState) -> RunState:
            self._ensure_budget(state, len(self.loader.val_items))
            self._prepare_models()
            round_dir = self._round_dir(run_id, state.round)
            candidate = (round_dir / "candidate_skill.md").read_text(encoding="utf-8")
            current = self._read_skill(run_id, state.current_version)
            best = self._read_skill(run_id, state.best_version)
            results = self.adapter.rollout(
                self.loader.val_items,
                candidate,
                str(round_dir / "candidate_val"),
                skill_version=str(state.candidate_id),
                chat_fn=self.chat_fn,
                cancel_check=lambda: self._cancel_check(run_id),
            )
            summary = summarize_results(results)
            candidate_f1 = float(summary["f1"])
            if state.current_score is None or state.best_score is None:
                raise RuntimeError("缺少当前正式版本的验证分数")
            gate = self.stage_runtime.gate(
                candidate_skill=candidate,
                candidate_f1=candidate_f1,
                current_skill=current,
                current_score=float(state.current_score),
                best_skill=best,
                best_score=float(state.best_score),
                global_step=state.round,
            )
            previous_score = float(state.current_score)
            candidate_id = str(state.candidate_id)
            accepted = gate.action in {"accept", "accept_new_best"}
            if accepted:
                new_version = f"v{len(state.accepted_versions)}"
                atomic_write_text(self._skill_path(run_id, new_version), candidate)
                state.accepted_versions.append(new_version)
                state.current_version = new_version
                state.current_score = float(gate.current_score)
                if gate.action == "accept_new_best":
                    state.best_version = new_version
                    state.best_score = float(gate.best_score)
                    atomic_write_text(self.store.run_dir(run_id) / "skills" / "best.md", candidate)
                state.metrics[new_version] = {"val": summary}
            else:
                state.rejected_candidates.append(candidate_id)
            reason = (
                f"候选验证 F1 {candidate_f1:.4f} > 当前 {previous_score:.4f}，Gate 接受"
                if accepted
                else f"候选验证 F1 {candidate_f1:.4f} <= 当前 {previous_score:.4f}，Gate 拒绝"
            )
            gate_record = {
                "candidate_id": candidate_id,
                "action": gate.action,
                "accepted": accepted,
                "metric": "macro_f1",
                "candidate_score": candidate_f1,
                "current_score_before": previous_score,
                "current_version_after": state.current_version,
                "best_version_after": state.best_version,
                "reason": reason,
                "summary": summary,
            }
            atomic_write_json(round_dir / "gate.json", gate_record)
            state.gate_result = gate_record
            state.metrics[candidate_id] = {"val": summary, "status": "accepted" if accepted else "rejected"}
            state.stage = Stage.GATE_DONE.value
            return state

        self._execute(run_id, "gate", action)
        return self.store.load(run_id)

    def continue_round(self, run_id: str) -> RunState:
        existing = self.store.load(run_id)
        if (
            existing.stage == Stage.BASELINE_DONE.value
            and existing.last_completed_action == "continue"
        ):
            return existing
        if existing.stage != Stage.GATE_DONE.value:
            raise RuntimeError("只有完成 Gate 后才能继续下一轮")
        if existing.round >= existing.max_rounds:
            raise RuntimeError("该实验已达到最大优化轮数")

        def action(state: RunState) -> RunState:
            self._ensure_budget(state, len(self.loader.train_items))
            self._prepare_models()
            next_round = state.round + 1
            round_dir = self._round_dir(run_id, next_round)
            skill = self._read_skill(run_id, state.current_version)
            results = self.adapter.rollout(
                self.loader.train_items,
                skill,
                str(round_dir / "baseline_train"),
                skill_version=state.current_version,
                chat_fn=self.chat_fn,
                cancel_check=lambda: self._cancel_check(run_id),
            )
            state.metrics.setdefault(state.current_version, {})[f"train_round_{next_round}"] = summarize_results(results)
            state.round = next_round
            state.candidate_id = None
            state.gate_result = None
            state.stage = Stage.BASELINE_DONE.value
            return state

        self._execute(run_id, "continue", action)
        return self.store.load(run_id)

    def run_final_test(self, run_id: str) -> RunState:
        existing = self.store.load(run_id)
        if existing.stage == Stage.FINAL_TEST_DONE.value:
            return existing
        if existing.stage != Stage.GATE_DONE.value:
            raise RuntimeError("完成至少一轮 Gate 后才能运行最终测试")

        def action(state: RunState) -> RunState:
            planned = len(self.loader.test_items) * (1 if state.best_version == "v0" else 2)
            self._ensure_budget(state, planned)
            self._prepare_models()
            out_dir = self.store.run_dir(run_id) / "final_test"
            v0_skill = self._read_skill(run_id, "v0")
            if state.best_version == "v0":
                v0_results = self.adapter.rollout(
                    self.loader.test_items,
                    v0_skill,
                    str(out_dir / "v0"),
                    skill_version="v0",
                    chat_fn=self.chat_fn,
                    cancel_check=lambda: self._cancel_check(run_id),
                )
                best_results = v0_results
                atomic_write_json(out_dir / "best" / "results.json", best_results)
                atomic_write_json(out_dir / "best" / "reused_from.json", {"version": "v0"})
            else:
                best_skill = self._read_skill(run_id, state.best_version)
                if self.parallel_stage_rollouts:
                    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="meeting-actions-final") as executor:
                        v0_future = executor.submit(
                            self.adapter.rollout,
                            self.loader.test_items,
                            v0_skill,
                            str(out_dir / "v0"),
                            skill_version="v0",
                            chat_fn=self.chat_fn,
                            cancel_check=lambda: self._cancel_check(run_id),
                        )
                        best_future = executor.submit(
                            self.adapter.rollout,
                            self.loader.test_items,
                            best_skill,
                            str(out_dir / "best"),
                            skill_version=state.best_version,
                            chat_fn=self.chat_fn,
                            cancel_check=lambda: self._cancel_check(run_id),
                        )
                        v0_results = v0_future.result()
                        best_results = best_future.result()
                else:
                    v0_results = self.adapter.rollout(
                        self.loader.test_items,
                        v0_skill,
                        str(out_dir / "v0"),
                        skill_version="v0",
                        chat_fn=self.chat_fn,
                        cancel_check=lambda: self._cancel_check(run_id),
                    )
                    best_results = self.adapter.rollout(
                        self.loader.test_items,
                        best_skill,
                        str(out_dir / "best"),
                        skill_version=state.best_version,
                        chat_fn=self.chat_fn,
                        cancel_check=lambda: self._cancel_check(run_id),
                    )
            v0_summary = summarize_results(v0_results)
            best_summary = summarize_results(best_results)
            state.metrics["v0"]["test"] = v0_summary
            state.metrics.setdefault(state.best_version, {})["test"] = best_summary
            report = build_final_report(
                run_id=run_id,
                state=state.to_dict(),
                v0_summary=v0_summary,
                best_summary=best_summary,
                best_version=state.best_version,
                v0_results=v0_results,
                best_results=best_results,
            )
            write_final_report(out_dir, report)
            state.stage = Stage.FINAL_TEST_DONE.value
            return state

        self._execute(run_id, "final-test", action)
        final_state = self.store.load(run_id)
        out_dir = self.store.run_dir(run_id) / "final_test"
        report = load_json(out_dir / "report.json", {}) or {}
        report["usage"] = final_state.usage
        report["timing"] = final_state.timing
        atomic_write_json(out_dir / "report.json", report)
        return final_state

    def run_all(self, run_id: str, rounds: int = 1) -> RunState:
        rounds = max(1, min(int(rounds), int(self.demo_cfg.get("max_rounds", 2))))
        state = self.store.load(run_id)
        if state.stage == Stage.INIT.value:
            state = self.run_baseline(run_id)
        while state.round <= rounds and state.stage != Stage.FINAL_TEST_DONE.value:
            if state.stage == Stage.BASELINE_DONE.value:
                state = self.optimize(run_id)
            if state.stage == Stage.CANDIDATE_READY.value:
                state = self.run_gate(run_id)
            if state.stage == Stage.GATE_DONE.value and state.round < rounds:
                state = self.continue_round(run_id)
                continue
            break
        return self.run_final_test(run_id) if state.stage != Stage.FINAL_TEST_DONE.value else state

    def custom_compare(self, run_id: str, sentences_text: str) -> dict[str, Any]:
        sentences = [line.strip() for line in str(sentences_text).splitlines() if line.strip()]
        if not sentences:
            raise ValueError("请输入至少一条会议记录")
        item = {
            "id": "custom",
            "template_family": "custom",
            "task_type": "custom_meeting_actions",
            "sentences": sentences,
            "reference": {
                "gold_lines": [],
                "action_summary": "custom input has no gold label",
                "decision_basis": ["custom input is for comparison only"],
                "line_roles": {
                    str(index): "unknown" for index in range(1, len(sentences) + 1)
                },
            },
        }
        def action(state: RunState) -> dict[str, Any]:
            self._ensure_budget(state, 2)
            self._prepare_models()
            base = self.store.run_dir(run_id) / "custom" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            v0 = self.adapter.rollout(
                [item],
                self._read_skill(run_id, "v0"),
                str(base / "v0"),
                skill_version="v0",
                chat_fn=self.chat_fn,
            )[0]
            best = self.adapter.rollout(
                [item],
                self._read_skill(run_id, state.best_version),
                str(base / "best"),
                skill_version=state.best_version,
                chat_fn=self.chat_fn,
            )[0]
            return {"v0": v0, "best": best, "best_version": state.best_version}

        return self._execute(run_id, "custom", action)
