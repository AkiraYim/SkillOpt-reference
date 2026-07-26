from __future__ import annotations

from pathlib import Path
from typing import Any

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter

from .dataloader import MeetingActionDataLoader
from .rollout import build_reference_text, run_batch


class MeetingActionAdapter(EnvAdapter):
    def __init__(
        self,
        *,
        dataloader: MeetingActionDataLoader | None = None,
        analyst_workers: int = 1,
        target_workers: int = 1,
        failure_only: bool = True,
        minibatch_size: int = 6,
        edit_budget: int = 3,
        timeout_seconds: int = 60,
        transient_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        consecutive_parse_failure_limit: int = 3,
    ) -> None:
        self.dataloader = dataloader or MeetingActionDataLoader()
        self.analyst_workers = int(analyst_workers)
        self.target_workers = max(1, int(target_workers))
        self.failure_only = bool(failure_only)
        self.minibatch_size = int(minibatch_size)
        self.edit_budget = int(edit_budget)
        self.timeout_seconds = int(timeout_seconds)
        self.transient_retries = max(0, int(transient_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.consecutive_parse_failure_limit = int(consecutive_parse_failure_limit)

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self) -> MeetingActionDataLoader:
        return self.dataloader

    def build_reference_text(self, item: dict) -> str:
        return build_reference_text(item)

    def get_error_minibatch_prompt(self) -> str:
        return (
            Path(__file__).resolve().parent / "prompts" / "analyst_error.md"
        ).read_text(encoding="utf-8")

    def build_env_from_batch(self, batch: BatchSpec, **kwargs):
        return list(batch.payload or [])

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        return list(self.dataloader.build_train_batch(batch_size, seed).payload or [])

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        return list(self.dataloader.build_eval_batch(env_num, split, seed).payload or [])

    def rollout(
        self,
        env_manager,
        skill_content: str,
        out_dir: str,
        **kwargs,
    ) -> list[dict[str, Any]]:
        return run_batch(
            list(env_manager),
            skill_content,
            Path(out_dir),
            skill_version=str(kwargs.get("skill_version", "unknown")),
            chat_fn=kwargs.get("chat_fn") or kwargs.get("model_chat_fn") or __import__(
                "skillopt.model", fromlist=["chat_target"]
            ).chat_target,
            timeout_seconds=int(kwargs.get("timeout_seconds", self.timeout_seconds)),
            transient_retries=int(
                kwargs.get("transient_retries", self.transient_retries)
            ),
            retry_backoff_seconds=float(
                kwargs.get("retry_backoff_seconds", self.retry_backoff_seconds)
            ),
            cancel_check=kwargs.get("cancel_check"),
            consecutive_parse_failure_limit=int(
                kwargs.get(
                    "consecutive_parse_failure_limit",
                    self.consecutive_parse_failure_limit,
                )
            ),
            target_workers=int(kwargs.get("target_workers", self.target_workers)),
        )

    def get_task_types(self) -> list[str]:
        return sorted(
            {
                str(item.get("task_type", "meeting_actions"))
                for split in (self.dataloader.train_items, self.dataloader.val_items, self.dataloader.test_items)
                for item in split
            }
        )
