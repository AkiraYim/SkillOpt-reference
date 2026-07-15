from __future__ import annotations

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter
from skillopt.envs.ticket_routing.dataloader import TicketRoutingDataLoader
from skillopt.envs.ticket_routing.rollout import run_batch


class TicketRoutingAdapter(EnvAdapter):
    def __init__(self, workers: int = 2, analyst_workers: int = 1, failure_only: bool = True,
                 minibatch_size: int = 6, edit_budget: int = 3, seed: int = 42,
                 max_completion_tokens: int = 300, **_kwargs) -> None:
        self.workers = int(workers)
        self.analyst_workers = int(analyst_workers)
        self.failure_only = bool(failure_only)
        self.minibatch_size = int(minibatch_size)
        self.edit_budget = int(edit_budget)
        self.seed = int(seed)
        self.max_completion_tokens = int(max_completion_tokens)
        self.dataloader = TicketRoutingDataLoader(split_mode="split_dir", seed=self.seed)

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self):
        return self.dataloader

    def build_env_from_batch(self, batch: BatchSpec, **_kwargs):
        return list(batch.payload or [])

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        return self.build_env_from_batch(self.dataloader.build_train_batch(batch_size=batch_size, seed=seed, **kwargs))

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        return self.build_env_from_batch(self.dataloader.build_eval_batch(env_num=env_num, split=split, seed=seed, **kwargs))

    def rollout(self, env_manager, skill_content: str, out_dir: str, **_kwargs) -> list[dict]:
        return run_batch(list(env_manager), out_dir, skill_content, self.workers, self.max_completion_tokens)

    def build_reference_text(self, item: dict) -> str:
        return str(item.get("reference_text") or "")

    def get_task_types(self) -> list[str]:
        return [item["task_type"] for item in self.dataloader.train_items[:6]]
