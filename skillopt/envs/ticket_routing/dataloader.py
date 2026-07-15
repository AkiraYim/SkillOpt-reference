from __future__ import annotations

from skillopt.datasets.base import SplitDataLoader
from skillopt.envs.ticket_routing.catalog import build_splits


class TicketRoutingDataLoader(SplitDataLoader):
    """固定内置数据集，不读取任何外部业务数据。"""

    def setup(self, cfg: dict) -> None:
        del cfg
        self._splits = build_splits()

    def load_split_items(self, split_path: str) -> list[dict]:
        del split_path
        raise RuntimeError("ticket_routing 使用内置固定数据集，不支持从文件加载。")
