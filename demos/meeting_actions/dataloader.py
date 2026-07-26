from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from skillopt.datasets.base import BaseDataLoader, BatchSpec


DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "val", "test")
SPLIT_ALIASES = {
    "train": "train",
    "val": "val",
    "valid_seen": "val",
    "selection": "val",
    "test": "test",
    "valid_unseen": "test",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_meeting(item: dict[str, Any]) -> None:
    required = {"id", "template_family", "task_type", "sentences", "reference"}
    missing = required - set(item)
    if missing:
        raise ValueError(f"{item.get('id', '<unknown>')}: missing fields {sorted(missing)}")
    sentences = item["sentences"]
    reference = item["reference"]
    if not isinstance(sentences, list) or not sentences or not all(
        isinstance(line, str) and line.strip() for line in sentences
    ):
        raise ValueError(f"{item['id']}: sentences must be a non-empty string list")
    gold = reference.get("gold_lines")
    roles = reference.get("line_roles")
    if not isinstance(gold, list) or not gold:
        raise ValueError(f"{item['id']}: gold_lines must be non-empty")
    if len(gold) != len(set(gold)) or any(
        isinstance(line, bool) or not isinstance(line, int) or line < 1 or line > len(sentences)
        for line in gold
    ):
        raise ValueError(f"{item['id']}: invalid gold_lines")
    expected_role_keys = {str(index) for index in range(1, len(sentences) + 1)}
    if not isinstance(roles, dict) or set(roles) != expected_role_keys:
        raise ValueError(f"{item['id']}: line_roles must cover every meeting sentence")
    if not reference.get("action_summary") or not reference.get("decision_basis"):
        raise ValueError(f"{item['id']}: missing action summary or decision basis")


class MeetingActionDataLoader(BaseDataLoader):
    def __init__(
        self,
        data_dir: str | Path | None = None,
        seed: int = 42,
        split_sizes: dict[str, int] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.seed = int(seed)
        self.split_sizes = dict(split_sizes or {})
        self._source_counts: dict[str, int] = {}
        self._splits: dict[str, list[dict[str, Any]]] = {}
        self.setup({})

    def setup(self, cfg: dict) -> None:
        self.seed = int(cfg.get("seed", self.seed))
        for split in SPLITS:
            config_key = f"{split}_size"
            if config_key in cfg:
                self.split_sizes[split] = int(cfg[config_key])
        loaded: dict[str, list[dict[str, Any]]] = {}
        seen_ids: set[str] = set()
        family_to_split: dict[str, str] = {}
        for split in SPLITS:
            items = _read_json(self.data_dir / f"{split}.json")
            if not isinstance(items, list):
                raise ValueError(f"{split}.json must contain a JSON array")
            for item in items:
                validate_meeting(item)
                item_id = str(item["id"])
                if item_id in seen_ids:
                    raise ValueError(f"duplicate incident id: {item_id}")
                seen_ids.add(item_id)
                family = str(item["template_family"])
                previous = family_to_split.setdefault(family, split)
                if previous != split:
                    raise ValueError(f"template family {family!r} crosses {previous}/{split}")
            self._source_counts[split] = len(items)
            selected_size = int(self.split_sizes.get(split, len(items)))
            if selected_size < 1 or selected_size > len(items):
                raise ValueError(
                    f"{split}_size must be between 1 and {len(items)}, got {selected_size}"
                )
            if selected_size < len(items):
                split_seed = self.seed + SPLITS.index(split)
                selected_indexes = sorted(
                    random.Random(split_seed).sample(range(len(items)), selected_size)
                )
                items = [items[index] for index in selected_indexes]
            loaded[split] = items
        self._splits = loaded

    @property
    def train_items(self) -> list[dict[str, Any]]:
        return list(self._splits["train"])

    @property
    def val_items(self) -> list[dict[str, Any]]:
        return list(self._splits["val"])

    @property
    def test_items(self) -> list[dict[str, Any]]:
        return list(self._splits["test"])

    def get_split_items(self, split: str) -> list[dict[str, Any]]:
        canonical = SPLIT_ALIASES.get(str(split), str(split))
        if canonical not in self._splits:
            raise ValueError(f"unknown meeting-actions split: {split!r}")
        return list(self._splits[canonical])

    def get_train_size(self) -> int:
        return len(self._splits["train"])

    def build_train_batch(self, batch_size: int, seed: int, **kwargs) -> BatchSpec:
        items = self.train_items
        random.Random(seed).shuffle(items)
        items = items[:batch_size] if batch_size else items
        return BatchSpec("train", "train", seed, len(items), items)

    def build_eval_batch(self, env_num: int, split: str, seed: int, **kwargs) -> BatchSpec:
        items = self.get_split_items(split)
        if env_num and env_num < len(items):
            items = items[:env_num]
        return BatchSpec("eval", split, seed, len(items), items)

    def manifest(self) -> dict[str, Any]:
        files: dict[str, dict[str, Any]] = {}
        for split in SPLITS:
            path = self.data_dir / f"{split}.json"
            files[split] = {
                "count": len(self._splits[split]),
                "source_count": self._source_counts[split],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        manifest = _read_json(self.data_dir / "manifest.json")
        return {
            **manifest,
            "source_splits": dict(manifest.get("splits", {})),
            "splits": {split: len(self._splits[split]) for split in SPLITS},
            "selection_seed": self.seed,
            "files": files,
        }
