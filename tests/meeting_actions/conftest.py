from __future__ import annotations

import json
import re
from typing import Any

import pytest

from demos.meeting_actions.dataloader import MeetingActionDataLoader
from demos.meeting_actions.service import MeetingActionService, OfficialStageRuntime


class FakeStageRuntime:
    def __init__(self, marker: str = "OPTIMIZED_RULE") -> None:
        self.marker = marker
        self.official_gate = OfficialStageRuntime()

    def reflect(self, adapter, results, skill_content, round_dir, baseline_dir, seed):
        return [{
            "source_type": "failure",
            "patch": {
                "reasoning": "区分真实承诺、建议、状态和取消事项",
                "edits": [{"op": "append", "content": self.marker, "target": ""}],
            },
        }]

    def aggregate(self, skill_content, failure_patches, success_patches, **kwargs):
        return failure_patches[0]

    def select(self, skill_content, merged_patch, edit_budget):
        return merged_patch

    def update(self, skill_content, ranked_patch):
        return skill_content.rstrip() + "\n\n" + self.marker + "\n", [
            {"status": "applied_append", "content": self.marker}
        ]

    def gate(self, **kwargs):
        return self.official_gate.gate(**kwargs)


def make_fake_chat(loader: MeetingActionDataLoader, *, fail_at: int | None = None):
    lookup = {
        tuple(item["sentences"]): item["reference"]["gold_lines"]
        for split in (loader.train_items, loader.val_items, loader.test_items)
        for item in split
    }
    calls = {"count": 0}

    def fake_chat(*, system: str, user: str, **kwargs) -> tuple[str, dict[str, Any]]:
        calls["count"] += 1
        if fail_at is not None and calls["count"] == fail_at:
            raise RuntimeError("401 Authorization: Bearer sk-super-secret-test")
        sentences = tuple(
            match.group(1)
            for line in user.splitlines()
            if (match := re.match(r"^\d+\. (.*)$", line))
        )
        if "OPTIMIZED_RULE" in system:
            selected = lookup.get(sentences, [])
        elif "BAD_RULE" in system:
            selected = []
        else:
            selected = [
                index for index, line in enumerate(sentences, start=1) if "可以" in line
            ]
        return json.dumps({"selected_lines": selected}), {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
        }

    fake_chat.calls = calls  # type: ignore[attr-defined]
    return fake_chat


@pytest.fixture
def loader() -> MeetingActionDataLoader:
    return MeetingActionDataLoader()


@pytest.fixture
def service(tmp_path, loader):
    fake_chat = make_fake_chat(loader)
    return MeetingActionService(
        output_root=tmp_path / "outputs",
        chat_fn=fake_chat,
        stage_runtime=FakeStageRuntime(),
    )
