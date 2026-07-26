from __future__ import annotations

import json

from demos.meeting_actions.adapter import MeetingActionAdapter
from demos.meeting_actions.dataloader import MeetingActionDataLoader
from skillopt.engine.trainer import ReflACTTrainer


def test_official_trainer_accepts_meeting_action_adapter(monkeypatch, tmp_path):
    loader = MeetingActionDataLoader()
    loader._splits = {
        "train": loader.train_items[:1],
        "val": loader.val_items[:1],
        "test": loader.test_items[:1],
    }
    loader.setup = lambda cfg: None
    item_lookup = {
        tuple(item["sentences"]): item["reference"]["gold_lines"]
        for split in loader._splits.values()
        for item in split
    }

    def fake_target(*, system, user, **kwargs):
        lines = tuple(
            line.split(". ", 1)[1]
            for line in user.splitlines()
            if line[:1].isdigit() and ". " in line
        )
        selected = item_lookup.get(lines, []) if "OPTIMIZED_RULE" in system else []
        return json.dumps({"selected_lines": selected}), {
            "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
        }

    def fake_optimizer(*, system, user, **kwargs):
        return (
            '{"patch":{"reasoning":"general","edits":[{"op":"append","target":"","content":"OPTIMIZED_RULE"}]}}',
            {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    monkeypatch.setattr("skillopt.model.chat_target", fake_target)
    monkeypatch.setattr("skillopt.gradient.reflect.chat_optimizer", fake_optimizer)
    monkeypatch.setattr("skillopt.engine.trainer.configure_azure_openai", lambda **kwargs: None)

    skill_path = tmp_path / "skill.md"
    skill_path.write_text("ASCII INITIAL SKILL\n", encoding="ascii")
    cfg = {
        "out_root": str(tmp_path / "trainer"),
        "env": "meeting_actions",
        "skill_init": str(skill_path),
        "model_backend": "azure_openai",
        "optimizer_backend": "openai_chat",
        "target_backend": "openai_chat",
        "optimizer_model": "fake",
        "target_model": "fake",
        "reasoning_effort": "",
        "batch_size": 1,
        "num_epochs": 1,
        "accumulation": 1,
        "seed": 42,
        "merge_batch_size": 6,
        "analyst_workers": 1,
        "minibatch_size": 1,
        "edit_budget": 1,
        "min_edit_budget": 1,
        "lr_scheduler": "constant",
        "lr_control_mode": "fixed",
        "skill_update_mode": "patch",
        "failure_only": True,
        "use_gate": True,
        "gate_metric": "soft",
        "sel_env_num": 1,
        "test_env_num": 1,
        "eval_test": False,
        "use_slow_update": False,
        "use_meta_skill": False,
        "use_skill_aware_reflection": False,
    }
    adapter = MeetingActionAdapter(
        dataloader=loader,
        analyst_workers=1,
        failure_only=True,
        minibatch_size=1,
        edit_budget=1,
    )
    summary = ReflACTTrainer(cfg, adapter).train()
    assert summary["best_step"] == 1
    assert "OPTIMIZED_RULE" in (tmp_path / "trainer" / "best_skill.md").read_text()
