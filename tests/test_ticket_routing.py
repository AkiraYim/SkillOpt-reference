from __future__ import annotations

import json

from skillopt.envs.ticket_routing.adapter import TicketRoutingAdapter
from skillopt.envs.ticket_routing.catalog import CATEGORIES, build_splits
from skillopt.envs.ticket_routing.rollout import _parse_route, _rollout_one, build_target_prompt


def test_catalog_has_fixed_balanced_splits() -> None:
    splits = build_splits()
    assert {name: len(items) for name, items in splits.items()} == {
        "train": 24, "val": 12, "test": 12,
    }
    for route in CATEGORIES:
        assert sum(item["expected_route"] == route for item in splits["train"]) == 4
        assert sum(item["expected_route"] == route for item in splits["val"]) == 2
        assert sum(item["expected_route"] == route for item in splits["test"]) == 2


def test_route_parser_rejects_unknown_or_invalid_values() -> None:
    assert _parse_route('{"route":"refund"}') == "refund"
    assert _parse_route('```json\n{"route":"order_delivery"}\n```') == "order_delivery"
    assert _parse_route('{"route":"invented"}') is None
    assert _parse_route('refund') is None


def test_target_prompt_has_no_answer_key() -> None:
    prompt = build_target_prompt("# 当前 Skill\n仅有类别边界")
    assert "正确路由" not in prompt
    assert "reference_text" not in prompt
    assert "expected_route" not in prompt


def test_rollout_persists_target_only_conversation(tmp_path, monkeypatch) -> None:
    item = build_splits()["train"][0]

    def fake_chat_target(**_kwargs):
        return '{"route":"account_login"}', {"calls": 1}

    monkeypatch.setattr("skillopt.envs.ticket_routing.rollout.chat_target", fake_chat_target)
    result = _rollout_one(item, "# Skill", tmp_path, 20)
    assert result["hard"] == 1
    conversation = (tmp_path / item["id"] / "conversation.json").read_text(encoding="utf-8")
    assert item["reference_text"] not in conversation
    payload = json.loads((tmp_path / item["id"] / "result.json").read_text(encoding="utf-8"))
    assert payload["expected_route"] == "account_login"


def test_adapter_uses_builtin_data() -> None:
    adapter = TicketRoutingAdapter()
    adapter.setup({})
    assert adapter.get_dataloader().get_train_size() == 24
    assert len(adapter.build_eval_env(12, "selection", 42)) == 12


def test_environment_is_registered() -> None:
    from scripts.train import get_adapter

    adapter = get_adapter({"env": "ticket_routing"})
    assert isinstance(adapter, TicketRoutingAdapter)


def test_ticket_config_loads_with_expected_defaults() -> None:
    from skillopt.config import flatten_config, load_config

    cfg = flatten_config(load_config("configs/ticket_routing/default.yaml"))
    assert cfg["env"] == "ticket_routing"
    assert cfg["optimizer_model"] == "deepseek-v4-flash"
    assert cfg["target_model"] == "deepseek-v4-flash"
    assert cfg["edit_budget"] == 3
    assert cfg["use_slow_update"] is False


def test_result_report_parser(tmp_path) -> None:
    from skillopt.envs.ticket_routing.report import read_artifacts

    (tmp_path / "skills").mkdir()
    (tmp_path / "skills" / "skill_v0000.md").write_text("# v0", encoding="utf-8")
    (tmp_path / "history.json").write_text(json.dumps([{
        "step": 1, "rollout_hard": 0.5, "selection_hard": 0.6,
        "test_hard": 0.5, "action": "accept", "gate_reason": "improved",
    }]), encoding="utf-8")
    result = tmp_path / "step_0001" / "selection_eval" / "predictions" / "a" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({
        "id": "a", "predicted_route": "refund", "expected_route": "billing_charge",
        "raw_response": '{"route":"refund"}', "error": "",
    }), encoding="utf-8")
    scores, failures, versions = read_artifacts(tmp_path)
    assert scores[0][0] == "v0001"
    assert failures[0][2:4] == ["refund", "billing_charge"]
    assert versions == ["skill_v0000.md"]
