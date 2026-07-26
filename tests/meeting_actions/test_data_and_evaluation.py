from __future__ import annotations

import json
import threading
import time

from demos.meeting_actions.adapter import MeetingActionAdapter
from demos.meeting_actions.dataloader import MeetingActionDataLoader
from demos.meeting_actions.evaluation import parse_selected_lines, score_prediction, summarize_results
from demos.meeting_actions.rollout import build_reference_text, build_target_prompts, run_batch


def test_fixed_dataset_counts_and_families_do_not_cross_splits(loader):
    assert (len(loader.train_items), len(loader.val_items), len(loader.test_items)) == (16, 8, 8)
    families = []
    for items in (loader.train_items, loader.val_items, loader.test_items):
        current = {item["template_family"] for item in items}
        assert not any(current & previous for previous in families)
        families.append(current)
    assert loader.manifest()["splits"] == {"train": 16, "val": 8, "test": 8}


def test_configured_subset_is_fixed_and_manifest_is_accurate():
    sizes = {"train": 16, "val": 8, "test": 8}
    first = MeetingActionDataLoader(seed=42, split_sizes=sizes)
    second = MeetingActionDataLoader(seed=42, split_sizes=sizes)
    assert [item["id"] for item in first.train_items] == [item["id"] for item in second.train_items]
    assert (len(first.train_items), len(first.val_items), len(first.test_items)) == (16, 8, 8)
    manifest = first.manifest()
    assert manifest["splits"] == sizes
    assert manifest["source_splits"] == {"train": 16, "val": 8, "test": 8}


def test_gold_and_roles_are_valid(loader):
    for item in loader.train_items + loader.val_items + loader.test_items:
        assert item["reference"]["gold_lines"]
        assert set(item["reference"]["line_roles"]) == {
            str(index) for index in range(1, len(item["sentences"]) + 1)
        }


def test_json_parser_accepts_only_exact_schema():
    assert parse_selected_lines('{"selected_lines":[2,3]}', 4).schema_valid
    assert parse_selected_lines('```json\n{"selected_lines":[2]}\n```', 4).failure_reason == "invalid_json"
    assert parse_selected_lines('{"selected_lines":[2],"reason":"x"}', 4).failure_reason == "extra_field"
    assert parse_selected_lines('{"selected_lines":[2,2]}', 4).failure_reason == "duplicate_line"
    assert parse_selected_lines('{"selected_lines":[5]}', 4).failure_reason == "line_out_of_range"
    assert parse_selected_lines('{"selected_lines":[true]}', 4).failure_reason == "non_integer_line"


def test_metrics():
    parsed = parse_selected_lines('{"selected_lines":[2,4]}', 5)
    scored = score_prediction(parsed, [2,3])
    assert scored["precision"] == 0.5
    assert scored["recall"] == 0.5
    assert scored["f1"] == 0.5
    assert not scored["exact_match"]
    summary = summarize_results([scored, {**scored, "hard": 1, "f1": 1, "precision": 1, "recall": 1}])
    assert summary["f1"] == 0.75
    assert summary["exact_match"] == 0.5


def test_target_prompt_has_no_hidden_reference(loader):
    item = loader.train_items[0]
    system, user = build_target_prompts(item, "CANARY_SKILL")
    prompt = system + user
    assert "CANARY_SKILL" in prompt
    assert "gold_lines" not in prompt
    assert item["reference"]["action_summary"] not in prompt
    hidden = build_reference_text(item)
    assert "gold_lines" in hidden
    assert item["reference"]["action_summary"] in hidden


def test_official_reflect_receives_hidden_reference(monkeypatch, tmp_path, loader):
    item = loader.train_items[0]

    def target_chat(**kwargs):
        return '{"selected_lines":[]}', {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    results = run_batch(
        [item],
        "ASCII SKILL",
        tmp_path / "rollout",
        skill_version="v0",
        chat_fn=target_chat,
    )
    captured = {}

    def optimizer_chat(*, system, user, **kwargs):
        captured["user"] = user
        return (
            '{"patch":{"reasoning":"generalize","edits":[{"op":"append","target":"","content":"RULE"}]}}',
            {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    monkeypatch.setattr("skillopt.gradient.reflect.chat_optimizer", optimizer_chat)
    adapter = MeetingActionAdapter(dataloader=loader, analyst_workers=1, failure_only=True)
    patches = adapter.reflect(
        results,
        "ASCII SKILL",
        str(tmp_path / "reflect"),
        prediction_dir=str(tmp_path / "rollout" / "predictions"),
        patches_dir=str(tmp_path / "reflect" / "patches"),
        random_seed=42,
    )
    assert patches[0]["patch"]["edits"][0]["content"] == "RULE"
    assert item["reference"]["action_summary"] in captured["user"]


def test_target_rollout_runs_concurrently_and_preserves_order(tmp_path, loader):
    lock = threading.Lock()
    active = 0
    max_active = 0

    def target_chat(**kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.04)
        with lock:
            active -= 1
        return json.dumps({"selected_lines": [1]}), {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }

    items = loader.train_items[:6]
    results = run_batch(
        items,
        "ASCII SKILL",
        tmp_path / "parallel",
        skill_version="v0",
        chat_fn=target_chat,
        target_workers=3,
    )
    assert max_active >= 2
    assert [result["id"] for result in results] == [item["id"] for item in items]


def test_target_retries_only_transient_model_errors(tmp_path, loader):
    calls = {"count": 0}

    def flaky_chat(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise TimeoutError("request timed out")
        return '{"selected_lines":[1]}', {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }

    results = run_batch(
        loader.train_items[:1],
        "ASCII SKILL",
        tmp_path / "transient-retry",
        skill_version="v0",
        chat_fn=flaky_chat,
        transient_retries=2,
        retry_backoff_seconds=0,
    )

    assert calls["count"] == 2
    assert results[0]["attempts"] == 2
    assert results[0]["retry_errors"][0]["type"] == "timeout"


def test_target_does_not_retry_authentication_errors(tmp_path, loader):
    calls = {"count": 0}

    def unauthorized_chat(**kwargs):
        calls["count"] += 1
        raise RuntimeError("401 unauthorized")

    try:
        run_batch(
            loader.train_items[:1],
            "ASCII SKILL",
            tmp_path / "auth-failure",
            skill_version="v0",
            chat_fn=unauthorized_chat,
            transient_retries=2,
            retry_backoff_seconds=0,
        )
    except Exception:
        pass
    else:
        raise AssertionError("authentication failure should stop the batch")

    assert calls["count"] == 1
