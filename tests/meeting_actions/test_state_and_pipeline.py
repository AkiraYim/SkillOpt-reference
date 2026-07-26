from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from demos.meeting_actions.model_runtime import sanitize_error
from demos.meeting_actions.service import MeetingActionService
from demos.meeting_actions.state import ActionStatus, Stage, process_is_alive

from .conftest import FakeStageRuntime, make_fake_chat


def test_offline_full_pipeline_accepts_candidate(service):
    state = service.create_run()
    run_id = state.run_id
    state = service.run_baseline(run_id)
    assert state.stage == Stage.BASELINE_DONE.value
    baseline_f1 = state.current_score
    state = service.optimize(run_id)
    assert state.stage == Stage.CANDIDATE_READY.value
    assert state.candidate_id == "candidate_r01"
    assert (service._round_dir(run_id, 1) / "candidate.diff").read_text(encoding="utf-8")
    state = service.run_gate(run_id)
    assert state.stage == Stage.GATE_DONE.value
    assert state.gate_result["accepted"] is True
    assert state.current_version == "v1"
    assert state.current_score > baseline_f1
    state = service.run_final_test(run_id)
    assert state.stage == Stage.FINAL_TEST_DONE.value
    report = json.loads((service.store.run_dir(run_id) / "final_test" / "report.json").read_text(encoding="utf-8"))
    assert report["best_version"] == "v1"
    assert state.timing["total_action_seconds"] >= 0
    assert state.timing["target_model_seconds"] >= 0


def test_gate_rejection_preserves_v0(tmp_path, loader):
    chat = make_fake_chat(loader)
    service = MeetingActionService(
        output_root=tmp_path / "outputs",
        chat_fn=chat,
        stage_runtime=FakeStageRuntime(marker="BAD_RULE"),
    )
    state = service.create_run()
    service.run_baseline(state.run_id)
    service.optimize(state.run_id)
    state = service.run_gate(state.run_id)
    assert state.gate_result["accepted"] is False
    assert state.current_version == "v0"
    assert state.best_version == "v0"
    assert state.rejected_candidates == ["candidate_r01"]


def test_stage_idempotency_does_not_repeat_calls(service):
    state = service.create_run()
    service.run_baseline(state.run_id)
    count = service.chat_fn.calls["count"]
    service.run_baseline(state.run_id)
    assert service.chat_fn.calls["count"] == count


def test_run_history_is_newest_first_and_keeps_completed_runs(service):
    first = service.create_run()
    service.run_baseline(first.run_id)
    first = service.load_state(first.run_id)
    first.updated_at = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    service.store.save(first)
    first_path = service.store.state_path(first.run_id)
    old_time = datetime.now().timestamp() - 86400
    os.utime(first_path, (old_time, old_time))

    second = service.create_run()
    history = service.list_runs()

    assert [state.run_id for state in history[:2]] == [second.run_id, first.run_id]
    assert service.store.latest_run_id() == second.run_id
    assert service.load_state(first.run_id).stage == Stage.BASELINE_DONE.value


def test_run_all_is_resumable(service):
    state = service.create_run()
    service.run_baseline(state.run_id)
    final = service.run_all(state.run_id, rounds=1)
    assert final.stage == Stage.FINAL_TEST_DONE.value
    assert service.run_all(state.run_id, rounds=1).stage == Stage.FINAL_TEST_DONE.value


def test_continue_round_and_max_rounds(service):
    state = service.create_run()
    service.run_baseline(state.run_id)
    service.optimize(state.run_id)
    service.run_gate(state.run_id)
    state = service.continue_round(state.run_id)
    assert state.stage == Stage.BASELINE_DONE.value
    assert state.round == 2
    service.optimize(state.run_id)
    service.run_gate(state.run_id)
    with pytest.raises(RuntimeError, match="最大优化轮数"):
        service.continue_round(state.run_id)


def test_api_failure_stops_batch_and_redacts_secret(tmp_path, loader):
    chat = make_fake_chat(loader, fail_at=3)
    service = MeetingActionService(
        output_root=tmp_path / "outputs",
        chat_fn=chat,
        stage_runtime=FakeStageRuntime(),
    )
    state = service.create_run()
    with pytest.raises(Exception):
        service.run_baseline(state.run_id)
    state = service.load_state(state.run_id)
    assert state.stage == Stage.INIT.value
    assert state.action_status == ActionStatus.FAILED.value
    assert chat.calls["count"] == 3
    assert "sk-super-secret-test" not in json.dumps(state.to_dict())
    assert "<redacted>" in json.dumps(state.to_dict())


def test_invalid_transition(service):
    state = service.create_run()
    with pytest.raises(RuntimeError):
        service.optimize(state.run_id)


def test_state_recovers_dead_worker(service):
    state = service.create_run()
    state.action_status = ActionStatus.RUNNING.value
    state.active_action = "baseline"
    state.worker_pid = 99999999
    service.store.save(state)
    recovered = service.load_state(state.run_id)
    assert recovered.action_status == ActionStatus.FAILED.value
    assert recovered.last_error["type"] == "interrupted"


def test_current_process_is_detected_as_alive():
    assert process_is_alive(os.getpid()) is True


def test_outputs_do_not_contain_credentials(monkeypatch, service):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "sk-output-scan-secret")
    state = service.create_run()
    service.run_all(state.run_id, rounds=1)
    for path in service.store.run_dir(state.run_id).rglob("*"):
        if path.is_file():
            assert "sk-output-scan-secret" not in path.read_text(encoding="utf-8", errors="ignore")


def test_sanitize_error():
    safe = sanitize_error("Authorization: Bearer sk-abcdefghijk")
    assert "sk-abcdefghijk" not in safe["message"]
    assert "<redacted>" in safe["message"]
