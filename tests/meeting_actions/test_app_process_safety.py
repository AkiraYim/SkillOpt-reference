from __future__ import annotations

from demos.meeting_actions.app import _matches_worker_command


def test_worker_command_must_match_module_and_exact_run_id():
    run_id = "20260719_120000_001"
    expected = (
        '"python.exe" -m demos.meeting_actions.worker '
        f"--run-id {run_id} --action baseline"
    )

    assert _matches_worker_command(expected, run_id)
    assert not _matches_worker_command(expected, f"{run_id}_other")
    assert not _matches_worker_command('"python.exe" -m http.server', run_id)
    assert not _matches_worker_command(
        f'"python.exe" -c "print(1)" demos.meeting_actions.worker --run-id {run_id}',
        run_id,
    )
