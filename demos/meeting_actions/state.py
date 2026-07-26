from __future__ import annotations

import json
import os
import ctypes
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterator


class Stage(str, Enum):
    INIT = "INIT"
    BASELINE_DONE = "BASELINE_DONE"
    CANDIDATE_READY = "CANDIDATE_READY"
    GATE_DONE = "GATE_DONE"
    FINAL_TEST_DONE = "FINAL_TEST_DONE"


class ActionStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    FAILED = "failed"


@dataclass
class RunState:
    run_id: str
    stage: str = Stage.INIT.value
    action_status: str = ActionStatus.IDLE.value
    round: int = 1
    max_rounds: int = 2
    current_version: str = "v0"
    candidate_id: str | None = None
    best_version: str = "v0"
    accepted_versions: list[str] = field(default_factory=lambda: ["v0"])
    rejected_candidates: list[str] = field(default_factory=list)
    last_completed_action: str | None = None
    active_action: str | None = None
    gate_result: dict[str, Any] | None = None
    current_score: float | None = None
    best_score: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    timing: dict[str, Any] = field(default_factory=lambda: {"actions": {}, "total_action_seconds": 0.0})
    worker_pid: int | None = None
    last_error: dict[str, Any] | None = None
    created_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RunState":
        allowed = cls.__dataclass_fields__
        return cls(**{key: val for key, val in value.items() if key in allowed})


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    os.replace(temp, path)


def process_is_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, int(pid)
        )
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ProcessLookupError, ValueError):
        return False


class StateStore:
    def __init__(self, output_root: str | Path) -> None:
        self.output_root = Path(output_root).resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        if not run_id or any(char in run_id for char in "\\/:*?\"<>|"):
            raise ValueError("invalid run_id")
        return self.output_root / run_id

    def state_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "state.json"

    def create(self, state: RunState) -> RunState:
        run_dir = self.run_dir(state.run_id)
        run_dir.mkdir(parents=True, exist_ok=False)
        self.save(state)
        return state

    def load(self, run_id: str, *, recover: bool = True) -> RunState:
        path = self.state_path(run_id)
        if not path.exists():
            raise FileNotFoundError(f"实验不存在: {run_id}")
        state = RunState.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if recover and state.action_status in {
            ActionStatus.RUNNING.value,
            ActionStatus.CANCEL_REQUESTED.value,
        } and not process_is_alive(state.worker_pid):
            state.action_status = ActionStatus.FAILED.value
            state.active_action = None
            state.worker_pid = None
            state.last_error = {"type": "interrupted", "message": "后台进程已退出，可重试当前阶段"}
            self.save(state)
            lock = self.run_dir(run_id) / ".action.lock"
            lock.unlink(missing_ok=True)
        return state

    def save(self, state: RunState) -> None:
        state.updated_at = datetime.now().astimezone().isoformat()
        atomic_write_json(self.state_path(state.run_id), state.to_dict())

    def latest_run_id(self) -> str | None:
        runs = self.list_runs()
        return runs[0].run_id if runs else None

    def list_runs(self) -> list[RunState]:
        """Return valid experiment states from newest update to oldest."""
        runs: list[tuple[float, RunState]] = []
        for path in self.output_root.iterdir():
            state_path = path / "state.json"
            if not path.is_dir() or not state_path.exists():
                continue
            try:
                state = RunState.from_dict(
                    json.loads(state_path.read_text(encoding="utf-8"))
                )
                runs.append((state_path.stat().st_mtime, state))
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                # A broken or partially written directory must not make the
                # complete history selector unusable.
                continue
        runs.sort(key=lambda item: item[0], reverse=True)
        return [state for _, state in runs]

    def request_cancel(self, run_id: str) -> RunState:
        state = self.load(run_id, recover=False)
        (self.run_dir(run_id) / ".cancel_requested").write_text("1", encoding="ascii")
        if state.action_status == ActionStatus.RUNNING.value:
            state.action_status = ActionStatus.CANCEL_REQUESTED.value
            self.save(state)
        return state

    def cancel_requested(self, run_id: str) -> bool:
        return (self.run_dir(run_id) / ".cancel_requested").exists()

    @contextmanager
    def action(self, run_id: str, action_name: str) -> Iterator[RunState]:
        run_dir = self.run_dir(run_id)
        lock_path = run_dir / ".action.lock"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError("该实验已有任务正在执行") from exc
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        (run_dir / ".cancel_requested").unlink(missing_ok=True)
        state = self.load(run_id, recover=False)
        state.action_status = ActionStatus.RUNNING.value
        state.active_action = action_name
        state.worker_pid = os.getpid()
        state.last_error = None
        self.save(state)
        try:
            yield state
        finally:
            lock_path.unlink(missing_ok=True)
