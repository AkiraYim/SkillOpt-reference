"""Readers for local ticket-routing training artifacts."""
from __future__ import annotations

import json
from pathlib import Path


def read_artifacts(run_dir: Path | None) -> tuple[list[list], list[list], list[str]]:
    if not run_dir or not run_dir.is_dir():
        return [], [], []
    try:
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        history = []
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        summary = {}

    scores: list[list] = []
    if summary or (run_dir / "selection_eval_baseline").exists():
        scores.append([
            "v0000", "-", summary.get("baseline_selection_hard", "-"),
            summary.get("baseline_test_hard", "-"), "基线", "初始 Skill 基线",
        ])
    for record in history:
        gate = record.get("gate") if isinstance(record.get("gate"), dict) else {}
        action = str(record.get("action", "-"))
        reason = gate.get("reason") or record.get("gate_reason")
        if not reason:
            reason = "验证集分数优于当前版本" if action.startswith("accept") else "验证集分数未优于当前版本"
        scores.append([
            f"v{int(record.get('step', 0)):04d}",
            record.get("rollout_hard", "-"), record.get("selection_hard", "-"),
            record.get("test_hard", summary.get("test_hard", "-")), action, reason,
        ])

    failures: list[list] = []
    for result_file in run_dir.glob("**/predictions/*/result.json"):
        try:
            row = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if row.get("predicted_route") != row.get("expected_route"):
            failures.append([
                row.get("id", "-"), row.get("raw_response", ""),
                row.get("predicted_route") or "无法解析", row.get("expected_route", "-"),
                row.get("error", ""),
            ])
    versions = sorted(path.name for path in (run_dir / "skills").glob("skill_v*.md"))
    return scores, failures[:100], versions
