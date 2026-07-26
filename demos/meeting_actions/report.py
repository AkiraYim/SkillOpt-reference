from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .state import atomic_write_json, atomic_write_text


COLORS = {
    "correct": "#dcfce7",
    "false_positive": "#fee2e2",
    "false_negative": "#fef3c7",
    "irrelevant": "#f3f4f6",
    "selected": "#dbeafe",
}


def highlighted_sentences(result: dict[str, Any], *, has_gold: bool = True) -> str:
    predicted = set(result.get("predicted_lines", []))
    gold = set(result.get("gold_lines", []))
    rows: list[str] = []
    for index, line in enumerate(result.get("sentences", []), start=1):
        if not has_gold and index in predicted:
            kind = "selected"
        elif index in predicted and index in gold:
            kind = "correct"
        elif index in predicted:
            kind = "false_positive"
        elif index in gold:
            kind = "false_negative"
        else:
            kind = "irrelevant"
        rows.append(
            f'<div style="background:{COLORS[kind]};padding:7px 10px;margin:3px 0;'
            f'border-radius:4px;font-family:Arial,\"Microsoft YaHei\",sans-serif">'
            f'<span style="color:#64748b">{index}.</span> {html.escape(str(line))}</div>'
        )
    return "".join(rows)


def build_final_report(
    *,
    run_id: str,
    state: dict[str, Any],
    v0_summary: dict[str, Any],
    best_summary: dict[str, Any],
    best_version: str,
    v0_results: list[dict[str, Any]],
    best_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "best_version": best_version,
        "gate_result": state.get("gate_result"),
        "metrics": {"v0": v0_summary, "best": best_summary},
        "usage": state.get("usage", {}),
        "timing": state.get("timing", {}),
        "examples": {
            "v0": v0_results[:3],
            "best": best_results[:3],
        },
    }


def write_final_report(out_dir: Path, report: dict[str, Any]) -> None:
    atomic_write_json(out_dir / "report.json", report)
    metrics = report["metrics"]
    md = (
        f"# 会议纪要真实待办筛选实验\n\n"
        f"- Run ID：`{report['run_id']}`\n"
        f"- Best Skill：`{report['best_version']}`\n\n"
        "| 版本 | Precision | Recall | F1 | Exact Match | JSON Valid |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        f"| v0 | {metrics['v0']['precision']:.3f} | {metrics['v0']['recall']:.3f} | "
        f"{metrics['v0']['f1']:.3f} | {metrics['v0']['exact_match']:.3f} | "
        f"{metrics['v0']['json_valid_rate']:.3f} |\n"
        f"| best | {metrics['best']['precision']:.3f} | {metrics['best']['recall']:.3f} | "
        f"{metrics['best']['f1']:.3f} | {metrics['best']['exact_match']:.3f} | "
        f"{metrics['best']['json_valid_rate']:.3f} |\n"
    )
    atomic_write_text(out_dir / "report.md", md)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
