from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from skillopt.envs.ticket_routing.catalog import CATEGORIES
from skillopt.model import chat_target


class TicketRoutingServiceError(RuntimeError):
    """A target service failure that should stop the current paid run."""


def _parse_route(raw: str) -> str | None:
    text = str(raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    for candidate in (text, re.search(r"\{[\s\S]*?\}", text).group(0) if re.search(r"\{[\s\S]*?\}", text) else ""):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        route = str(parsed.get("route", "")).strip()
        if route in CATEGORIES:
            return route
    return None


def build_target_prompt(skill_content: str) -> str:
    labels = "\n".join(f"- {code}: {name}" for code, name in CATEGORIES.items())
    return (
        "你是工单路由 Agent。只依据当前 Skill 和工单文本选择一个固定路由。\n\n"
        f"固定路由：\n{labels}\n\n"
        f"当前 Skill：\n{skill_content}\n\n"
        "严格只返回 JSON，例如 {\"route\":\"refund\"}。"
    )


def _rollout_one(item: dict, skill_content: str, predictions_dir: Path, max_completion_tokens: int) -> dict:
    item_dir = predictions_dir / str(item["id"])
    item_dir.mkdir(parents=True, exist_ok=True)
    system = build_target_prompt(skill_content)
    user = f"工单：{item['ticket']}"
    started = time.perf_counter()
    try:
        raw_response, usage = chat_target(
            system=system,
            user=user,
            max_completion_tokens=max_completion_tokens,
            retries=2,
            stage="ticket_routing_target",
        )
        error = ""
    except Exception as exc:  # noqa: BLE001 - 记录外部服务错误并由训练器停止
        raw_response, usage, error = "", {}, f"target 调用失败：{type(exc).__name__}: {exc}"
    elapsed = round(time.perf_counter() - started, 3)
    predicted = _parse_route(raw_response) if not error else None
    expected = item["expected_route"]
    hard = int(predicted == expected)
    soft = 1.0 if hard else (0.25 if predicted in CATEGORIES else 0.0)
    fail_reason = "" if hard else (
        error or f"期望路由为 {expected}，实际路由为 {predicted or '无法解析'}"
    )
    conversation = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": raw_response},
    ]
    (item_dir / "conversation.json").write_text(json.dumps(conversation, ensure_ascii=False, indent=2), encoding="utf-8")
    (item_dir / "target_system_prompt.txt").write_text(system, encoding="utf-8")
    (item_dir / "result.json").write_text(json.dumps({
        "id": item["id"], "predicted_route": predicted, "expected_route": expected,
        "raw_response": raw_response, "usage": usage, "elapsed_seconds": elapsed, "error": error,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if error:
        # Artifacts above are intentionally written first for diagnosis.  Let
        # the trainer stop instead of turning an endpoint/quota failure into a
        # misleading optimization signal.
        raise TicketRoutingServiceError(error)
    return {
        "id": str(item["id"]), "task_type": item["task_type"], "task_description": item["ticket"],
        "question": item["ticket"], "predicted_answer": predicted or "", "expected_route": expected,
        "raw_response": raw_response, "hard": hard, "soft": soft, "fail_reason": fail_reason,
        "n_turns": 1, "elapsed_seconds": elapsed, "target_system_prompt": system,
    }


def run_batch(items: list[dict], out_root: str, skill_content: str, workers: int, max_completion_tokens: int) -> list[dict]:
    predictions_dir = Path(out_root) / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    max_workers = max(1, min(int(workers), 2))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit only one low-concurrency wave at a time. If a quota or API
        # error occurs, no later tickets are sent and the persisted artifacts
        # identify the failing request.
        for start in range(0, len(items), max_workers):
            futures = [
                executor.submit(_rollout_one, item, skill_content, predictions_dir, max_completion_tokens)
                for item in items[start:start + max_workers]
            ]
            for future in as_completed(futures):
                results.append(future.result())
    return sorted(results, key=lambda row: row["id"])
