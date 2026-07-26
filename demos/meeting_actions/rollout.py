from __future__ import annotations

import json
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

from skillopt.model import chat_target

from .evaluation import parse_selected_lines, score_prediction, summarize_results
from .model_runtime import sanitize_error


ChatFunction = Callable[..., tuple[str, dict[str, Any]]]


class CancelledError(RuntimeError):
    pass


class ModelCallError(RuntimeError):
    def __init__(self, safe_error: dict[str, Any]) -> None:
        super().__init__(safe_error.get("message", "model call failed"))
        self.safe_error = safe_error


def build_target_prompts(item: dict[str, Any], skill_content: str) -> tuple[str, str]:
    numbered_sentences = "\n".join(
        f"{index}. {line}" for index, line in enumerate(item["sentences"], start=1)
    )
    system = skill_content.strip()
    user = (
        "请根据当前 Skill，从以下会议记录中筛选会后仍需执行的真实待办。\n\n"
        f"{numbered_sentences}\n\n"
        '只输出：{"selected_lines":[整数行号列表]}'
    )
    return system, user


def build_reference_text(item: dict[str, Any]) -> str:
    reference = item["reference"]
    return json.dumps(
        {
            "gold_lines": reference["gold_lines"],
            "action_summary": reference["action_summary"],
            "decision_basis": reference["decision_basis"],
            "line_roles": reference["line_roles"],
        },
        ensure_ascii=False,
        indent=2,
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def run_one(
    item: dict[str, Any],
    skill_content: str,
    prediction_dir: Path,
    *,
    skill_version: str,
    chat_fn: ChatFunction = chat_target,
    timeout_seconds: int = 60,
    transient_retries: int = 2,
    retry_backoff_seconds: float = 1.0,
) -> dict[str, Any]:
    item_id = str(item["id"])
    item_dir = prediction_dir / item_id
    result_path = item_dir / "result.json"
    if result_path.exists():
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("schema_valid"):
            return cached

    system, user = build_target_prompts(item, skill_content)
    item_dir.mkdir(parents=True, exist_ok=True)
    (item_dir / "target_system_prompt.txt").write_text(system, encoding="utf-8")
    (item_dir / "target_user_prompt.txt").write_text(user, encoding="utf-8")
    started = time.perf_counter()
    retryable_types = {"timeout", "rate_limit", "connection"}
    max_attempts = 1 + max(0, int(transient_retries))
    retry_errors: list[dict[str, Any]] = []
    raw = ""
    usage: dict[str, Any] = {}
    for attempt in range(1, max_attempts + 1):
        try:
            raw, usage = chat_fn(
                system=system,
                user=user,
                max_completion_tokens=2048,
                retries=1,
                stage="target",
                timeout=timeout_seconds,
            )
            break
        except Exception as exc:  # noqa: BLE001
            safe = sanitize_error(exc)
            retry_errors.append({"attempt": attempt, **safe})
            if safe["type"] in retryable_types and attempt < max_attempts:
                delay = min(
                    max(0.0, float(retry_backoff_seconds)) * (2 ** (attempt - 1)),
                    5.0,
                )
                if delay:
                    time.sleep(delay)
                continue
            error_result = {
                "id": item_id,
                "task_type": item.get("task_type", "meeting_actions"),
                "task_description": "筛选会议记录中的真实待办",
                "skill_version": skill_version,
                "model_error": safe,
                "attempts": attempt,
                "retry_errors": retry_errors,
                "failure_reason": "model_call_error",
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            }
            _write_json(item_dir / "error.json", error_result)
            raise ModelCallError(safe) from exc

    raw = str(raw or "")
    parse = parse_selected_lines(raw, len(item["sentences"]))
    score = score_prediction(parse, item["reference"]["gold_lines"])
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    result = {
        "id": item_id,
        "task_type": item.get("task_type", "meeting_actions"),
        "task_description": "筛选会议记录中的真实待办",
        "skill_version": skill_version,
        "raw_response": raw,
        "parsed_response": parse.parsed,
        **score,
        "latency_ms": latency_ms,
        "usage": usage,
        "attempts": attempt,
        "retry_errors": retry_errors,
        "reference_text": build_reference_text(item),
        "target_system_prompt": system,
        "target_user_prompt": user,
        "sentences": item["sentences"],
        "line_roles": item["reference"]["line_roles"],
        "n_turns": 1,
    }
    conversation = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": raw},
    ]
    # The official reflection reader currently opens conversation.json with
    # the Windows locale encoding. ASCII-escaped JSON remains portable while
    # decoding back to the original Chinese content.
    (item_dir / "conversation.json").write_text(
        json.dumps(conversation, ensure_ascii=True, indent=2),
        encoding="ascii",
    )
    (item_dir / "raw_response.txt").write_text(raw, encoding="utf-8")
    _write_json(result_path, result)
    return result


def run_batch(
    items: list[dict[str, Any]],
    skill_content: str,
    out_dir: str | Path,
    *,
    skill_version: str,
    chat_fn: ChatFunction = chat_target,
    timeout_seconds: int = 60,
    transient_retries: int = 2,
    retry_backoff_seconds: float = 1.0,
    cancel_check: Callable[[], bool] | None = None,
    consecutive_parse_failure_limit: int = 3,
    target_workers: int = 1,
) -> list[dict[str, Any]]:
    root = Path(out_dir)
    prediction_dir = root / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(target_workers), len(items) or 1))
    indexed_results: dict[int, dict[str, Any]] = {}
    consecutive_parse_failures = 0
    next_to_check = 0
    next_to_submit = 0
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="meeting-actions-target")
    pending: dict[Future, int] = {}

    def submit_one(index: int) -> None:
        if cancel_check and cancel_check():
            raise CancelledError("任务已请求停止")
        pending[
            executor.submit(
                run_one,
                items[index],
                skill_content,
                prediction_dir,
                skill_version=skill_version,
                chat_fn=chat_fn,
                timeout_seconds=timeout_seconds,
                transient_retries=transient_retries,
                retry_backoff_seconds=retry_backoff_seconds,
            )
        ] = index

    try:
        while next_to_submit < len(items) and len(pending) < workers:
            submit_one(next_to_submit)
            next_to_submit += 1

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                index = pending.pop(future)
                indexed_results[index] = future.result()

            while next_to_check in indexed_results:
                result = indexed_results[next_to_check]
                if result.get("schema_valid"):
                    consecutive_parse_failures = 0
                else:
                    consecutive_parse_failures += 1
                    if consecutive_parse_failures >= consecutive_parse_failure_limit:
                        partial = [indexed_results[index] for index in sorted(indexed_results)]
                        _write_json(root / "partial_results.json", partial)
                        raise RuntimeError("模型连续返回无法解析的待办筛选 JSON，阶段已停止")
                next_to_check += 1

            while next_to_submit < len(items) and len(pending) < workers:
                submit_one(next_to_submit)
                next_to_submit += 1
    except Exception:
        for future in pending:
            future.cancel()
        partial = [indexed_results[index] for index in sorted(indexed_results)]
        if partial:
            _write_json(root / "partial_results.json", partial)
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    results = [indexed_results[index] for index in range(len(items))]
    _write_json(root / "results.json", results)
    _write_json(root / "summary.json", summarize_results(results))
    return results
