from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParseResult:
    json_valid: bool
    schema_valid: bool
    selected_lines: list[int]
    failure_reason: str | None = None
    parsed: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_selected_lines(raw_response: str, line_count: int) -> ParseResult:
    raw = str(raw_response or "").strip()
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return ParseResult(False, False, [], "invalid_json")

    if not isinstance(parsed, dict):
        return ParseResult(True, False, [], "response_not_object", parsed)
    if set(parsed) != {"selected_lines"}:
        reason = "missing_selected_lines" if "selected_lines" not in parsed else "extra_field"
        return ParseResult(True, False, [], reason, parsed)
    values = parsed["selected_lines"]
    if not isinstance(values, list):
        return ParseResult(True, False, [], "selected_lines_not_list", parsed)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        return ParseResult(True, False, [], "non_integer_line", parsed)
    if len(values) != len(set(values)):
        sanitized = list(dict.fromkeys(value for value in values if 1 <= value <= line_count))
        return ParseResult(True, False, sanitized, "duplicate_line", parsed)
    if any(value < 1 or value > line_count for value in values):
        sanitized = [value for value in values if 1 <= value <= line_count]
        return ParseResult(True, False, sanitized, "line_out_of_range", parsed)
    return ParseResult(True, True, list(values), None, parsed)


def score_prediction(parse: ParseResult, gold_lines: list[int]) -> dict[str, Any]:
    gold = set(gold_lines)
    predicted = set(parse.selected_lines)
    false_positive = sorted(predicted - gold)
    false_negative = sorted(gold - predicted)

    if not parse.schema_valid:
        precision = recall = f1 = 0.0
        exact = False
        failure_reason = parse.failure_reason
    else:
        true_positive = len(predicted & gold)
        precision = true_positive / len(predicted) if predicted else 0.0
        recall = true_positive / len(gold) if gold else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        exact = predicted == gold
        if exact:
            failure_reason = None
        elif false_positive and false_negative:
            failure_reason = "false_positive_and_negative"
        elif false_positive:
            failure_reason = "false_positive"
        else:
            failure_reason = "false_negative"

    return {
        "hard": 1 if exact else 0,
        "soft": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "exact_match": exact,
        "json_valid": parse.json_valid,
        "schema_valid": parse.schema_valid,
        "predicted_lines": sorted(predicted),
        "gold_lines": sorted(gold),
        "false_positive_lines": false_positive,
        "false_negative_lines": false_negative,
        "failure_reason": failure_reason,
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if not n:
        return {
            "count": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "exact_match": 0.0,
            "json_valid_rate": 0.0,
            "schema_valid_rate": 0.0,
            "model_error_rate": 0.0,
        }

    def mean(key: str) -> float:
        return round(sum(float(row.get(key, 0.0) or 0.0) for row in results) / n, 6)

    failure_counts: dict[str, int] = {}
    for row in results:
        reason = row.get("failure_reason")
        if reason:
            failure_counts[str(reason)] = failure_counts.get(str(reason), 0) + 1

    return {
        "count": n,
        "precision": mean("precision"),
        "recall": mean("recall"),
        "f1": mean("f1"),
        "exact_match": mean("hard"),
        "json_valid_rate": mean("json_valid"),
        "schema_valid_rate": mean("schema_valid"),
        "model_error_rate": round(
            sum(1 for row in results if row.get("model_error")) / n, 6
        ),
        "failure_counts": failure_counts,
    }

