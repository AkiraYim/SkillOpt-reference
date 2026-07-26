from __future__ import annotations

import argparse
import sys

from .model_runtime import sanitize_error
from .service import MeetingActionService


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--action",
        required=True,
        choices=("baseline", "optimize", "gate", "continue", "final-test"),
    )
    args = parser.parse_args()
    service = MeetingActionService()
    dispatch = {
        "baseline": service.run_baseline,
        "optimize": service.optimize,
        "gate": service.run_gate,
        "continue": service.continue_round,
        "final-test": service.run_final_test,
    }
    print(f"[{args.action}] started")
    try:
        dispatch[args.action](args.run_id)
    except Exception as exc:  # noqa: BLE001
        print(f"[{args.action}] failed: {sanitize_error(exc)}", file=sys.stderr)
        return 1
    print(f"[{args.action}] finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
