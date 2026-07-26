from __future__ import annotations

import argparse
import json
import sys

from .model_runtime import sanitize_error
from .service import MeetingActionService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SkillOpt 会议真实待办筛选 Demo")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("new")
    for name in ("baseline", "optimize", "gate", "continue", "final-test", "status", "cancel"):
        child = sub.add_parser(name)
        child.add_argument("--run-id", required=True)
    run_all = sub.add_parser("run-all")
    run_all.add_argument("--run-id", required=True)
    run_all.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    sub.add_parser("latest")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    service = MeetingActionService()
    try:
        if args.command == "preflight":
            result = service.preflight()
        elif args.command == "new":
            result = service.create_run().to_dict()
        elif args.command == "latest":
            state = service.load_latest_run()
            result = state.to_dict() if state else None
        elif args.command == "baseline":
            result = service.run_baseline(args.run_id).to_dict()
        elif args.command == "optimize":
            result = service.optimize(args.run_id).to_dict()
        elif args.command == "gate":
            result = service.run_gate(args.run_id).to_dict()
        elif args.command == "continue":
            result = service.continue_round(args.run_id).to_dict()
        elif args.command == "final-test":
            result = service.run_final_test(args.run_id).to_dict()
        elif args.command == "status":
            result = service.load_state(args.run_id).to_dict()
        elif args.command == "cancel":
            result = service.cancel(args.run_id).to_dict()
        else:
            result = service.run_all(args.run_id, rounds=args.rounds).to_dict()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": sanitize_error(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
