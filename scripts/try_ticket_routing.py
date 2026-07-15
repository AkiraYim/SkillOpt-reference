#!/usr/bin/env python3
"""Route one synthetic ticket with a specified Skill document."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticket", required=True)
    parser.add_argument("--skill", required=True)
    args = parser.parse_args()
    load_dotenv()
    if not os.getenv("AZURE_OPENAI_ENDPOINT") or not os.getenv("AZURE_OPENAI_API_KEY"):
        print(json.dumps({"error": "本地 .env 缺少模型连接配置"}, ensure_ascii=False))
        return 2

    from skillopt.envs.ticket_routing.rollout import _parse_route, build_target_prompt
    from skillopt.model import configure_azure_openai, set_target_backend, set_target_deployment, chat_target

    configure_azure_openai(auth_mode="openai_compatible")
    set_target_backend("openai_chat")
    set_target_deployment("deepseek-v4-flash")
    skill_path = Path(args.skill)
    try:
        skill = skill_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        skill = skill_path.read_text(encoding="gb18030")
    raw, _usage = chat_target(
        system=build_target_prompt(skill),
        user=f"工单：{args.ticket}",
        max_completion_tokens=300,
        retries=2,
        stage="ticket_routing_try",
    )
    print(json.dumps({"route": _parse_route(raw), "raw_response": raw}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
