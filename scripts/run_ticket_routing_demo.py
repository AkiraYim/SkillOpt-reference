#!/usr/bin/env python3
"""Run one real SkillOpt ticket-routing optimization round."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    preflight = subprocess.run([sys.executable, "scripts/preflight_ticket_routing.py"], cwd=ROOT)
    if preflight.returncode:
        return preflight.returncode
    return subprocess.run(
        [sys.executable, "scripts/train.py", "--config", "configs/ticket_routing/default.yaml"],
        cwd=ROOT,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
