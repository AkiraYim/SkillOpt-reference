#!/usr/bin/env python3
"""Validate the local OpenAI-compatible connection for the ticket-routing demo.

This script intentionally never prints credentials or request headers.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL = "deepseek-v4-flash"


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def safe_endpoint(endpoint: str) -> str:
    parsed = urlparse(endpoint)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip().rstrip("/")
    api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    if not endpoint or not api_key:
        print("预检失败：请先在本地 .env 设置 AZURE_OPENAI_ENDPOINT 和 AZURE_OPENAI_API_KEY。")
        return 2
    parsed = urlparse(endpoint)
    if not parsed.scheme or not parsed.netloc or not parsed.path.rstrip("/").endswith("/v1"):
        print("预检失败：AZURE_OPENAI_ENDPOINT 必须是 OpenAI-compatible 的完整 /v1 基地址。")
        return 2

    try:
        from openai import OpenAI

        client = OpenAI(base_url=endpoint, api_key=api_key, timeout=30.0)
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "回复 OK"}],
            max_tokens=1,
            temperature=0,
        )
    except Exception as exc:  # noqa: BLE001 - concise, secret-free diagnostics
        print(f"预检失败：无法调用模型（{type(exc).__name__}）。endpoint={safe_endpoint(endpoint)}")
        return 1

    print(f"预检通过：{MODEL} 可通过 {safe_endpoint(endpoint)} 调用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
