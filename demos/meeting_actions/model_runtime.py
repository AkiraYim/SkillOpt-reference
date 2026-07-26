from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from skillopt.model import (
    chat_target,
    configure_azure_openai,
    get_token_summary,
    reset_token_tracker,
    set_optimizer_backend,
    set_optimizer_deployment,
    set_reasoning_effort,
    set_target_backend,
    set_target_deployment,
)


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
CONFIG_PATH = PACKAGE_DIR / "config.yaml"
DOTENV_WHITELIST = {
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_AUTH_MODE",
    "OPTIMIZER_AZURE_OPENAI_ENDPOINT",
    "OPTIMIZER_AZURE_OPENAI_API_KEY",
    "OPTIMIZER_AZURE_OPENAI_AUTH_MODE",
    "TARGET_AZURE_OPENAI_ENDPOINT",
    "TARGET_AZURE_OPENAI_API_KEY",
    "TARGET_AZURE_OPENAI_AUTH_MODE",
}
SECRET_KEY_RE = re.compile(r"(api[_-]?key|authorization|bearer|token|secret|password)", re.I)


def load_demo_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError("meeting-actions config must be a mapping")
    return loaded


def load_local_dotenv(path: str | Path | None = None) -> dict[str, str]:
    dotenv_path = Path(path) if path else REPO_ROOT / ".env"
    if not dotenv_path.exists():
        return {}
    loaded: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in DOTENV_WHITELIST:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def configure_models(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_demo_config()
    load_local_dotenv()
    model_cfg = cfg.get("model", {})
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
    auth_mode = os.environ.get("AZURE_OPENAI_AUTH_MODE", "openai_compatible").strip()
    if not endpoint:
        raise ValueError("模型 endpoint 未配置")
    if not api_key:
        raise ValueError("模型 API Key 未配置")

    configure_azure_openai(
        endpoint=endpoint,
        api_key=api_key,
        auth_mode=auth_mode or "openai_compatible",
        optimizer_endpoint=os.environ.get("OPTIMIZER_AZURE_OPENAI_ENDPOINT") or None,
        optimizer_api_key=os.environ.get("OPTIMIZER_AZURE_OPENAI_API_KEY") or None,
        optimizer_auth_mode=os.environ.get("OPTIMIZER_AZURE_OPENAI_AUTH_MODE") or None,
        target_endpoint=os.environ.get("TARGET_AZURE_OPENAI_ENDPOINT") or None,
        target_api_key=os.environ.get("TARGET_AZURE_OPENAI_API_KEY") or None,
        target_auth_mode=os.environ.get("TARGET_AZURE_OPENAI_AUTH_MODE") or None,
    )
    set_optimizer_backend(str(model_cfg.get("optimizer_backend", "openai_chat")))
    set_target_backend(str(model_cfg.get("target_backend", "openai_chat")))
    set_optimizer_deployment(str(model_cfg.get("optimizer", "deepseek-v4-flash")))
    set_target_deployment(str(model_cfg.get("target", "deepseek-v4-flash")))
    reasoning_effort = str(model_cfg.get("reasoning_effort", "")).strip().lower() or None
    set_reasoning_effort(reasoning_effort)
    return {
        "endpoint_configured": True,
        "auth_mode": auth_mode or "openai_compatible",
        "optimizer_model": str(model_cfg.get("optimizer", "deepseek-v4-flash")),
        "target_model": str(model_cfg.get("target", "deepseek-v4-flash")),
        "reasoning_effort": reasoning_effort or "服务端默认值",
        "temperature": "服务端默认值",
    }


def sanitize_error(error: BaseException | str) -> dict[str, Any]:
    text = str(error)
    for key in DOTENV_WHITELIST:
        value = os.environ.get(key, "")
        if not value:
            continue
        if SECRET_KEY_RE.search(key) or "KEY" in key:
            text = text.replace(value, "<redacted>")
        elif "ENDPOINT" in key:
            text = text.replace(value, "<endpoint>")
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer <redacted>", text)
    text = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "<redacted>", text)
    lower = text.lower()
    if "401" in lower or "unauthorized" in lower or "authentication" in lower:
        error_type = "authentication"
    elif "402" in lower or "quota" in lower or "insufficient" in lower or "余额" in lower:
        error_type = "quota"
    elif "429" in lower or "rate limit" in lower:
        error_type = "rate_limit"
    elif "timeout" in lower or "timed out" in lower:
        error_type = "timeout"
    elif "connection" in lower or "connect" in lower:
        error_type = "connection"
    elif "model" in lower and ("not found" in lower or "不存在" in lower):
        error_type = "model_not_found"
    else:
        error_type = type(error).__name__ if isinstance(error, BaseException) else "runtime_error"
    return {"type": error_type, "message": text[:800]}


def preflight(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_demo_config()
    model_name = str(cfg.get("model", {}).get("target", "deepseek-v4-flash"))
    result: dict[str, Any] = {
        "endpoint_configured": False,
        "reachable": False,
        "model_callable": False,
        "model": model_name,
        "error_type": None,
    }
    try:
        configure_models(cfg)
        result["endpoint_configured"] = True
        reset_token_tracker()
        response, usage = chat_target(
            system="Return only the requested JSON.",
            user='Return exactly {"ok":true}.',
            max_completion_tokens=256,
            retries=1,
            stage="preflight",
            timeout=int(cfg.get("demo", {}).get("request_timeout_seconds", 60)),
        )
        result["reachable"] = True
        result["model_callable"] = bool(str(response).strip())
        result["usage"] = usage
    except Exception as exc:  # noqa: BLE001
        safe = sanitize_error(exc)
        result["error_type"] = safe["type"]
        result["error_message"] = safe["message"]
    return result


def token_summary() -> dict[str, Any]:
    return get_token_summary()
