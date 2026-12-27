"""Command builder for SGLang (pip-installed).

SGLang is a high-performance serving framework with RadixAttention prefix
caching and structured generation.  Launch command:
    python -m sglang.launch_server --model-path <repo_id> --host 127.0.0.1 --port 30000
"""
from __future__ import annotations

import sys
from typing import Any, Dict

from ._args import build_args_and_env
from .placement import normalize_device_ids, validate, wrap


def build(model: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    validate("sglang", config)
    if config.get("api_key") or any(arg in ("--api-key", "--admin-api-key") or
                                    arg.startswith(("--api-key=", "--admin-api-key="))
                                    for arg in str(config.get("extra_args") or "").split()):
        raise ValueError("SGLang API keys appear in its logs. Use a trusted local connection or external authentication.")
    cfg = {k: v for k, v in config.items() if k != "host"}
    # Old favorites can still use the tool names removed in SGLang 1.0.
    if cfg.get("tool_call_parser") in ("qwen25", "glm45"):
        cfg["tool_call_parser"] = {"qwen25": "qwen", "glm45": "glm"}[cfg["tool_call_parser"]]
    cfg["device_ids"] = normalize_device_ids(config.get("device_ids"))
    flags, env, extra = build_args_and_env("sglang", cfg)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    port = int(config.get("port", 30000))
    host = str(config.get("host") or "127.0.0.1").strip()
    argv = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model["repo_id"],
        "--host", host,
    ] + flags + extra
    return {
        "argv": wrap(argv, config),
        "env": env,
        "port": port,
        "health_url": f"http://127.0.0.1:{port}/health",
    }
