"""Command builder for vLLM via the official Docker image (vllm/vllm-openai).

The container always serves on port 8000 internally; we map the requested host
port onto it. `--ipc=host` is required or multiprocess workers can hang.
"""
from __future__ import annotations

import os
import tempfile
import uuid
from typing import Any, Dict

from ._args import build_args_and_env
from .placement import normalize_device_ids, validate

IMAGE = "vllm/vllm-openai:latest"
HF_CACHE = os.path.expanduser("~/.cache/huggingface")


def _write_env_file(env: Dict[str, str]) -> str:
    if any("\n" in value or "\r" in value or "\0" in value for value in env.values()):
        raise ValueError("Tokens and API keys must be single-line values.")
    """Write env vars to a temp file for Docker --env-file (avoids ps exposure)."""
    fd, path = tempfile.mkstemp(prefix="llml-env-", suffix=".env")
    with os.fdopen(fd, "w") as f:
        for k, v in env.items():
            f.write(f"{k}={v}\n")
    return path


def build(model: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    validate("vllm-docker", config)
    # Build vLLM flags with the *container* port, not the host port.
    container_cfg = {k: v for k, v in config.items() if k != "host"}
    host_port = int(config.get("port", 8000))
    container_cfg["port"] = 8000
    flags, env, extra = build_args_and_env("vllm", container_cfg)

    container_name = f"llml-{uuid.uuid4().hex[:8]}"
    device_ids = normalize_device_ids(config.get("device_ids"))
    gpus = f'"device={device_ids}"' if device_ids is not None else "all"
    raw_host = config.get("host")
    host = "127.0.0.1" if raw_host is None else str(raw_host).strip()

    argv = [
        "docker", "run", "--rm",
        "--name", container_name,
        "--gpus", gpus,
        "-p", f"{host}:{host_port}:8000" if host else f"{host_port}:8000",
        "-v", f"{HF_CACHE}:/root/.cache/huggingface",
        "--ipc=host",
    ]
    # Some NVIDIA Container Toolkit setups expose UVM in the container but do
    # not grant access to its device cgroup. CUDA then fails with error 999 even
    # though nvidia-smi can see the GPU. An explicit mapping grants that access.
    if os.path.exists("/dev/nvidia-uvm"):
        argv.append("--device=/dev/nvidia-uvm")

    # Pass secrets via --env-file instead of -e to avoid exposing them in ps output.
    secret_env = {}
    non_secret_env = {}
    for var, value in env.items():
        if var == "CUDA_VISIBLE_DEVICES":
            continue  # GPU selection handled by --gpus above
        if "TOKEN" in var.upper() or "KEY" in var.upper() or "SECRET" in var.upper():
            secret_env[var] = value
        else:
            non_secret_env[var] = value
    env_file = _write_env_file(secret_env) if secret_env else None
    if env_file:
        argv.extend(["--env-file", env_file])
    for var, value in non_secret_env.items():
        argv.extend(["-e", f"{var}={value}"])

    argv.append(IMAGE)
    argv.extend(["--model", model["repo_id"], "--host", "0.0.0.0"] + flags
                + list(config.get("_mtp_args") or ()) + extra)

    return {
        "argv": argv,
        "env": {},
        "port": host_port,
        "health_url": f"http://127.0.0.1:{host_port}/health",
        "container_name": container_name,
        "env_file": env_file,
    }
