"""Serve local ExLlamaV3 models through a preinstalled TabbyAPI checkout."""
from pathlib import Path
import re

from ._args import build_args_and_env
from ..hardware import tabbyapi_python


def build(model: dict, config: dict, tabbyapi_path: str) -> dict:
    root = Path(tabbyapi_path).absolute()
    python = tabbyapi_python(root)
    if python is None:
        raise ValueError("Choose a TabbyAPI checkout with an installed Python environment in Settings.")
    path = Path(model["path"]).absolute()
    if model.get("format") != "safetensors" or not path.is_dir():
        raise ValueError("ExLlamaV3 requires a local safetensors model folder, such as an EXL3 checkpoint.")
    if str(model.get("quant") or "").lower() in {"exl2", "exllamav2"}:
        raise ValueError("Choose an EXL3 checkpoint for ExLlamaV3.")
    if config.get("host") not in (None, "", "127.0.0.1"):
        raise ValueError("Launcher-managed TabbyAPI listens on IPv4 loopback only.")
    if config.get("extra_args"):
        raise ValueError("Use the ExLlamaV3 launch settings to configure TabbyAPI.")
    context = config.get("max_seq_len")
    cache = config.get("cache_size")
    if context is not None and (type(context) is not int or context == 0 or context < -1):
        raise ValueError("Context tokens must be a positive integer or -1.")
    if cache is not None and (type(cache) is not int or cache < 256 or cache % 256 or
                              (context is not None and cache < context)):
        raise ValueError("Cache tokens must be a multiple of 256 and at least as large as the context.")
    mode = config.get("cache_mode")
    if mode and (not isinstance(mode, str) or not re.fullmatch(r"(?:FP16|Q[468]|[2-8],[2-8])", mode, re.I)):
        raise ValueError("Cache precision must be FP16, Q4, Q6, Q8, or K,V bit widths from 2 to 8.")
    if config.get("tensor_parallel") not in (None, "true", "false"):
        raise ValueError("Tensor parallel must be true, false, or automatic.")
    if config.get("tensor_parallel_backend") not in (None, "native", "nccl"):
        raise ValueError("Choose the native or NCCL tensor parallel backend.")
    layers = config.get("sparse_kv_sysmem_layers")
    if layers is not None and (type(layers) is not int or layers < 0):
        raise ValueError("Sparse cache layers must be a whole number of zero or more.")
    port = config.get("port", 5000)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Port must be from 1 to 65535.")
    flags, env, _ = build_args_and_env("exllamav3", {**config, "port": port,
                                                   "cache_mode": mode.upper() if mode else None})
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    argv = [str(python), str(root / "main.py"), "--model-dir", str(path.parent),
            "--model-name", path.name, "--backend", "exllamav3", "--host", "127.0.0.1",
            "--disable-auth", "true", "--log-auth-keys", "false",
            "--disable-fetch-requests", "true", "--allowed-origins", "http://127.0.0.1",
            "--api-servers", "oai", *flags]
    return {"argv": argv, "env": env, "port": port, "cwd": str(root),
            "health_url": f"http://127.0.0.1:{port}/health"}
