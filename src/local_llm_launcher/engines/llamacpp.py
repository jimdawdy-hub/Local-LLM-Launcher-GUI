"""Command builder for llama.cpp's llama-server."""
from __future__ import annotations

import os
import csv
import tempfile
from typing import Any, Dict

from ._args import build_args_and_env
from .mtp import is_head
from .placement import validate, wrap
from .. import catalog, cli_options, hardware
from ..discovery import gguf_companion


def pick_gguf_path(model: Dict[str, Any], config: Dict[str, Any]) -> str:
    files = model.get("gguf_files") or []
    wanted = config.get("gguf_file")
    if wanted and gguf_companion(wanted):
        raise ValueError("Choose the main model GGUF file. A draft or image projector cannot run by itself.")
    if wanted:
        for f in files:
            if f["filename"] == wanted:
                return f["path"]
    if files:
        models = [f for f in files if not gguf_companion(f["filename"])]
        if not models:
            raise ValueError("Download the main model GGUF file before starting its draft or image projector.")
        return next((f["path"] for f in models if not is_head(f["filename"])), models[0]["path"])
    return model["path"]


def unsupported_server_options(config: Dict[str, Any], binary: str) -> Dict[str, str]:
    selected = [key for key in ('system_prompt', 'system_prompt_file', 'color', 'no_chat_input_special')
                if config.get(key)]
    if not selected:
        return {}
    support = hardware.llama_capabilities(binary).get('server_options', {})
    messages = {}
    for key in selected:
        if support.get(key) is False:
            message = f"The selected llama-server does not accept --{key.replace('_', '-')}. Leave this launch setting empty."
            if key.startswith('system_prompt'):
                message += ' Set system instructions in your chat client.'
            messages[key] = message
    return messages


def build(model: Dict[str, Any], config: Dict[str, Any], binary: str = "llama-server",
          engine: str = "llamacpp") -> Dict[str, Any]:
    if "context_shift" in config and "ctx_shift" not in config:
        config = {**config, "ctx_shift": config["context_shift"]}
    validate(engine, config)
    unsupported = unsupported_server_options(config, binary)
    if unsupported:
        raise ValueError(' '.join(unsupported.values()))
    if config.get("cuda_allreduce") not in (None, "nccl", "internal"):
        raise ValueError("CUDA AllReduce must be automatic, nccl, or internal")
    cfg = {k: v for k, v in config.items() if k not in ("gguf_file", "host", "context_shift")}
    api_key = cfg.pop("api_key", None)
    if engine == "ikllama":
        if model.get("format") != "gguf" and not model.get("gguf_files"):
            raise ValueError("ik_llama.cpp requires a GGUF model.")
        if isinstance(cfg.get("ctx_shift"), bool):
            cfg["ctx_shift"] = "on" if cfg["ctx_shift"] else "off"
        if isinstance(cfg.get("color"), str):
            cfg["color"] = cfg["color"] == "on"
        known = {option["flag"] for option in cli_options.installed_options(engine, binary)}
        unsupported = [flag["flag"] for flag in catalog.load_catalog(engine)["flags"]
                       if flag.get("flag") and cfg.get(flag["key"]) not in (None, "", False)
                       and known and flag["flag"] not in known]
        if unsupported:
            raise ValueError("The selected ik_llama.cpp build does not advertise: " + ", ".join(unsupported))
    loading = []
    if (cfg.get("no_mmap") or cfg.get("mlock")) and hardware.llama_capabilities(binary)["load_mode"]:
        no_mmap, mlock = cfg.pop("no_mmap", False), cfg.pop("mlock", False)
        loading = ["--load-mode", "mlock" if no_mmap and mlock else "none" if no_mmap else "mmap+mlock"]
    flags, env, extra = build_args_and_env(engine, cfg)
    # Match nvidia-smi's PCI bus ordering so CUDA0, CUDA1, ... correspond to GPU 0, GPU 1, ...
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    port = int(config.get("port", 8080))
    raw_host = config.get("host")
    host = "127.0.0.1" if raw_host is None else str(raw_host).strip()
    # Prebuilt llama.cpp releases ship their shared libraries next to the binary;
    # without LD_LIBRARY_PATH pointing there, the server can't start.
    if os.sep in binary:
        bindir = os.path.dirname(os.path.abspath(binary))
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bindir}:{existing}" if existing else bindir
    argv = [binary, "-m", pick_gguf_path(model, config)]
    if host:
        argv.extend(["--host", host])
    key_file = None
    if api_key:
        if not isinstance(api_key, str) or any(c in api_key for c in "\r\n\0"):
            raise ValueError("API keys must be single-line text.")
        try:
            keys = next(csv.reader([api_key], strict=True)) if engine == "llamacpp" else [api_key]
        except csv.Error as exc:
            raise ValueError("Enter a comma-separated list of valid llama.cpp API keys.") from exc
        if any(key.startswith("#") for key in keys) and engine == "llamacpp":
            raise ValueError("llama.cpp API keys cannot begin with a hash.")
        fd, key_file = tempfile.mkstemp(prefix="llml-key-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write("".join(f"{key}\n" for key in keys if key))
        except OSError:
            os.unlink(key_file)
            raise
        argv.extend(["--api-key-file", key_file])
    argv += flags + loading + list(config.get("_mtp_args") or ()) + extra
    return {
        "argv": wrap(argv, config),
        "env": env,
        "port": port,
        "health_url": f"http://127.0.0.1:{port}/health",
        "api_key_file": key_file,
    }
