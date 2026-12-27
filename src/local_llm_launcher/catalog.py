"""Flag catalog loading. Curated flag lists live in data/flags_*.json.

Catalog concept adapted from vllm-cli's argument schema
(https://github.com/Chen-zexi/vllm-cli by Chen-zexi, MIT license).
"""
from __future__ import annotations

import json
import re
import shlex
from functools import lru_cache
from importlib import resources
from typing import Any, Dict

GGUF_ENGINES = ("llamacpp", "ikllama")
ENGINES = ("vllm", *GGUF_ENGINES, "sglang", "tgi", "exllamav3", "strata", "ninfer", "tensorfold")

_IK_UNSUPPORTED = {"cache_reuse", "cuda_allreduce", "no_mmproj", "slots", "lazy_mode",
                   "n_cpu_ffn", "no_chat_input_special", "spec_draft_n_max", "spec_draft_n_min",
                   "spec_draft_p_min", "no_kv_offload"}
_IK_OVERRIDES = {
    "n_gpu_layers": {"flag": "--gpu-layers"},
    "split_mode": {"choices": [None, "layer", "graph", "none"],
                   "help": "Choose layer to give each card whole layers. Try graph to share the work within a layer, or none to use just one card."},
    "jinja": {"default": False, "help": "Turn this on for tools so the engine can format messages using the model's chat template."},
    "color": {"type": "bool", "default": False, "help": "Turn this on to add color to terminal messages. Leave it off for plain logs."},
    "ctx_shift": {"type": "choice", "default": None, "choices": [None, "on", "off", "auto"]},
    "spec_draft_model": {"flag": "--model-draft"},
    "spec_draft_ngl": {"flag": "--gpu-layers-draft"},
}
_IK_FLAGS = [
    {"key": "mtmd_flash_attn", "flag": "--mtmd-flash-attn", "label": "Flash attention for images and audio",
     "type": "choice", "default": None, "choices": [None, "on", "off"], "category": "advanced", "advanced": True,
     "help": "Leave this on automatic. If an image or audio model fails while reading media, try off. This setting leaves text processing alone."},
]

# Keys shared by multiple engines appear in the same place. A new, unlisted
# option stays discoverable in Advanced settings.
_SECTIONS = {
    "Everyday settings": (
        "ctx_size", "max_model_len", "context_length", "max_total_tokens", "max_input_tokens", "max_seq_len",
        "n_gpu_layers", "gpu_memory_utilization", "mem_fraction_static", "num_shard", "tensor_parallel_size",
        "cache_size", "temp", "port"),
    "Memory and speed": (
        "parallel", "max_num_seqs", "max_running_requests", "max_concurrent_requests", "cuda_memory_fraction",
        "flash_attn", "cache_mode", "kv_cache_dtype", "cache_type_k", "cache_type_v", "threads",
        "enable_prefix_caching", "cache_reuse", "enable_chunked_prefill", "chunked_prefill_size", "batch_size",
        "ubatch_size", "max_num_batched_tokens", "max_batch_prefill_tokens", "max_batch_total_tokens",
        "cpu_offload_gb", "kv_offloading_size", "sparse_kv_sysmem_layers", "no_kv_offload",
        "release_weight_page_cache", "weight_loader_drop_cache_after_load"),
    "Chat and model behavior": (
        "system_prompt", "system_prompt_file", "reasoning_parser", "reasoning", "reasoning_effort",
        "reasoning_budget", "reasoning_format", "tool_call_parser", "enable_auto_tool_choice", "jinja", "ctx_shift",
        "language_model_only", "no_mmproj", "disable_multimodal", "enable_multimodal",
        "mtmd_flash_attn", "no_chat_input_special"),
    "Connections and access": ("alias", "served_model_name", "host", "api_key", "hf_token", "trust_remote_code"),
    "GPU and CPU placement": (
        "device", "device_ids", "tensor_parallel", "tensor_parallel_backend", "split_mode", "tensor_split",
        "main_gpu", "n_cpu_moe", "cpu_moe", "moe_cache_mib", "n_cpu_ffn", "cuda_allreduce", "numa", "numactl_interleave"),
    "Faster replies with draft tokens": (
        "use_mtp", "mtp_draft_max", "spec_draft_model", "spec_draft_ngl", "spec_draft_n_max", "spec_draft_n_min",
        "spec_draft_p_min"),
    "Advanced settings": (
        "dtype", "quantization", "load_format", "enforce_eager", "mlock", "no_mmap", "lazy_mode", "linear_backend",
        "moe_backend", "attention_backend", "grammar_backend", "schedule_policy", "disable_radix_cache",
        "watchdog_minutes", "slots", "color", "extra_args"),
}


def _ordered(flags: list[dict]) -> list[dict]:
    remaining = {f["key"]: f for f in flags}
    ordered = [{**remaining.pop(key), "section": section}
               for section, keys in _SECTIONS.items() for key in keys if key in remaining]
    return ordered + [{**f, "section": "Advanced settings"} for f in remaining.values()]


@lru_cache(maxsize=None)
def load_catalog(engine: str) -> Dict[str, Any]:
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Expected one of {ENGINES}.")
    if engine == "ikllama":
        base = load_catalog("llamacpp")
        flags = [{**flag, **_IK_OVERRIDES.get(flag["key"], {})}
                 for flag in base["flags"] if flag["key"] not in _IK_UNSUPPORTED]
        for flag in flags:
            if flag["key"] in ("ctx_shift", "jinja"):
                flag.pop("negative_flag", None)
            if flag["key"] == "color":
                flag.pop("choices", None)
        return {**base, "engine": engine, "flags": _ordered(flags + _IK_FLAGS)}
    path = resources.files("local_llm_launcher.data") / f"flags_{engine}.json"
    data = json.loads(path.read_text())
    data["flags"] = _ordered(data["flags"])
    return data


def defaults(engine: str) -> Dict[str, Any]:
    """Flat {key: default} for all flags that have a non-None default."""
    return {
        f["key"]: f["default"]
        for f in load_catalog(engine)["flags"]
        if f.get("default") is not None
    }


def safe_launch_config(engine_mode: str, config: Dict[str, Any]):
    """Keep launch inputs, excluding credentials and internal derived fields."""
    engine = "vllm" if engine_mode.startswith("vllm") else engine_mode
    keys = {f["key"] for f in load_catalog(engine)["flags"]}
    keys.add("gguf_file")
    # host is environment-owned: a favorite saved with LAN access on must not reopen the LAN
    # after it is switched off, so a relaunch always follows the current Settings.
    keys.difference_update(("hf_token", "api_key", "host"))
    safe = {k: v for k, v in config.items() if k in keys and not k.startswith("_")}
    error = None
    if config.get("api_key"):
        error = "This launch uses an API key that cannot be saved in Favorites."
    extra = config.get("extra_args")
    if extra:
        try:
            parts = shlex.split(str(extra))
            # Free-form credential flags and credential URLs must never reach saved metadata.
            unsafe = any(re.fullmatch(r"-hft|--(?:hf[-_])?token|--(?:admin[-_])?api[-_]?key(?:[-_]file)?|--(?:password|secret|authorization|credentials?)",
                                   part.split("=", 1)[0], re.I)
                         or re.search(r"://[^/\s]*@", part) for part in parts)
            unsafe = unsafe or any(str(config[k]) in str(extra) for k in ("hf_token", "api_key")
                                   if config.get(k))
        except ValueError:
            unsafe = True
        if unsafe:
            safe.pop("extra_args", None)
            error = "Favorites cannot safely retain these extra arguments. Remove credentials or fix quoting before saving."
    return safe, error
