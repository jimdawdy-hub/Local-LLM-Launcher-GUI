"""Memory estimates for download choices and reversible changes on Launch."""
from __future__ import annotations

import re

from . import advisor, discovery, downloads

_DOWNLOAD_CONTEXT = 8192
_TGI_REPLY_RESERVE = 512
_CONTEXT = {"llamacpp": "ctx_size", "vllm": "max_model_len", "sglang": "context_length", "tgi": "max_total_tokens"}
_REQUESTS = {"llamacpp": "parallel", "vllm": "max_num_seqs", "sglang": "max_running_requests"}


def _known(report: dict) -> bool:
    budget = report["budget"]
    return (not budget.get("fit_unknown") and budget.get("pct") is not None
            and budget["available_gb"] > 0 and budget["needed_gb"] > 0
            and (report["overall"]["level"] != "red" or report["overall"].get("override", False)))


def _snapshot_size(sizes: dict[str, int]) -> int:
    """Count one top-level checkpoint. Without an index, skip ambiguous or partial sets."""
    weights = {n: s for n, s in sizes.items() if "/" not in n and n.endswith(".safetensors")}
    weights = {n: s for n, s in weights.items() if n.startswith("consolidated")} or weights
    if not weights or any(not size or size < 0 for size in weights.values()):
        return 0
    name = next(iter(weights))
    split = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", name)
    if split:
        prefix, part, count = split.groups()
        if len(weights) != int(count) or any(
            f"{prefix}-{i:0{len(part)}d}-of-{count}.safetensors" not in weights
            for i in range(1, len(weights) + 1)
        ):
            return 0
    elif len(weights) != 1 or name.startswith(("adapter", "mmproj", "lora")):
        return 0
    return sum(weights.values())


def add_download_estimates(repo: dict, hw: dict, mode: str) -> None:
    """Use the existing Hub listing only. Never open remote names as local files."""
    engine = "vllm" if mode.startswith("vllm") else mode
    gguf = repo["is_gguf"]
    if engine not in _CONTEXT or gguf != (engine == "llamacpp"):
        return
    sizes = {f["filename"]: f["size_bytes"] for f in repo["files"]}
    config = {_CONTEXT[engine]: _DOWNLOAD_CONTEXT}
    if engine in _REQUESTS:
        config[_REQUESTS[engine]] = 1
    if engine in ("vllm", "sglang"):
        config["tensor_parallel_size"] = max(1, len(advisor._selected_gpus(hw, config)))
    for choice in repo["gguf_files"] if gguf else [repo]:
        if gguf:
            name = choice["filename"]
            if choice.get("companion") or choice.get("missing_parts") or name.startswith("ngram/"):
                continue
            # A nonzero set total can still hide a shard with an unknown size.
            sources, missing = downloads._resolve_gguf_set(repo["repo_id"], name, sizes.keys())
            if missing or any(not sizes.get(n) or sizes[n] < 0 for n in sources.values()):
                choice["size_unknown"] = True
                continue
            size = choice["size_bytes"]
        else:
            size = _snapshot_size(sizes)
        if not size or size <= 0:
            continue
        model = {"repo_id": repo["repo_id"], "format": "gguf" if gguf else "safetensors",
                 "size_bytes": size, "param_count_b": discovery.guess_param_count_b(repo["repo_id"])}
        report = advisor.advise(engine, model, config, hw)
        if _known(report):
            budget = report["budget"]
            repo["memory_estimate"] = {"engine": mode, "context": _DOWNLOAD_CONTEXT,
                                       "available_gb": budget["available_gb"], "basis": budget["basis"]}
            choice["fit"] = {"level": report["overall"]["level"], "needed_gb": budget["needed_gb"]}


def memory_suggestion(report: dict, model: dict, config: dict, hw: dict) -> dict | None:
    """Prefer one chat over a shorter window if it actually saves memory."""
    engine = report["engine"]
    if engine not in _CONTEXT or not model.get("size_bytes") or not _known(report):
        return None
    budget = report["budget"]
    if budget["needed_gb"] <= 0.75 * budget["available_gb"]:
        return None
    effective = report["effective_config"]
    requests = _REQUESTS.get(engine)
    context = _CONTEXT[engine]
    candidates = []
    if requests and effective.get(requests) != 1:
        candidates.append((requests, 1))
    current = int(effective.get(context) or 0)
    shorter = max(512, current // 1024 * 512)
    if engine == "tgi":
        shorter = max(shorter, int(effective.get("max_input_tokens") or 0) + _TGI_REPLY_RESERVE)
    if shorter < current:
        candidates.append((context, shorter))
    for key, value in candidates:
        preview = advisor.advise(engine, model, {**config, key: value}, hw)
        if _known(preview) and preview["budget"]["needed_gb"] < budget["needed_gb"]:
            return {"key": key, "before": effective.get(key), "value": value, "context": key == context,
                    "needed_gb": preview["budget"]["needed_gb"], "level": preview["overall"]["level"]}
    return None
