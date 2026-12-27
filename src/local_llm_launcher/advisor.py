"""The advisor: rates overall model fit and every flag red/yellow/green for the
user's actual hardware, with plain-English explanations.

Heuristics informed by real-world failure modes on consumer GPUs (CUDA/NCCL
overhead, display "tax" on the GPU driving monitors, KV-cache starvation) and by
vllm-cli's configuration model (https://github.com/Chen-zexi/vllm-cli, MIT).

All inputs are plain dicts in the JSON shapes produced by Hardware.to_dict()
and LocalModel.to_dict().
"""
from __future__ import annotations

import re
import struct
from typing import Any, Dict, List, Optional

from . import catalog
from .discovery import encoder_weight_bytes
from .engines import alternatives
from .engines.llamacpp import pick_gguf_path, unsupported_server_options
from .engines.mtp import _gguf, is_head
from .engines.placement import parse_device_ids, validate

GB = 1024**3
MB = 1024**2

# Memory vLLM/torch needs per GPU outside its managed pool (CUDA context, NCCL).
CUDA_OVERHEAD_GB = 1.7
# Temporary allocation headroom needed per GPU while weights stream in.
LOAD_BUFFER_GB = 1.3
# Working buffer inside the pool for activations/compile scratch.
WORKING_BUFFER_GB = 1.0
# Per-GPU activation/compile allowance inside the managed pool, before KV cache.
VLLM_WORKING_SET_PER_GPU_GB = 1.8
# Approximate per-GPU compute buffer: an f16 attention-mask row per micro-batch
# token, activation scratch, and an f16 layer copy when reading quantized KV.
# Actual allocation depends on architecture, backend and engine version.
_MASK_BYTES = 2
_ACTIVATION_BYTES_PER_UBATCH_TOKEN = 0.25 * MB
_FULL_PRECISION = {"f32", "f16", "bf16"}
# llama-server opens this many conversation slots unless --parallel says otherwise;
# they share one KV cache, but each keeps its own recurrent state and sliding window.
LLAMA_DEFAULT_SLOTS = 4
# Fraction of Apple unified memory it is sensible to give the model.
APPLE_USABLE_FRACTION = 0.75
# Fraction of system RAM usable for CPU-only inference.
CPU_RAM_FRACTION = 0.8

GREEN, YELLOW, RED = "green", "yellow", "red"
_RANK = {GREEN: 0, YELLOW: 1, RED: 2}

# SGLang and vLLM spell some parser names differently.
_REASONING_FAMILIES = [
    (re.compile(pattern, re.I), vllm, sglang)
    for pattern, vllm, sglang in (
        (r"qwen[-_]?4(?!\d|exp)", "qwen4", "qwen4"),
        (r"qwen[-_]?3(?!\d)", "qwen3", "qwen3"),
        (r"deepseek[-_]?r1(?!\d)", "deepseek_r1", "deepseek-r1"),
        (r"deepseek[-_]?v4[._-]?1(?!\d)", "deepseek_v41", "deepseek-v41"),
        (r"deepseek[-_]?v4(?!\d)", "deepseek_v4", "deepseek-v4"),
        (r"gemma[-_]?4(?!\d)", "gemma4", "gemma4"),
        (r"step[-_]?5(?!\d)", "step5", "step5"),
        (r"inkling[-_]?2(?!\d)", "inkling", "inkling"),
        (r"kimi[-_]?k3(?!\d)", "kimi_k3", "kimi_k3"),
        (r"(?:^|[/_-])ergo(?:$|[/_-])", "ergo", "ergo"),
    )
]


def _text_config(config: dict) -> dict:
    text = config.get("text_config")
    return {**config, **text} if isinstance(text, dict) else config


def _kv_mb_per_token_heuristic(param_b: Optional[float]) -> float:
    """Rough KV-cache cost when the model config is unavailable (e.g. GGUF)."""
    if param_b is None:
        return 0.125
    if param_b < 4:
        return 0.05
    if param_b < 10:
        return 0.125
    if param_b < 34:
        return 0.16
    return 0.2


def estimate_kv_gb(
    config: Dict[str, Any],
    param_b: Optional[float],
    max_len: int,
    seqs: int = 1,
    dtype_bytes: float = 2.0,
) -> float:
    """Estimate KV-cache size. Uses the model's config.json when available."""
    config = _text_config(config)
    layers = config.get("num_hidden_layers")
    kv_heads = config.get("num_key_value_heads") or config.get("num_attention_heads")
    head_dim = config.get("head_dim")
    if head_dim is None and config.get("hidden_size") and config.get("num_attention_heads"):
        head_dim = config["hidden_size"] / config["num_attention_heads"]
    if layers and kv_heads and head_dim:
        per_token = 2 * layers * kv_heads * head_dim * dtype_bytes  # K and V
        return per_token * max_len * max(seqs, 1) / GB
    return _kv_mb_per_token_heuristic(param_b) * (dtype_bytes / 2.0) * max_len * max(seqs, 1) * MB / GB


# Bytes per stored value for llama.cpp's KV-cache types (block formats include their scales).
_CACHE_TYPE_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32,
                     "q4_1": 20 / 32, "q5_0": 22 / 32, "q5_1": 24 / 32, "iq4_nl": 18 / 32}


def _gguf_cache(path: str, ctx: int, cache_k: str, cache_v: str, ubatch: int = 512,
                slots: int = 1, unified: bool = False, mtp: bool = False) -> Optional[Dict[str, float]]:
    """Bytes of llama.cpp's per-model caches from the GGUF header, or None when unreadable.

    Returns `kv` (attention cache), `recurrent` (the fixed-size running state of
    Mamba-style layers, one copy per conversation slot) and `widest_kv` (the largest
    single layer's K+V at f16, which flash attention copies when the cache is quantized).

    Counts only the layers that keep a KV cache: hybrid models such as Qwen3.5/3.6
    keep one every `full_attention_interval` layers (a recurrent state in the rest),
    MTP and KV-sharing layers keep none, and per-layer head counts of 0 mark layers
    without attention. Sliding-window layers (Gemma) keep the window for every slot
    sharing the cache, plus one micro-batch, padded to 256 tokens.

    With `mtp`, size the draft-MTP context's cache instead: llama.cpp gives it the
    same context length, holding only the MTP (nextn) layers.
    """
    try:
        meta = _gguf(path)[0]
    except (OSError, ValueError, struct.error, UnicodeError, MemoryError, RecursionError, OverflowError):
        return None
    arch = meta.get("general.architecture")

    def number(key: str) -> Optional[int]:
        value = meta.get(f"{arch}.{key}")
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    blocks = number("block_count")
    if not blocks:
        return None
    nextn = number("nextn_predict_layers") or 0
    if mtp:
        cached = range(blocks - nextn, blocks)
    else:
        cached = range(blocks - nextn - (number("attention.shared_kv_layers") or 0))
    if not cached:
        return {"kv": 0.0, "recurrent": 0.0, "widest_kv": 0.0} if mtp else None

    def per_layer(key: str) -> Optional[List[Any]]:
        value = meta.get(f"{arch}.{key}")
        if isinstance(value, tuple):
            return list(value) if len(value) >= cached[-1] + 1 else None
        return [number(key)] * blocks if number(key) else None

    heads = per_layer("attention.head_count")
    if f"{arch}.attention.head_count_kv" in meta:
        kv_heads = per_layer("attention.head_count_kv")
    else:
        kv_heads = heads  # absent means every query head has its own KV head
    embed = number("embedding_length")
    swa = per_layer("attention.sliding_window_pattern") or [False] * blocks
    window = number("attention.sliding_window")
    interval = None if mtp else number("full_attention_interval")
    if kv_heads is None:
        return None
    # Mamba-style state per layer and slot, kept in f32: the convolution's last
    # (kernel - 1) inputs plus the state matrix (llama.cpp's n_embd_r / n_embd_s).
    state, inner = number("ssm.state_size"), number("ssm.inner_size")
    if state and inner:
        conv = ((number("ssm.conv_kernel") or 1) - 1) * (inner + 2 * (number("ssm.group_count") or 0) * state)
        state_bytes = 4 * (conv + state * inner)
    else:
        state_bytes = 0
    kv = recurrent = widest = 0.0
    for i in cached:
        if (interval and (i + 1) % interval) or not kv_heads[i]:
            recurrent += state_bytes
            continue
        sliding = bool(swa[i]) and window
        default_len = embed // heads[i] if embed and heads and heads[i] else None
        key_len = (sliding and number("attention.key_length_swa")) or number("attention.key_length") or default_len
        value_len = (sliding and number("attention.value_length_swa")) or number("attention.value_length") or key_len
        if not key_len or not value_len:
            return None
        if sliding:
            tokens = min(ctx, window * (slots if unified else 1) + ubatch)
            tokens = -(-tokens // 256) * 256
        else:
            tokens = ctx
        kv += tokens * kv_heads[i] * (key_len * _CACHE_TYPE_BYTES.get(cache_k, 2.0)
                                      + value_len * _CACHE_TYPE_BYTES.get(cache_v, 2.0))
        widest = max(widest, tokens * kv_heads[i] * (key_len + value_len) * 2.0)
    return {"kv": kv, "recurrent": recurrent * (0 if mtp else max(slots, 1)), "widest_kv": widest}


def _gguf_kv_gb(path: str, ctx: int, cache_k: str, cache_v: str, ubatch: int = 512,
                mtp: bool = False) -> Optional[float]:
    """llama.cpp's KV-cache size in GB for one conversation slot, or None when unreadable."""
    cache = _gguf_cache(path, ctx, cache_k, cache_v, ubatch, mtp=mtp)
    return cache["kv"] / GB if cache else None


def _compute_bytes(ctx: int, ubatch: int, widest_kv: float = 0.0) -> float:
    """llama.cpp's working buffer on one card (see the calibration note at the top)."""
    return ubatch * (_MASK_BYTES * ctx + _ACTIVATION_BYTES_PER_UBATCH_TOKEN) + widest_kv


def _llamacpp_buffers(path: str, cfg: Dict[str, Any], devices: int = 1,
                      head: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, float]]:
    """Bytes llama-server allocates beyond the weights, from the GGUF header, or None.

    `kv` and `recurrent` are the caches, `compute` the working buffers of every card,
    and `mtp` the draft-MTP context: its own f16 cache (llama.cpp's draft cache type
    defaults to f16 whatever the main cache uses), a second copy of the recurrent
    state, and a working buffer on one card. A separate MTP head file (`head`, a
    gguf_files entry) adds its weights and cache instead.
    """
    ctx = int(cfg.get("ctx_size", 8192))
    ubatch = int(cfg.get("ubatch_size") or 512)
    cache_k, cache_v = str(cfg.get("cache_type_k", "f16")), str(cfg.get("cache_type_v", "f16"))
    parallel = int(cfg.get("parallel") or 0)
    slots = parallel if parallel > 0 else LLAMA_DEFAULT_SLOTS
    cache = _gguf_cache(path, ctx, cache_k, cache_v, ubatch, slots=slots, unified=parallel <= 0)
    if cache is None:
        return None
    quantized = not {cache_k, cache_v} <= _FULL_PRECISION
    widest = cache["widest_kv"] if quantized and str(cfg.get("flash_attn", "auto")) != "off" else 0.0
    mtp = 0.0
    if cfg.get("use_mtp") or "draft-mtp" in str(cfg.get("extra_args") or ""):
        if head:
            draft = _gguf_cache(head["path"], ctx, "f16", "f16", ubatch)
            mtp = head["size_bytes"] + (draft["kv"] if draft else 0.0)
        else:
            draft = _gguf_cache(path, ctx, "f16", "f16", ubatch, mtp=True)
            mtp = draft["kv"] + cache["recurrent"] if draft and draft["kv"] else 0.0
        if mtp:
            mtp += _compute_bytes(ctx, ubatch)
    return {"kv": cache["kv"], "recurrent": cache["recurrent"],
            "compute": devices * _compute_bytes(ctx, ubatch, widest), "mtp": mtp}


def _mtp_head(model: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A separate MTP head file next to the model (gemma's mtp-*.gguf), if any."""
    files = model.get("gguf_files") or []
    main = pick_gguf_path(model, cfg) if files else None
    # A model file can itself match the "mtp-" head rule (e.g. "...-MTP-MID-HIGH.gguf").
    heads = [f for f in files if is_head(f["filename"]) and f["path"] != main]
    return heads[0] if heads else None


def _gguf_weights_bytes(model: Dict[str, Any], cfg: Dict[str, Any]) -> int:
    """Size of the GGUF llama-server will load (every split of it), not the whole repo."""
    files = model.get("gguf_files") or []
    if not files:
        return model["size_bytes"]
    path = pick_gguf_path(model, cfg)
    split = re.search(r"-\d{5}-of-(\d{5})\.gguf$", path)
    if split:
        part = re.compile(re.escape(path[:split.start()]) + r"-\d{5}-of-" + split[1] + r"\.gguf$")
        chosen = [f for f in files if part.fullmatch(f["path"])]
    else:
        chosen = [f for f in files if f["path"] == path]
    return sum(f["size_bytes"] for f in chosen) or model["size_bytes"]


def _selected_gpus(hw: Dict[str, Any], config: Dict[str, Any]) -> List[Dict[str, Any]]:
    gpus = hw.get("gpus") or []
    raw = config.get("device_ids")
    if raw is None or not str(raw).strip():
        raw = hw.get("cuda_visible_devices")  # what a native server inherits
    try:
        wanted = parse_device_ids(raw)
    except ValueError:
        return gpus
    picked = [g for g in gpus if g["index"] in (wanted or ())]
    return picked or gpus


class _Report:
    def __init__(self) -> None:
        self.flags: Dict[str, Dict[str, Optional[str]]] = {}
        self.blockers: List[str] = []
        self.details: List[str] = []
        self.min_level: Optional[str] = None  # floor for the overall verdict

    def escalate(self, level: str, detail: str) -> None:
        self.details.append(detail)
        if self.min_level is None or _RANK[level] > _RANK[self.min_level]:
            self.min_level = level

    def flag(self, key: str, level: str, message: Optional[str] = None) -> None:
        existing = self.flags.get(key)
        if existing and _RANK[existing["level"]] >= _RANK[level]:
            return
        self.flags[key] = {"level": level, "message": message}


def _advise_parsers(engine: str, model: dict, cfg: dict, rep: _Report) -> None:
    metadata = _text_config(model.get("config") or {})
    names = [metadata.get("model_type"), model.get("repo_id")]
    sglang = engine == "sglang"
    detected = next((sg if sglang else vl for name in names if isinstance(name, str)
                     for pattern, vl, sg in _REASONING_FAMILIES if pattern.search(name)), None)
    chosen = cfg.get("reasoning_parser")
    tool = cfg.get("tool_call_parser")
    if sglang and detected == "ergo":
        for key in ("reasoning_parser", "tool_call_parser", "quantization"):
            if cfg.get(key):
                rep.flag(key, YELLOW, "Leave this unset for Amazon Ergo. SGLang reads its special tokens and compression format directly.")
        return
    if sglang and detected == "qwen4" and not cfg.get("trust_remote_code"):
        rep.flag("trust_remote_code", YELLOW,
                 "Qwen4 can use the publisher's code to read text. Leave this off unless you trust that code and need the native tokenizer.")
    if detected == "inkling" and sglang and tool not in (None, "", "auto", "inkling2"):
        rep.flag("tool_call_parser", YELLOW, "For Inkling 2, use 'inkling2' for tools and 'inkling' for thinking.")
    if sglang and (chosen == "auto" or (chosen == "qwen3-thinking" and detected == "qwen3")):
        return
    if chosen and detected and chosen != detected:
        rep.flag("reasoning_parser", RED,
                 f"This looks like a '{detected}' model. The '{chosen}' format can prevent startup. "
                 f"Choose '{detected}' or clear the setting.")
    elif chosen and not detected:
        rep.flag("reasoning_parser", YELLOW,
                 f"Could not confirm that this model uses '{chosen}'. Clear the setting if the server fails to start.")
    elif detected and not chosen:
        choice = f"'auto' or '{detected}'" if sglang else f"'{detected}'"
        rep.flag("reasoning_parser", YELLOW,
                 f"If thinking appears in the reply, try {choice} to send it separately. Check that your engine supports this format.")


def _merged_config(engine: str, config: Dict[str, Any]) -> Dict[str, Any]:
    merged = catalog.defaults(engine)
    merged.update({k: v for k, v in config.items() if v is not None})
    return merged


# --------------------------------------------------------------------------- vLLM

def _advise_vllm(model: Dict[str, Any], cfg: Dict[str, Any], hw: Dict[str, Any], rep: _Report) -> Dict[str, Any]:
    gpus = _selected_gpus(hw, cfg)
    weights_gb = model["size_bytes"] / GB
    # Text-only mode skips the image/audio encoder, so leave its weights out.
    skipped_encoder_gb = 0.0
    if model.get("multimodal") and cfg.get("language_model_only"):
        skipped_encoder_gb = encoder_weight_bytes(model["path"]) / GB
        weights_gb -= skipped_encoder_gb

    # Hard blockers first.
    if model.get("format") == "gguf":
        rep.blockers.append(
            "This is a GGUF file — vLLM does not load GGUF reliably. Switch the engine to llama.cpp, "
            "which is built for GGUF."
        )
    if hw.get("apple_silicon"):
        rep.blockers.append(
            "vLLM cannot use the GPU in Apple Silicon Macs. Use llama.cpp instead — it supports "
            "Apple's Metal acceleration and will be much faster here."
        )
    elif not gpus:
        rep.blockers.append(
            "vLLM needs an NVIDIA GPU and none was detected. Use llama.cpp, which can run on CPU."
        )

    util = float(cfg.get("gpu_memory_utilization", 0.85))
    tp = int(cfg.get("tensor_parallel_size", 1))
    max_len = int(cfg.get("max_model_len", 8192))
    seqs = int(cfg.get("max_num_seqs", 4))

    # tensor_parallel_size rules
    if gpus:
        if tp > len(gpus):
            rep.flag("tensor_parallel_size", RED,
                     f"You asked to split across {tp} GPUs but only {len(gpus)} are available. "
                     f"Set this to {len(gpus)} or fewer.")
        elif len(gpus) % tp != 0:
            rep.flag("tensor_parallel_size", YELLOW,
                     f"{tp} doesn't divide evenly into your {len(gpus)} GPUs, so some GPUs would sit idle.")

    # Capacity: vLLM claims `util` of each GPU it uses; weights + KV + scratch live in that pool.
    used_gpus = gpus[: max(tp, 1)] if gpus else []
    capacity_gb = sum(g["vram_total_mb"] for g in used_gpus) / 1024 * util
    kv_dtype_bytes = 1.0 if cfg.get("kv_cache_dtype") == "fp8" else 2.0
    # vLLM's KV pool is shared across requests, not pre-reserved per request —
    # cap the multiplier at 2 so "needed" reflects a sane working minimum.
    kv_gb = estimate_kv_gb(model.get("config") or {}, model.get("param_count_b"),
                           max_len, seqs=min(seqs, 2), dtype_bytes=kv_dtype_bytes)
    needed_gb = weights_gb + kv_gb + WORKING_BUFFER_GB

    if gpus and tp < len(gpus) and needed_gb > capacity_gb:
        all_capacity = sum(g["vram_total_mb"] for g in gpus) / 1024 * util
        if needed_gb <= all_capacity:
            rep.flag("tensor_parallel_size", YELLOW,
                     f"This model needs ~{needed_gb:.0f} GB but {tp} GPU(s) only give "
                     f"{capacity_gb:.0f} GB. Set this to {len(gpus)} to use all your GPUs.")

    # gpu_memory_utilization rules — the pre-load headroom check uses FREE memory,
    # which the desktop may be eating into on the GPU driving the monitors.
    if used_gpus:
        worst_free_ratio = min(g["vram_free_mb"] / g["vram_total_mb"] for g in used_gpus)
        if util > worst_free_ratio - 0.005:
            busiest = min(used_gpus, key=lambda g: g["vram_free_mb"] / g["vram_total_mb"])
            in_use = (busiest["vram_total_mb"] - busiest["vram_free_mb"]) / 1024
            rep.flag("gpu_memory_utilization", RED,
                     f"Your desktop and other programs are already using ~{in_use:.1f} GB on GPU "
                     f"{busiest['index']}, so vLLM can't claim {util:.2f} of it — the launch will fail "
                     f"its memory check. Lower this to {max(worst_free_ratio - 0.02, 0.5):.2f} or close "
                     f"GPU-heavy apps (browsers, games).")
        elif util > 0.90 and all(g["vram_total_mb"] <= 24 * 1024 for g in used_gpus):
            rep.flag("gpu_memory_utilization", YELLOW,
                     "Above 0.90 on consumer cards the launch often fails its memory check because "
                     "the driver and desktop need some space. 0.85–0.90 is the safe zone.")

    # quantization override
    if cfg.get("quantization"):
        rep.flag("quantization", YELLOW,
                 "vLLM reads the compression format from the model files automatically, and refuses to "
                 "start if this setting doesn't match exactly. Leave it empty unless a model's "
                 "instructions say otherwise.")

    # cpu offload
    if float(cfg.get("cpu_offload_gb") or 0) > 0:
        rep.flag("cpu_offload_gb", YELLOW,
                 "This makes an oversized model run, but roughly 10x slower — the offloaded part is "
                 "re-sent over the PCIe slot on every word generated. Prefer a smaller or more "
                 "compressed model if one exists.")
    if cfg.get("kv_offloading_size"):
        rep.flag("kv_offloading_size", YELLOW,
                 "Moving old conversation memory to system RAM may allow a longer chat, but responses slow down. The fit estimate below does not credit the offloaded cache.")

    # enforce eager
    if cfg.get("enforce_eager"):
        rep.flag("enforce_eager", YELLOW,
                 "This disables CUDA graphs, which usually cost ~5-10x generation speed. Only keep it "
                 "on if the model fails at the final startup step otherwise.")

    # context above the model's trained limit
    max_pos = _text_config(model.get("config") or {}).get("max_position_embeddings")
    if max_pos and max_len > int(max_pos):
        rep.flag("max_model_len", YELLOW,
                 f"This model was trained for a maximum of {int(max_pos):,} tokens of context. "
                 f"Asking for more usually fails at startup or degrades answers.")

    _advise_parsers("vllm", model, cfg, rep)

    # many simultaneous requests on consumer hardware
    if seqs > 32 and gpus and all(g["vram_total_mb"] <= 24 * 1024 for g in gpus):
        rep.flag("max_num_seqs", YELLOW,
                 "Each simultaneous request reserves conversation memory on the GPU. On consumer "
                 "cards, high values can starve the model of memory. 4-16 is plenty for personal use.")

    if cfg.get("kv_cache_dtype") == "fp8":
        rep.flag("kv_cache_dtype", GREEN,
                 "Good choice for tight fits — this roughly halves conversation memory with little "
                 "quality loss.")

    # Multimodal: skipping the vision/audio encoder frees GPU memory for text-only
    # use. (Real failure: gemma-4-31B's vision tower contributed to a weight-load
    # OOM; --language-model-only avoids loading it.)
    text_only = bool(cfg.get("language_model_only"))
    if model.get("multimodal") and not text_only:
        rep.flag("language_model_only", YELLOW,
                 "This model can also process images/audio, and loading that part uses GPU "
                 "memory. If you only need text chat, turn on Text-only mode to skip it and "
                 "free memory — often the difference between fitting and not.")
    elif model.get("multimodal") and text_only and skipped_encoder_gb:
        rep.flag("language_model_only", GREEN,
                 f"Text-only mode on — the image/audio encoder (~{skipped_encoder_gb:.1f} GB) "
                 "won't be loaded, and the estimate below already leaves it out.")
    elif model.get("multimodal") and text_only:
        rep.flag("language_model_only", GREEN,
                 "Text-only mode on — the image/audio encoder won't be loaded. Its size couldn't "
                 "be read from the model files, so the estimate below still includes it.")

    # Load-time headroom per GPU: total capacity can look fine while one card —
    # usually the one driving the monitors — lacks FREE memory for its share of
    # the weights right now. (Real failure: 31B AWQ at TP=2 OOMed on GPU 0 by
    # ~400 MB because the desktop held ~2 GB there.)
    if used_gpus and not rep.blockers:
        per_gpu_load_gb = weights_gb / max(tp, 1) + CUDA_OVERHEAD_GB + LOAD_BUFFER_GB
        worst = min(used_gpus, key=lambda g: g["vram_free_mb"])
        worst_free_gb = worst["vram_free_mb"] / 1024
        if per_gpu_load_gb > worst_free_gb:
            shortfall = per_gpu_load_gb - worst_free_gb
            held = (worst["vram_total_mb"] - worst["vram_free_mb"]) / 1024
            rep.escalate(
                RED if shortfall > 1.5 else YELLOW,
                f"Loading needs ~{per_gpu_load_gb:.1f} GB free on each card, but GPU "
                f"{worst['index']} has {worst_free_gb:.1f} GB free right now (numbers "
                f"re-checked every few seconds via nvidia-smi). Other programs and the "
                f"graphics driver are holding {held:.1f} GB — on the card driving your "
                f"monitors, the desktop and browser are usually the biggest pieces. "
                f"Close GPU-heavy apps and this should fit; you're about "
                f"{shortfall:.1f} GB short.",
            )

    # KV-cache gate: even when weights fit, the context window's conversation
    # memory (KV cache) must fit in what's left of the per-GPU pool after weights
    # and the activation/compile working set. This is the SECOND gate vLLM checks
    # ("KV cache needed ... larger than the available KV cache memory") and a very
    # common reason a model loads its weights but then refuses to start.
    if used_gpus and not rep.blockers:
        pool_per_gpu = sum(g["vram_total_mb"] for g in used_gpus) / 1024 / len(used_gpus) * util
        weights_per_gpu = weights_gb / max(tp, 1)
        kv_headroom_per_gpu = pool_per_gpu - weights_per_gpu - VLLM_WORKING_SET_PER_GPU_GB
        kv_needed_per_gpu = kv_gb / max(tp, 1)
        if kv_needed_per_gpu > kv_headroom_per_gpu:
            # How much context WOULD fit at this util, rounded down to 512.
            if kv_needed_per_gpu > 0:
                fit_ratio = max(kv_headroom_per_gpu, 0) / kv_needed_per_gpu
                fit_len = int(max_len * fit_ratio) // 512 * 512
            else:
                fit_len = 0
            # Could a higher utilization rescue it? (Only if the card has free room.)
            headroom_for_util = (min(g["vram_free_mb"] for g in used_gpus) / 1024) / \
                (sum(g["vram_total_mb"] for g in used_gpus) / 1024 / len(used_gpus))
            can_raise_util = headroom_for_util > util + 0.02
            tips = []
            if fit_len >= 512:
                tips.append(f"lower the context window to about {fit_len:,}")
            if can_raise_util:
                tips.append(f"raise the GPU memory usage limit toward {min(headroom_for_util - 0.02, 0.95):.2f}")
            if cfg.get("kv_cache_dtype") != "fp8":
                tips.append("set conversation memory compression to fp8")
            tip_text = "; ".join(tips) if tips else "use a smaller model or free GPU memory"
            rep.escalate(
                YELLOW,
                f"The weights fit, but at a {max_len:,}-token context there's only about "
                f"{max(kv_headroom_per_gpu, 0):.1f} GB left per card for conversation memory "
                f"(KV cache) and ~{kv_needed_per_gpu:.1f} GB is needed — so the server would "
                f"load the model and then refuse to start. To fix: {tip_text}.",
            )

    available_gb = capacity_gb
    return {
        "weights_gb": round(weights_gb, 1),
        "kv_cache_gb": round(kv_gb, 1),
        "working_buffer_gb": WORKING_BUFFER_GB,
        "overhead_gb": round(CUDA_OVERHEAD_GB * len(used_gpus), 1),
        "needed_gb": round(needed_gb, 1),
        "available_gb": round(available_gb, 1),
        "basis": f"{len(used_gpus)} GPU(s) x utilization {util:.2f}",
    }


# ----------------------------------------------------------------------- llama.cpp

def _advise_llamacpp(model: Dict[str, Any], cfg: Dict[str, Any], hw: Dict[str, Any], rep: _Report) -> Dict[str, Any]:
    if model.get("format") == "safetensors":
        rep.blockers.append(
            "This model is in safetensors format — llama.cpp only loads GGUF files. Either switch "
            "the engine to vLLM, or download a GGUF version of this model (search for "
            f"'{model.get('repo_id', '')} GGUF')."
        )

    gpus = hw.get("gpus") or []
    apple = hw.get("apple_silicon")
    ngl = int(cfg.get("n_gpu_layers", 999))
    ctx = int(cfg.get("ctx_size", 8192))
    weights_gb = _gguf_weights_bytes(model, cfg) / GB

    cache_k, cache_v = str(cfg.get("cache_type_k", "f16")), str(cfg.get("cache_type_v", "f16"))
    ubatch = int(cfg.get("ubatch_size") or 512)
    # Each card llama.cpp spreads layers across gets its own working buffer.
    devices = len(gpus) if gpus and ngl > 0 and not apple else 1
    buffers = (_llamacpp_buffers(pick_gguf_path(model, cfg), cfg, devices, _mtp_head(model, cfg))
               if model.get("gguf_files") else None)
    if buffers is None:
        # No readable model header: fall back to a rough guess from the parameter count.
        kv_gb_f16 = estimate_kv_gb(model.get("config") or {}, model.get("param_count_b"), ctx, seqs=1)
        mult = {"f16": 1.0, "bf16": 1.0, "f32": 2.0, "q8_0": 0.5, "q4_0": 0.25}
        kv_gb = kv_gb_f16 * (mult.get(cache_k, 1.0) + mult.get(cache_v, 1.0)) / 2
        recurrent_gb, mtp_gb = 0.0, 0.0
        compute_gb = devices * _compute_bytes(ctx, ubatch) / GB
    else:
        kv_gb, recurrent_gb = buffers["kv"] / GB, buffers["recurrent"] / GB
        compute_gb, mtp_gb = buffers["compute"] / GB, buffers["mtp"] / GB
    needed_gb = weights_gb + kv_gb + recurrent_gb + compute_gb + mtp_gb

    if apple:
        available_gb = float(apple["memory_gb"]) * APPLE_USABLE_FRACTION
        basis = f"unified memory x {APPLE_USABLE_FRACTION:.0%}"
    elif gpus and ngl > 0:
        available_gb = sum(g["vram_total_mb"] for g in gpus) / 1024 - 1.0 * len(gpus)
        basis = f"{len(gpus)} GPU(s) minus driver overhead"
    else:
        available_gb = float(hw.get("ram_gb", 0)) * CPU_RAM_FRACTION
        basis = f"system RAM x {CPU_RAM_FRACTION:.0%}"

    # flag rules
    if gpus and ngl == 0:
        rep.flag("n_gpu_layers", YELLOW,
                 "You have a GPU but this setting puts every layer on the CPU, which is far slower. "
                 "Set it to 999 to use the GPU fully.")
    if gpus and not apple and ngl > 0 and needed_gb > available_gb:
        ram_gb = float(hw.get("ram_gb", 0))
        if weights_gb < ram_gb * CPU_RAM_FRACTION:
            rep.flag("n_gpu_layers", YELLOW,
                     f"The whole model (~{needed_gb:.0f} GB) doesn't fit in GPU memory "
                     f"(~{available_gb:.0f} GB usable). Lower this number to put some layers in RAM — "
                     f"it still runs, just slower. Try reducing until it loads.")

    # llama-server loads an image projector (mmproj file) only through --mmproj or
    # when it downloads the model itself (-hf); the launcher does neither, so the
    # vision part is never loaded and Text-only changes nothing here.
    if model.get("multimodal"):
        rep.flag("no_mmproj", GREEN,
                 "The launcher loads only the main model file, so the image part (the 'mmproj' "
                 "file) is never loaded with llama.cpp, with or without Text-only mode. The "
                 "estimate below leaves it out.")

    if str(cfg.get("cache_type_v", "f16")) in ("q8_0", "q4_0") and str(cfg.get("flash_attn", "auto")) == "off":
        rep.flag("cache_type_v", RED,
                 "Compressing the V cache requires flash attention to be on. Either set flash "
                 "attention to 'auto'/'on', or set this back to f16.")

    threads = cfg.get("threads")
    if threads and int(threads) > int(hw.get("cpu_cores", 1)):
        rep.flag("threads", YELLOW,
                 f"You asked for {threads} threads but this machine has {hw.get('cpu_cores')} CPU "
                 f"cores. More threads than cores makes things slower, not faster.")

    if int(cfg.get("parallel") or 1) > 1:
        rep.flag("parallel", GREEN,
                 f"Heads up: the context window is split between slots, so each of the "
                 f"{cfg.get('parallel')} requests gets {ctx // int(cfg.get('parallel', 1)):,} tokens.")

    if cfg.get("mlock") and weights_gb > float(hw.get("ram_gb", 0)) * 0.8:
        rep.flag("mlock", YELLOW,
                 "Locking the model in RAM needs the whole file to fit in memory with room to spare — "
                 "this model is too big for that on this machine.")

    if cfg.get("lazy_mode") == "on" and cfg.get("no_mmap"):
        rep.flag("lazy_mode", RED,
                 "Lazy loading ('on') requires memory mapping (mmap). Turn off 'Copy full model into RAM (no mmap)' "
                 "or set lazy mode to 'auto' or 'off'.")
        rep.blockers.append(
            "Lazy loading ('on') cannot be combined with 'Copy full model into RAM (no mmap)' "
            "because lazy loading relies on memory-mapped files."
        )

    if (cfg.get("moe_cache_mib") or 0) > 0 and not (cfg.get("cpu_moe") or (cfg.get("n_cpu_moe") or 0) > 0):
        rep.flag("moe_cache_mib", YELLOW,
                 "The MoE GPU cache only applies when MoE experts live on the CPU. Set 'MoE expert layers on CPU' "
                 "(--n-cpu-moe) or 'Keep all MoE experts on CPU' (--cpu-moe) to use it.")

    if ctx > 131072:
        rep.flag("ctx_size", YELLOW,
                 "Very few models support context this long, and conversation memory grows with it. "
                 "Check the model's card before going past 131,072.")

    # --no-kv-offload: KV cache lives in system RAM, not GPU VRAM.
    no_kv = bool(cfg.get("no_kv_offload"))
    if no_kv:
        msg = (
            "HEAVY SPEED PENALTY — the conversation memory will be fetched from system RAM "
            "over the PCIe bus on every generated token. Expect 20–50% slower at moderate "
            "context, and 2× or worse at long context. Only keep this on if the model fits "
            "on the GPU but the KV cache doesn't, and you've already tried compressing "
            "conversation memory (cache-type-k/v set to q8_0 or q4_0)."
        )
        if ctx > 131072:
            msg += (
                " With context above 131K tokens this is the worst-case combination: "
                "attention reads all prior tokens on every word generated, and every read "
                "crosses the PCIe bus. Expect generation speed to drop to a crawl."
            )
        rep.flag("no_kv_offload", RED, msg)

    # When KV is offloaded to system RAM, it doesn't consume GPU VRAM —
    # recalculate needed_gb to reflect only weights + compute buffers on GPU.
    if no_kv:
        needed_gb = weights_gb + compute_gb + mtp_gb  # caches stay in RAM; weights + working buffers

    return {
        "weights_gb": round(weights_gb, 1),
        "kv_cache_gb": 0.0 if no_kv else round(kv_gb, 1),
        "recurrent_state_gb": 0.0 if no_kv else round(recurrent_gb, 1),
        "mtp_gb": round(mtp_gb, 1),
        "working_buffer_gb": round(compute_gb, 1),
        "overhead_gb": 0.0,
        "needed_gb": round(needed_gb, 1),
        "available_gb": round(available_gb, 1),
        "basis": basis,
    }


# ------------------------------------------------------------------------ SGLang

def _advise_sglang(model: Dict[str, Any], cfg: Dict[str, Any], hw: Dict[str, Any], rep: _Report) -> Dict[str, Any]:
    gpus = _selected_gpus(hw, cfg)
    weights_gb = model["size_bytes"] / GB

    if model.get("multimodal") and cfg.get("disable_multimodal"):
        weights_gb -= encoder_weight_bytes(model["path"]) / GB
        rep.flag("disable_multimodal", GREEN, "Text-only mode skips image and audio input. The estimate subtracts only the media files it can identify.")

    # Hard blockers.
    if model.get("format") == "gguf":
        rep.blockers.append(
            "This launcher uses SGLang with Hugging Face model IDs. Choose llama.cpp or "
            "ik_llama.cpp to run this local GGUF file."
        )
    if hw.get("apple_silicon"):
        rep.blockers.append(
            "This launcher's SGLang setup requires NVIDIA hardware. Choose llama.cpp for "
            "Apple's Metal acceleration on this Mac."
        )
    elif not gpus:
        rep.blockers.append(
            "SGLang needs an NVIDIA GPU and none was detected. Use llama.cpp, which can run on CPU."
        )

    util = float(cfg.get("mem_fraction_static", 0.88))
    tp = int(cfg.get("tensor_parallel_size", 1))
    max_len = int(cfg.get("context_length") or _text_config(model.get("config") or {}).get("max_position_embeddings") or 8192)
    seqs = int(cfg.get("max_running_requests", 4))

    # tensor_parallel_size rules
    if gpus:
        if tp > len(gpus):
            rep.flag("tensor_parallel_size", RED,
                     f"You asked to split across {tp} GPUs but only {len(gpus)} are available. "
                     f"Set this to {len(gpus)} or fewer.")
        elif len(gpus) % tp != 0:
            rep.flag("tensor_parallel_size", YELLOW,
                     f"{tp} doesn't divide evenly into your {len(gpus)} GPUs, so some GPUs would sit idle.")

    # Capacity: SGLang claims `util` of each GPU for weights + KV cache pool.
    used_gpus = gpus[: max(tp, 1)] if gpus else []
    capacity_gb = sum(g["vram_total_mb"] for g in used_gpus) / 1024 * util
    kv_dtype_bytes = 1.0 if cfg.get("kv_cache_dtype") and "fp8" in str(cfg.get("kv_cache_dtype")) else 2.0
    kv_gb = estimate_kv_gb(model.get("config") or {}, model.get("param_count_b"),
                           max_len, seqs=min(seqs, 2), dtype_bytes=kv_dtype_bytes)
    needed_gb = weights_gb + kv_gb + WORKING_BUFFER_GB

    if gpus and tp < len(gpus) and needed_gb > capacity_gb:
        all_capacity = sum(g["vram_total_mb"] for g in gpus) / 1024 * util
        if needed_gb <= all_capacity:
            rep.flag("tensor_parallel_size", YELLOW,
                     f"This model needs ~{needed_gb:.0f} GB but {tp} GPU(s) only give "
                     f"{capacity_gb:.0f} GB. Set this to {len(gpus)} to use all your GPUs.")

    # mem_fraction_static rules — check free memory headroom
    if used_gpus:
        worst_free_ratio = min(g["vram_free_mb"] / g["vram_total_mb"] for g in used_gpus)
        if util > worst_free_ratio - 0.005:
            busiest = min(used_gpus, key=lambda g: g["vram_free_mb"] / g["vram_total_mb"])
            in_use = (busiest["vram_total_mb"] - busiest["vram_free_mb"]) / 1024
            rep.flag("mem_fraction_static", RED,
                     f"Your desktop and other programs are already using ~{in_use:.1f} GB on GPU "
                     f"{busiest['index']}, so SGLang can't claim {util:.2f} of it — the launch will fail "
                     f"its memory check. Lower this to {max(worst_free_ratio - 0.02, 0.5):.2f} or close "
                     f"GPU-heavy apps (browsers, games).")
        elif util > 0.90 and all(g["vram_total_mb"] <= 24 * 1024 for g in used_gpus):
            rep.flag("mem_fraction_static", YELLOW,
                     "Above 0.90 on consumer cards the launch often fails its memory check because "
                     "the driver and desktop need some space. 0.85–0.90 is the safe zone.")

    # quantization override
    if cfg.get("quantization"):
        rep.flag("quantization", YELLOW,
                 "SGLang reads the compression format from the model files automatically, and refuses to "
                 "start if this setting doesn't match exactly. Leave it empty unless a model's "
                 "instructions say otherwise.")

    # context above the model's trained limit
    max_pos = _text_config(model.get("config") or {}).get("max_position_embeddings")
    if max_pos and cfg.get("context_length") and int(cfg["context_length"]) > int(max_pos):
        rep.flag("context_length", YELLOW,
                 f"This model was trained for a maximum of {int(max_pos):,} tokens of context. "
                 f"Asking for more usually fails at startup or degrades answers.")

    _advise_parsers("sglang", model, cfg, rep)

    # many simultaneous requests on consumer hardware
    if seqs > 32 and gpus and all(g["vram_total_mb"] <= 24 * 1024 for g in gpus):
        rep.flag("max_running_requests", YELLOW,
                 "Each simultaneous request reserves conversation memory on the GPU. On consumer "
                 "cards, high values can starve the model of memory. 4-16 is plenty for personal use.")

    if cfg.get("kv_cache_dtype") and "fp8" in str(cfg.get("kv_cache_dtype")):
        rep.flag("kv_cache_dtype", GREEN,
                 "Good choice for tight fits — this roughly halves conversation memory with little "
                 "quality loss.")

    if model.get("multimodal") and cfg.get("enable_multimodal"):
        rep.flag("enable_multimodal", GREEN,
                 "Vision/audio support was explicitly requested. Leaving this unset lets SGLang detect the model's capabilities.")

    # Load-time headroom per GPU
    if used_gpus and not rep.blockers:
        per_gpu_load_gb = weights_gb / max(tp, 1) + CUDA_OVERHEAD_GB + LOAD_BUFFER_GB
        worst = min(used_gpus, key=lambda g: g["vram_free_mb"])
        worst_free_gb = worst["vram_free_mb"] / 1024
        if per_gpu_load_gb > worst_free_gb:
            shortfall = per_gpu_load_gb - worst_free_gb
            held = (worst["vram_total_mb"] - worst["vram_free_mb"]) / 1024
            rep.escalate(
                RED if shortfall > 1.5 else YELLOW,
                f"Loading needs ~{per_gpu_load_gb:.1f} GB free on each card, but GPU "
                f"{worst['index']} has {worst_free_gb:.1f} GB free right now (numbers "
                f"re-checked every few seconds via nvidia-smi). Other programs and the "
                f"graphics driver are holding {held:.1f} GB — on the card driving your "
                f"monitors, the desktop and browser are usually the biggest pieces. "
                f"Close GPU-heavy apps and this should fit; you're about "
                f"{shortfall:.1f} GB short.",
            )

    # KV-cache gate
    if used_gpus and not rep.blockers:
        pool_per_gpu = sum(g["vram_total_mb"] for g in used_gpus) / 1024 / len(used_gpus) * util
        weights_per_gpu = weights_gb / max(tp, 1)
        kv_headroom_per_gpu = pool_per_gpu - weights_per_gpu - VLLM_WORKING_SET_PER_GPU_GB
        kv_needed_per_gpu = kv_gb / max(tp, 1)
        if kv_needed_per_gpu > kv_headroom_per_gpu:
            if kv_needed_per_gpu > 0:
                fit_ratio = max(kv_headroom_per_gpu, 0) / kv_needed_per_gpu
                fit_len = int(max_len * fit_ratio) // 512 * 512
            else:
                fit_len = 0
            headroom_for_util = (min(g["vram_free_mb"] for g in used_gpus) / 1024) / \
                (sum(g["vram_total_mb"] for g in used_gpus) / 1024 / len(used_gpus))
            can_raise_util = headroom_for_util > util + 0.02
            tips = []
            if fit_len >= 512:
                tips.append(f"lower the context window to about {fit_len:,}")
            if can_raise_util:
                tips.append(f"raise the GPU memory usage limit toward {min(headroom_for_util - 0.02, 0.95):.2f}")
            if kv_dtype_bytes > 1.0:
                tips.append("set conversation memory compression to fp8")
            tip_text = "; ".join(tips) if tips else "use a smaller model or free GPU memory"
            rep.escalate(
                YELLOW,
                f"The weights fit, but at a {max_len:,}-token context there's only about "
                f"{max(kv_headroom_per_gpu, 0):.1f} GB left per card for conversation memory "
                f"(KV cache) and ~{kv_needed_per_gpu:.1f} GB is needed — so the server would "
                f"load the model and then refuse to start. To fix: {tip_text}.",
            )

    available_gb = capacity_gb
    return {
        "weights_gb": round(weights_gb, 1),
        "kv_cache_gb": round(kv_gb, 1),
        "working_buffer_gb": WORKING_BUFFER_GB,
        "overhead_gb": round(CUDA_OVERHEAD_GB * len(used_gpus), 1),
        "needed_gb": round(needed_gb, 1),
        "available_gb": round(available_gb, 1),
        "basis": f"{len(used_gpus)} GPU(s) x utilization {util:.2f}",
    }


# ----------------------------------------------------------------------------- TGI

def _advise_tgi(model: Dict[str, Any], cfg: Dict[str, Any], hw: Dict[str, Any], rep: _Report) -> Dict[str, Any]:
    gpus = _selected_gpus(hw, cfg)
    if model.get("format") == "gguf":
        rep.blockers.append("TGI needs Hugging Face model files. Choose a safetensors model or use llama.cpp for GGUF.")
    if not gpus:
        rep.blockers.append("The TGI Docker image needs an NVIDIA GPU on this computer.")
    shards = int(cfg.get("num_shard") or len(gpus) or 1)
    if shards > len(gpus) and gpus:
        rep.flag("num_shard", RED, f"Only {len(gpus)} GPU(s) are available. Use {len(gpus)} shards or fewer.")
        rep.blockers.append("TGI cannot use more GPU shards than visible GPUs.")
    context = int(cfg.get("max_total_tokens") or min(_text_config(model.get("config") or {}).get("max_position_embeddings") or 8192, 8192))
    input_limit = cfg.get("max_input_tokens")
    if input_limit is not None and int(input_limit) >= context:
        rep.flag("max_input_tokens", RED, "Prompt limit must be below total tokens so there is room for a reply.")
        rep.blockers.append("TGI requires maximum input tokens below maximum total tokens.")
    fraction = float(cfg.get("cuda_memory_fraction") or 1.0)
    selected = gpus[:shards]
    capacity = sum(min(g["vram_total_mb"] * fraction, g["vram_free_mb"])
                   for g in selected) / 1024
    kv_bytes = 1.0 if cfg.get("kv_cache_dtype") else 2.0
    kv = estimate_kv_gb(model.get("config") or {}, model.get("param_count_b"), context,
                        seqs=1, dtype_bytes=kv_bytes)
    weights = model["size_bytes"] / GB
    needed = weights + kv + WORKING_BUFFER_GB + CUDA_OVERHEAD_GB * len(selected)
    if cfg.get("kv_cache_dtype"):
        rep.flag("kv_cache_dtype", YELLOW, "FP8 cache can save memory, but model and GPU support vary. Check the server log if loading fails.")
    if fraction > 0.9 and selected:
        rep.flag("cuda_memory_fraction", YELLOW, "Leave GPU memory for the desktop and other programs; 0.85–0.90 is usually safer.")
    rep.escalate(YELLOW, "TGI memory figures are rough; the archived upstream project may not support newer model architectures.")
    return {"weights_gb": round(weights, 1), "kv_cache_gb": round(kv, 1),
            "working_buffer_gb": WORKING_BUFFER_GB, "overhead_gb": round(CUDA_OVERHEAD_GB * len(selected), 1),
            "needed_gb": round(needed, 1), "available_gb": round(capacity, 1),
            "basis": f"{len(selected)} GPU(s) x memory fraction {fraction:.2f}"}


# ------------------------------------------------------------------------- public

def advise(engine: str, model: Dict[str, Any], config: Dict[str, Any], hw: Dict[str, Any]) -> Dict[str, Any]:
    """Rate a launch configuration. Returns overall fit, memory budget, per-flag ratings."""
    validate(engine, config, hw.get("numa"))
    cfg = _merged_config(engine, config)
    rep = _Report()

    if engine in alternatives.ENGINES:
        note = {"strata": "Use a trusted Strata run config from Settings.",
                "ninfer": "Use a .ninfer model and supported hardware such as an RTX 5090 or DGX Spark.",
                "tensorfold": "Use a supported local folder with config.json and safetensors weights."}[engine]
        expected = "safetensors" if engine == "tensorfold" else engine
        compatible = model.get("format") == expected
        overall = {"level": YELLOW if compatible else RED,
                   "headline": "Memory use is unknown. Check the server log as it loads." if compatible else note,
                   "details": [note, "Only apps on this computer can connect."] if compatible else []}
        return {"overall": overall, "budget": {"fit_unknown": True, "pct": None}, "flags": {},
                "engine": engine, "effective_config": cfg}

    if engine == "vllm":
        budget = _advise_vllm(model, cfg, hw, rep)
    elif engine in catalog.GGUF_ENGINES:
        binary = hw.get("engines", {}).get(f"{engine}_path") or "llama-server"
        for key, message in unsupported_server_options(config, binary).items():
            rep.flag(key, RED, message)
            rep.blockers.append(message)
        budget = _advise_llamacpp(model, cfg, hw, rep)
        if engine == "llamacpp" and cfg.get("reasoning") != "off" and re.search(
                r"lfm3[-_]omni", model.get("repo_id", ""), re.I):
            rep.flag("reasoning", YELLOW, "LFM3-Omni was trained for direct answers. Choose off so it starts each reply in the expected format.")
    elif engine == "sglang":
        budget = _advise_sglang(model, cfg, hw, rep)
    elif engine == "tgi":
        budget = _advise_tgi(model, cfg, hw, rep)
    elif engine == "exllamav3":
        if model.get("format") != "safetensors" or str(model.get("quant") or "").lower() == "exl2":
            rep.blockers.append("ExLlamaV3 requires supported safetensors weights, such as an EXL3 checkpoint.")
        budget = {"needed_gb": round((model.get("size_bytes") or 0) / GB, 2),
                  "available_gb": round(sum(g.get("vram_free_mb", g.get("vram_total_mb", 0))
                                            for g in hw.get("gpus", [])) / 1024, 2),
                  "basis": "model weights and available VRAM"}
    else:
        raise ValueError(f"Unknown engine '{engine}'")

    custom = bool(config.get("extra_args")) or (engine == "vllm" and bool(config.get("kv_offloading_size"))) or engine in ("ikllama", "exllamav3") or (engine == "llamacpp" and (
        any(config.get(k) is not None for k in ("device", "tensor_split", "main_gpu"))
        or config.get("split_mode") in ("none", "row", "tensor")
        or config.get("cpu_moe") or (config.get("n_cpu_moe") or 0) > 0
        or (config.get("n_cpu_ffn") or 0) > 0 or bool(config.get("spec_draft_model"))))
    if engine == "llamacpp":
        if config.get("cpu_moe") or config.get("n_cpu_moe", 0):
            rep.flag("n_cpu_moe", YELLOW, "CPU expert offload saves GPU memory but uses RAM and may reduce speed. Exact expert sizes are unknown; lower N leaves more experts on the GPU.")
        if (config.get("n_cpu_ffn") or 0) > 0:
            rep.flag("n_cpu_ffn", YELLOW, "CPU FFN offload saves GPU memory on supported models (such as Qwen3.5) by keeping feed-forward layers in RAM, at the cost of generation speed.")
        if config.get("spec_draft_model"):
            rep.flag("spec_draft_model", YELLOW, "A speculative draft model uses additional memory that isn't included in the main model's size estimate.")
        if config.get("split_mode") == "tensor":
            message = (
                "Experimental tensor splitting disables automatic fitting and does not support "
                "several MoE/hybrid architectures. Check your model against the installed engine; "
                "per-card fit is unknown."
            )
            if any(cfg.get(key) in ("q8_0", "q4_0") for key in ("cache_type_k", "cache_type_v")):
                message += (
                    " Compressed K/V cache requires a llama.cpp build with tensor-split KV "
                    "quantization support (upstream PR #23792). Older builds may reject this "
                    "combination; update the engine, choose layer splitting, or use f16 cache. "
                    "Model weight quantization, such as NVFP4, is separate from K/V cache precision."
                )
            rep.flag("split_mode", YELLOW, message)
    if config.get("extra_args"):
        rep.flag("extra_args", YELLOW, "Raw flags are appended last and may override these controls. Memory fit cannot be verified.")
    if config.get("numa") or config.get("numactl_interleave"):
        count = (hw.get("numa") or {}).get("node_count")
        message = ("This computer has a single NUMA node (one shared pool of memory), so this setting has nothing to spread across and won't help."
                   if count == 1 else "Couldn't detect how many NUMA nodes this computer has; check before relying on this setting."
                   if count is None else f"This computer has {count} NUMA nodes. Whether this helps depends on the model and hardware, so compare speeds with it on and off.")
        rep.flag("numactl_interleave" if config.get("numactl_interleave") else "numa", YELLOW, message)

    if rep.blockers:
        overall = {"level": RED, "headline": rep.blockers[0], "details": rep.blockers[1:]}
        pct = None
    else:
        pct = budget["needed_gb"] / budget["available_gb"] if budget["available_gb"] > 0 else 99.0
        if pct <= 0.75:
            level, head = GREEN, (
                f"Fits comfortably — needs ~{budget['needed_gb']} GB of the ~{budget['available_gb']} GB available."
            )
        elif pct <= 0.95:
            level, head = YELLOW, (
                f"Tight fit — needs ~{budget['needed_gb']} GB of the ~{budget['available_gb']} GB available. "
                f"It should load, but consider a shorter context window or compressed conversation memory."
            )
        else:
            level, head = RED, (
                f"Won't fit — needs ~{budget['needed_gb']} GB but only ~{budget['available_gb']} GB is "
                f"available. Try a smaller or more compressed (quantized) version of this model."
            )
        red_flags = [k for k, v in rep.flags.items() if v["level"] == RED]
        if red_flags and level != RED:
            level = YELLOW
            head += " One or more settings below need attention first."
        if rep.min_level and _RANK[rep.min_level] > _RANK[level]:
            level = rep.min_level
        details = list(rep.details)
        # Respect an explicit choice to keep SGLang's image support enabled.
        suggest_text_only = (
            (engine == "vllm" and not cfg.get("language_model_only"))
            or (engine == "sglang" and not (cfg.get("disable_multimodal") or cfg.get("enable_multimodal")))
        )
        if suggest_text_only and level in (YELLOW, RED) and model.get("multimodal"):
            details.insert(0,
                "This is a vision/audio model. If you only need text, turn on Text-only "
                "mode (below) — it skips the image/audio encoder and often frees enough "
                "memory to fit.")
        # llama-server's --fit (on by default) never refuses a model that is too big:
        # it keeps ~1 GB free per card and quietly moves the overflow to the CPU.
        if (engine == "llamacpp" and pct > 0.9 and hw.get("gpus") and not hw.get("apple_silicon")
                and int(cfg.get("n_gpu_layers", 999)) > 0):
            details.append(
                "Near the limit, llama.cpp doesn't refuse to start: it keeps about 1 GB free on "
                "each graphics card and quietly runs the part that doesn't fit on the CPU, which "
                "can be 10-40x slower. If the CPU is busy and the graphics cards are nearly idle "
                "during a run, that is what happened; shorten the context or lower the micro-batch "
                "size (ubatch).")
        # Outside the blockers, red only ever means "memory looks too small" — an
        # estimate the user may choose to ignore, so the launch stays possible.
        overall = {"level": level, "headline": head, "details": details, "override": level == RED}

    if custom and not rep.blockers:
        headline = ("Memory fit depends on the engine's cache and per-GPU allocations. Check the server logs during loading."
                    if engine in ("ikllama", "exllamav3") else
                    "Memory fit is unknown with custom placement or raw flags. Check engine logs and each card's memory during loading.")
        overall = {"level": YELLOW, "headline": headline, "details": overall.get("details", [])}
        budget["fit_unknown"] = True
        budget["basis"] += "; baseline only, not a per-device prediction"
        pct = None

    budget["pct"] = round(pct, 2) if pct is not None else None
    return {"overall": overall, "budget": budget, "flags": rep.flags, "engine": engine,
            "effective_config": cfg}


def _max_context_that_fits(engine: str, model: Dict[str, Any], hw: Dict[str, Any],
                           base: Dict[str, Any]) -> int:
    """Largest context length keeping the fit under ~90% of budget, rounded to 1024."""
    best = 2048
    for length in range(2048, 262145, 2048):
        cfg = dict(base)
        if engine == "vllm":
            key = "max_model_len"
        elif engine == "sglang":
            key = "context_length"
        elif engine == "tgi":
            key = "max_total_tokens"
        else:
            key = "ctx_size"
        cfg[key] = length
        a = advise(engine, model, cfg, hw)
        if a["budget"]["pct"] is not None and a["budget"]["pct"] <= 0.9:
            best = length
        else:
            break
    max_pos = _text_config(model.get("config") or {}).get("max_position_embeddings")
    if max_pos:
        best = min(best, int(max_pos))
    return best


def presets(engine: str, model: Dict[str, Any], hw: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Hardware-computed launch presets, not static templates."""
    gpus = hw.get("gpus") or []
    out: List[Dict[str, Any]] = []

    if engine in alternatives.ENGINES:
        return [{"name": "Engine defaults", "config": catalog.defaults(engine),
                 "description": "Start with the engine's own settings."}]
    if engine == "vllm":
        tp = max(len(gpus), 1)
        safe = {"tensor_parallel_size": tp, "gpu_memory_utilization": 0.85,
                "max_model_len": 8192, "max_num_seqs": 4}
        out.append({"name": "Safe (recommended)", "config": safe,
                    "description": "Conservative settings that almost always start on the first try."})

        ctx_base = {"tensor_parallel_size": tp, "gpu_memory_utilization": 0.88,
                    "max_num_seqs": 1, "kv_cache_dtype": "fp8"}
        max_ctx = _max_context_that_fits("vllm", model, hw, ctx_base)
        out.append({"name": "Max context", "config": {**ctx_base, "max_model_len": max_ctx},
                    "description": f"Longest document window that fits: ~{max_ctx:,} tokens, "
                                   "with compressed conversation memory."})

        out.append({"name": "Max speed", "config": {
            "tensor_parallel_size": tp, "gpu_memory_utilization": 0.85,
            "max_model_len": 4096, "max_num_seqs": 8,
            "enable_prefix_caching": True, "enable_chunked_prefill": True},
            "description": "Short context, more simultaneous requests, all speed features on."})

        if gpus:
            worst_free = min(g["vram_free_mb"] / g["vram_total_mb"] for g in gpus)
            tight_util = round(max(min(worst_free - 0.02, 0.95), 0.5), 2)
            out.append({"name": "Tight fit", "config": {
                "tensor_parallel_size": tp, "gpu_memory_utilization": tight_util,
                "max_model_len": 4096, "max_num_seqs": 1, "kv_cache_dtype": "fp8"},
                "description": "For models that barely fit: claims as much GPU memory as is "
                               "actually free right now and minimizes everything else."})
    elif engine == "sglang":
        tp = max(len(gpus), 1)
        safe = {"tensor_parallel_size": tp, "mem_fraction_static": 0.88}
        out.append({"name": "Safe (recommended)", "config": safe,
                    "description": "Conservative settings that almost always start on the first try. "
                                   "SGLang auto-detects optimal context length and batch size."})

        ctx_base = {"tensor_parallel_size": tp, "mem_fraction_static": 0.90,
                    "kv_cache_dtype": "fp8_e4m3"}
        max_ctx = _max_context_that_fits("sglang", model, hw, ctx_base)
        out.append({"name": "Max context", "config": {**ctx_base, "context_length": max_ctx},
                    "description": f"Longest document window that fits: ~{max_ctx:,} tokens, "
                                   "with compressed conversation memory (SGLang's RadixAttention "
                                   "reuses cached prefixes automatically)."})
        out.append({"name": "Max speed", "config": {
            "tensor_parallel_size": tp, "mem_fraction_static": 0.85,
            "chunked_prefill_size": 4096, "schedule_policy": "lpm"},
            "description": "Short chunks, longest-prefix-match scheduling — ideal when many "
                           "requests share the same system prompt (RadixAttention shines here)."})

        if gpus:
            worst_free = min(g["vram_free_mb"] / g["vram_total_mb"] for g in gpus)
            tight_util = round(max(min(worst_free - 0.02, 0.95), 0.5), 2)
            out.append({"name": "Tight fit", "config": {
                "tensor_parallel_size": tp, "mem_fraction_static": tight_util,
                "chunked_prefill_size": 2048, "kv_cache_dtype": "fp8_e4m3"},
                "description": "For models that barely fit: claims as much GPU memory as is "
                               "actually free right now and minimizes everything else."})
    elif engine == "tgi":
        out.append({"name": "Safe (recommended)", "config": {
            "cuda_memory_fraction": 0.85, "max_total_tokens": 4096, "max_input_tokens": 3072},
            "description": "A modest context with room for the reply."})
    elif engine == "exllamav3":
        out.append({"name": "4K context", "config": {"max_seq_len": 4096},
                    "description": "Start with a 4,096-token window."})
    elif engine == "ikllama":
        out.append({"name": "8K context", "config": {"ctx_size": 8192},
                    "description": "Start with an 8,192-token window and let the engine place layers."})
    else:
        out.append({"name": "Safe (recommended)", "config": {
            "ctx_size": 8192, "flash_attn": "auto", "jinja": True},
            "description": "Sensible context; llama.cpp automatically fits as much of the "
                           "model onto the GPU as possible."})
        ctx_base = {"flash_attn": "on",
                    "cache_type_k": "q8_0", "cache_type_v": "q8_0", "jinja": True}
        max_ctx = _max_context_that_fits("llamacpp", model, hw, ctx_base)
        out.append({"name": "Max context", "config": {**ctx_base, "ctx_size": max_ctx},
                    "description": f"Longest document window that fits: ~{max_ctx:,} tokens, "
                                   "with compressed conversation memory."})
        out.append({"name": "CPU fallback", "config": {
            "n_gpu_layers": 0, "ctx_size": 4096, "jinja": True},
            "description": "Runs entirely on the CPU — slow but works anywhere."})

    return out
