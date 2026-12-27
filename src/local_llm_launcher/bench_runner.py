"""Local llama-bench sweeps and measured requests to launcher-managed servers."""
from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import tempfile
import time
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict, Field

from . import cli_options, discovery

MAX_RUNS = 64


class Option(NamedTuple):
    flag: str
    column: str | None
    choices: tuple[str, ...] | tuple[int, int]


_CACHE = ("f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl")
OPTIONS = {
    "context_depth": Option("-d", "n_depth", (0, 1048576)),
    "batch_size": Option("-b", "n_batch", (1, 1048576)),
    "ubatch_size": Option("-ub", "n_ubatch", (1, 1048576)),
    "n_gpu_layers": Option("-ngl", "n_gpu_layers", (-1, 4096)),
    "split_mode": Option("-sm", "split_mode", ("none", "layer", "row", "tensor")),
    "n_cpu_moe": Option("-ncmoe", "n_cpu_moe", (0, 4096)),
    "flash_attn": Option("-fa", "flash_attn", ("auto", "off", "on")),
    "cache_type_k": Option("-ctk", "type_k", _CACHE),
    "cache_type_v": Option("-ctv", "type_v", _CACHE),
    "threads": Option("-t", "n_threads", (1, 1024)),
    "numa": Option("--numa", None, ("off", "distribute", "isolate", "numactl")),
}


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    repo_id: str
    gguf_file: str


class Sweep(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    models: list[Target] = Field(min_length=1, max_length=2)
    prompt_tokens: int = Field(default=512, ge=1, le=131072)
    generation_tokens: int = Field(default=128, ge=1, le=8192)
    combined: bool = False
    repetitions: int = Field(default=5, ge=1, le=50)
    settings: dict[str, str] = Field(default_factory=dict)

    def options(self):
        if len(set(self.models)) != len(self.models):
            raise ValueError("Choose two different model files.")
        values = {}
        count = len(self.models)
        for key, raw in self.settings.items():
            if key not in OPTIONS or len(raw) > 1024:
                raise ValueError("Unknown or oversized benchmark setting.")
            if not raw.strip():
                continue
            flag, _, choices = OPTIONS[key]
            items = [s.strip().lower() for s in raw.split(",")]
            if isinstance(choices[0], int):
                low, high = choices
                if any(not re.fullmatch(r"-?\d{1,8}", s) or not low <= int(s) <= high for s in items):
                    raise ValueError(f"Use whole numbers from {low} to {high} for {flag}.")
                items = [str(int(s)) for s in items]
            elif any(s not in choices for s in items):
                raise ValueError(f"Use {', '.join(choices)} for {flag}.")
            values[key] = list(dict.fromkeys(items))
            count *= len(values[key])
        if count > MAX_RUNS:
            raise ValueError(f"This would run {count} combinations. Choose at most {MAX_RUNS}.")
        return values, count


def find_bench(server):
    if server:
        sibling = shutil.which("llama-bench", path=str(Path(server).resolve().parent))
        if sibling:
            return sibling
    return shutil.which("llama-bench")


def gguf_path(model, filename):
    for file in model.get("gguf_files", []):
        if file["filename"] != filename or file.get("companion") or discovery.gguf_companion(filename):
            continue
        path = Path(file["path"])
        shard = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})", path.stem, re.I)
        if shard:
            prefix, part, total = shard.groups()
            if part != "00001" or not int(total) or not all(
                    path.with_name(f"{prefix}-{n:05d}-of-{total}{path.suffix}").is_file()
                    for n in range(1, int(total) + 1)):
                break
        if path.name == filename and path.suffix.lower() == ".gguf" and path.is_file():
            return str(path.absolute())
    raise ValueError("Choose an installed GGUF model or the first part of a complete split model.")


def commands(binary, sweep, paths, options):
    args = ["-o", "jsonl", "-p", str(sweep.prompt_tokens), "-n", str(sweep.generation_tokens),
            "-r", str(sweep.repetitions)]
    if sweep.combined:
        args += ["-pg", f"{sweep.prompt_tokens},{sweep.generation_tokens}"]
    for key, values in options.items():
        if key != "numa":
            args += [OPTIONS[key].flag, ",".join(values)]
    # --numa applies process-wide, while the other flags accept lists.
    for target, path in zip(sweep.models, paths):
        for numa in options.get("numa", ["off"]):
            yield target, numa, [binary, "-m", path, *args, *([] if numa == "off" else ["--numa", numa])]


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


async def _rows(argv):
    with tempfile.TemporaryFile() as errors:
        process = await asyncio.create_subprocess_exec(
            *argv, env=cli_options.library_env(argv[0]), stdout=asyncio.subprocess.PIPE, stderr=errors)
        try:
            async for line in process.stdout:
                if line.strip():
                    yield json.loads(line)
            if await process.wait():
                errors.seek(max(0, errors.tell() - 1000))
                detail = errors.read().decode(errors="replace").strip()
                raise ValueError(f"llama-bench exited with code {process.returncode}. {detail}")
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.communicate()


async def native_runs(binary, sweep, paths, options):
    pp, tg = sweep.prompt_tokens, sweep.generation_tokens
    phases = {(pp, 0): "prefill", (0, tg): "generation"}
    if sweep.combined:
        phases[pp, tg] = "combined"
    for model, numa, argv in commands(binary, sweep, paths, options):
        groups = {}
        rows = _rows(argv)
        try:
            async for row in rows:
                phase = phases.get((row["n_prompt"], row["n_gen"]))
                if not phase or not _positive(row["avg_ts"]) or not _positive(row["avg_ns"]):
                    raise ValueError("Unexpected workload or missing timing from llama-bench.")
                config = {k: row[option.column] for k, option in OPTIONS.items() if option.column}
                config["flash_attn"] = {-1: "auto", 0: "off", 1: "on"}.get(config["flash_attn"], config["flash_attn"])
                for key, values in options.items():
                    if key != "numa" and str(config[key]) not in values:
                        raise ValueError(f"llama-bench reported a different {key}. Check your build and settings.")
                group = groups.setdefault(tuple(config.values()), {})
                if phase in group:
                    raise ValueError("Duplicate workload in llama-bench output.")
                group[phase] = row
                if len(group) < len(phases):
                    continue
                metrics = {"basis": "llama-bench mean", "prompt_tokens": pp, "generated_tokens": tg}
                for name, sample in group.items():
                    metrics[f"{name}_tps"] = sample["avg_ts"]
                    metrics[f"{name}_ms"] = sample["avg_ns"] / 1e6
                    metrics[f"{name}_samples"] = len(sample["samples_ts"])
                    if metrics[f"{name}_samples"] != sweep.repetitions:
                        raise ValueError("The benchmark returned fewer repetitions than requested.")
                config.update(gguf_file=model.gguf_file, numa=numa, build=row.get("build_number"),
                              backend=row.get("backends"), gpu=row.get("gpu_info"), cpu=row.get("cpu_info"))
                yield {"repo_id": model.repo_id, "engine_mode": "llamacpp", "source": "llama-bench",
                       "config": config, "workload": sweep.model_dump(exclude={"models", "settings"}),
                       "metrics": metrics}
        finally:
            await rows.aclose()


async def server_run(server):
    """Measure a fixed chat without synthesizing prefill or decode from wall time."""
    if not server.is_running():
        raise ValueError("Start this server before benchmarking.")
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server.port}/v1/",
                                 headers=server.auth_headers(), trust_env=False, timeout=300) as client:
        models = await client.get("models", timeout=10)
        models.raise_for_status()
        model = models.json()["data"][0]["id"]
        prompt = "Write a numbered list of fifty ways to save water at home. Explain each in one sentence."
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "stream": False, "max_tokens": 128, "temperature": 0}
        start = time.perf_counter()
        reply = await client.post("chat/completions", json=payload)
        seconds = time.perf_counter() - start
        reply.raise_for_status()
        data = reply.json()
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    fold = data.get("tensorfold") or {}
    pp = usage.get("prompt_tokens", timings.get("prompt_n"))
    tg = usage.get("completion_tokens", timings.get("predicted_n"))
    metrics = {"basis": "Live chat", "prompt_tokens": pp, "generated_tokens": tg,
               "request_ms": seconds * 1000}
    if _positive(tg):
        metrics["request_tps"] = tg / seconds
    prefill = timings.get("prompt_per_second")
    if _positive(fold.get("prefill_seconds")) and _positive(pp):
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        prefill = (pp - cached) / fold["prefill_seconds"]
    for phase, rate in (("prefill", prefill), ("generation", timings.get("predicted_per_second")
                                                or fold.get("tokens_per_second"))):
        if _positive(rate):
            metrics[phase + "_tps"] = rate
            metrics[phase + "_samples"] = 1
    if not any(k.endswith("_tps") for k in metrics):
        raise ValueError("This server returned no token counts or timing measurements.")
    yield {"source": "server-request", "server_id": server.server_id, "engine_mode": server.engine,
           "repo_id": server.model_label, "config": server.config, "config_note": server.config_save_error,
           "workload": {"prompt_tokens": pp, "generation_tokens": 128, "combined": False, "repetitions": 1},
           "metrics": metrics}


class BenchmarkJob:
    """One local workload at a time. State changes run on the API event loop."""

    def __init__(self):
        self.status = {"state": "idle"}
        self.task = None
        self.saving = False

    def start(self, runs, total, settings):
        if self.task and not self.task.done():
            raise RuntimeError("A benchmark is already running.")
        self.status = {"id": uuid.uuid4().hex, "state": "running", "completed": 0, "total": total}
        self.task = asyncio.create_task(self._run(runs, settings))
        return self.status.copy()

    def cancel(self, job_id):
        if self.status.get("id") == job_id and self.status["state"] == "running":
            self.status["state"] = "stopping"
            if not self.saving:
                asyncio.get_running_loop().call_soon(self.task.cancel)
        return self.status.copy()

    async def _run(self, runs, settings):
        try:
            async for record in runs:
                if self.status["state"] == "stopping":
                    raise asyncio.CancelledError
                record.update(id=uuid.uuid4().hex[:12], job_id=self.status["id"],
                              created_at=datetime.now(timezone.utc).isoformat())
                # A background disk write cannot be cancelled. Count it before stopping.
                self.saving = True
                try:
                    await asyncio.to_thread(settings.append_record, "benchmarks", record)
                finally:
                    self.saving = False
                self.status["completed"] += 1
                if self.status["state"] == "stopping":
                    raise asyncio.CancelledError
            if self.status["completed"] != self.status["total"]:
                raise ValueError("Some workloads are missing. Check your llama-bench version and settings.")
            self.status["state"] = "complete"
        except asyncio.CancelledError:
            self.status["state"] = "cancelled"
        except Exception as exc:
            self.status.update(state="failed", error=str(exc) if isinstance(exc, (ValueError, OSError, httpx.HTTPError))
                               else "Unexpected engine response. Check the installed version and retry.")
        finally:
            await runs.aclose()
