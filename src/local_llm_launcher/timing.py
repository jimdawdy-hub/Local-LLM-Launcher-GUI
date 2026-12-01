"""Snapshot the last completed inference call when the dashboard asks for it."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter

from . import runtime
from .registry import APP_DIR

router = APIRouter(prefix="/api")
_WINDOW_MS = 10_000
_log = logging.getLogger(__name__)
_save_lock = threading.Lock()
_empty = {"tps": None, "seconds": None, "basis": None}


def _number(value):
    if isinstance(value, int):
        return not isinstance(value, bool) and value.bit_length() <= 63
    return isinstance(value, float) and math.isfinite(value)


class _Phase:
    def __init__(self):
        self.samples = deque()
        self.reported_rate = None

    def add(self, ms, tokens, rate=None):
        if not _number(ms) or ms <= 0 or not isinstance(tokens, int) or not _number(tokens) or tokens < 0:
            return
        if self.samples and (ms < self.samples[-1][0] or tokens < self.samples[-1][1]):
            return
        if self.samples and ms == self.samples[-1][0]:
            self.samples.pop()
        self.samples.append((ms, tokens))
        while len(self.samples) >= 2 and self.samples[1][0] <= ms - _WINDOW_MS:
            self.samples.popleft()
        self.reported_rate = rate if _number(rate) and rate >= 0 else None

    def result(self, *, sampled, decode=False):
        if not self.samples:
            return dict(_empty)
        ms, count = self.samples[-1]
        if count < (2 if decode else 1):
            return dict(_empty)
        if ms > _WINDOW_MS and len(self.samples) > 1:
            cutoff = ms - _WINDOW_MS
            start_ms, start_count = self.samples[0]
            if start_ms <= cutoff:
                if sampled:
                    # Streaming counters change at observed token/batch completions.
                    return {"tps": (count - start_count) / 10.0, "seconds": 10.0, "basis": "window"}
                if start_ms < cutoff:
                    start_ms, start_count = self.samples[1]
            if start_ms < ms:
                seconds = (ms - start_ms) / 1000
                return {"tps": (count - start_count) / seconds, "seconds": seconds, "basis": "window"}
        seconds = ms / 1000
        rate = self.reported_rate if self.reported_rate is not None else count / seconds
        return {"tps": rate, "seconds": seconds, "basis": "phase" if ms > _WINDOW_MS else "window"}


class CallTiming:
    """One request's engine counters. Content never enters the saved snapshot."""
    def __init__(self, model, server_id=None):
        self.model = model
        self.server_id = server_id
        self.prefill = _Phase()
        self.decode = _Phase()

    def observe(self, chunk):
        progress = chunk.get("prompt_progress")
        if isinstance(progress, dict):
            processed, cached = progress.get("processed"), progress.get("cache", 0)
            if isinstance(processed, int) and isinstance(cached, int):
                self.prefill.add(progress.get("time_ms"), processed - cached)
        timings = chunk.get("timings")
        if isinstance(timings, dict):
            self.prefill.add(timings.get("prompt_ms"), timings.get("prompt_n"), timings.get("prompt_per_second"))
            self.decode.add(timings.get("predicted_ms"), timings.get("predicted_n"), timings.get("predicted_per_second"))

    def snapshot(self, completed_at=None, *, sampled=True):
        return {"model": self.model, "server_id": self.server_id, "completed_at": completed_at,
                "prefill": self.prefill.result(sampled=sampled), "decode": self.decode.result(sampled=sampled, decode=True)}

    def finish(self):
        _save(self.snapshot(time.time()))


def _save(record):
    # The launcher takes an exclusive per-app-directory lock at startup.
    try:
        with _save_lock:
            path = APP_DIR / "last-call-timing.json"
            previous = _saved(path)
            if previous and previous["completed_at"] >= record["completed_at"]:
                return
            fd, name = tempfile.mkstemp(dir=APP_DIR, prefix=".timing-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as stream:
                    json.dump(record, stream, allow_nan=False)
                os.replace(name, path)
            finally:
                Path(name).unlink(missing_ok=True)
    except OSError as exc:
        _log.warning("Could not save call timings (%s)", type(exc).__name__)


def _saved(path):
    try:
        data = json.loads(path.read_text())
        if (isinstance(data, dict) and _number(data.get("completed_at"))
                and 0 < data["completed_at"] < 253402300799
                and all(isinstance(data.get(k), dict) for k in ("decode", "prefill"))):
            return data
    except FileNotFoundError:
        pass
    except (OSError, UnicodeError, ValueError) as exc:
        _log.warning("Could not read call timings (%s)", type(exc).__name__)
    return None


_TASK = re.compile(r"\bid\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|")
_TOTAL = re.compile(r"\b(prompt eval|eval|total) time\s*=\s*([\d.]+) ms\s*/\s*(\d+) (?:tokens|runs)")
_PREFILL = re.compile(r"prompt processing, n_tokens\s*=\s*(\d+), progress = [\d.]+, t =\s*([\d.]+) s")
_GENERATION = re.compile(r"\bn_gen\s*=\s*(\d+), tg =")
_ELAPSED = re.compile(r"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) ")


def last_log_call(rows, model, started, server_id=None):
    # llama.cpp prefixes phase summaries with slot/task; ik also emits contiguous
    # unprefixed timing lines. Each task keeps its own measurements until completion.
    context = None
    tasks = {}
    result = None
    for stamp, line in rows:
        if key := _TASK.search(line):
            context = key.groups()
        if stamp is None and (elapsed := _ELAPSED.match(line)):
            minutes, seconds, millis, micros = map(int, elapsed.groups())
            stamp = started + minutes * 60 + seconds + millis / 1000 + micros / 1e6
        if context is None:
            continue
        total = _TOTAL.search(line)
        progress = _PREFILL.search(line)
        generation = _GENERATION.search(line)
        if not (total or progress or generation):
            continue
        if context not in tasks:
            tasks[context] = (CallTiming(model, server_id), deque(maxlen=8))
        call, checkpoints = tasks[context]
        if progress:
            call.prefill.add(float(progress[2]) * 1000, int(progress[1]))
        elif generation and stamp:
            checkpoints.append((stamp, int(generation[1])))
        elif total:
            phase, ms, tokens = total[1], float(total[2]), int(total[3])
            reported = re.search(r",\s*([\d.]+) tokens per second\)", line)
            rate = float(reported[1]) if reported else None
            if phase == "prompt eval":
                call.prefill.add(ms, tokens, rate)
            elif phase == "eval":
                if stamp:
                    for mark, n in checkpoints:
                        call.decode.add(ms - (stamp - mark) * 1000, n)
                call.decode.add(ms, tokens, rate)
            elif stamp:
                result = call.snapshot(stamp, sampled=False)
                del tasks[context]
                context = None
    return result


def _journal_rows(server, started, pattern, count, until=None):
    args = ["journalctl", "--user", "-b", f"_PID={server['pid']}", f"--since=@{int(started)}",
            f"--grep={pattern}", "-n", str(count), "--reverse", "--no-pager",
            "--output=json", "--output-fields=MESSAGE"]
    if until is not None:
        args.append(f"--until=@{until:.6f}")
    try:
        output = subprocess.run(args, capture_output=True, timeout=2, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    # ik prints its task header and three summary lines as separate entries.
    for line in reversed(output.splitlines()):
        try:
            entry = json.loads(line)
            stamp = int(entry["__REALTIME_TIMESTAMP"]) / 1e6
            rows.extend((stamp, message) for message in entry["MESSAGE"].splitlines())
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return rows


def _journal(server, started):
    # A long unfinished generation can produce thousands of progress messages.
    # Read backwards from the last completion, wherever it sits in the log.
    end = _journal_rows(server, started, r"total time\s*=", 1)
    if not end:
        return None
    rows = _journal_rows(server, started, "print_timing|prompt eval time|eval time|total time", 120, end[-1][0])
    return last_log_call(rows, server["model"], started, server["id"])


@router.get("/timing/last")
def latest():
    from . import api

    saved = _saved(APP_DIR / "last-call-timing.json")
    candidates = [saved]
    managed = api.servers.list()
    detected = runtime.scan(api.settings.data, {s["pid"] for s in managed if s["running"]})
    for server in [*managed, *detected]:
        if server["engine"] not in ("ikllama", "llamacpp") or not server.get("started_at"):
            continue
        started = datetime.fromisoformat(server["started_at"]).timestamp()
        if server.get("managed") is False:
            candidates.append(_journal(server, started))
        elif srv := api.servers.get(server["id"]):
            rows = ((None, line) for line in srv.tail_logs(2000))
            candidates.append(last_log_call(rows, server["model"], started, server["id"]))
    result = max((r for r in candidates if r), key=lambda r: r["completed_at"], default=None)
    if result:
        if result is not saved:
            _save(result)
        return {**result, "completed_at": datetime.fromtimestamp(result["completed_at"], timezone.utc).isoformat()}
    return CallTiming(None).snapshot()
