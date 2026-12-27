"""Hugging Face Hub search and download management with polled progress."""
from __future__ import annotations

import glob
import os
import shutil
import threading
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import filter_repo_objects

from .discovery import DEFAULT_HF_HUB, _GGUF_SHARD_RE, gguf_companion, guess_gguf_quant

_SNAPSHOT_IGNORE = ["*.gguf", "original/*", "*.pth"]
MAX_CONCURRENT_DOWNLOADS = 3


def search_hub(query: str, token: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    api = HfApi(token=token)
    results = []
    for m in api.list_models(search=query or None, sort="downloads", limit=limit):
        results.append({
            "repo_id": m.id,
            "downloads": getattr(m, "downloads", None),
            "likes": getattr(m, "likes", None),
            "gated": bool(getattr(m, "gated", False)),
            "is_gguf": "gguf" in m.id.lower() or "GGUF" in (getattr(m, "tags", None) or []),
            "updated": str(getattr(m, "last_modified", "") or ""),
        })
    return results


def repo_files(repo_id: str, token: Optional[str] = None) -> Dict[str, Any]:
    """File listing with sizes so the user can pick one GGUF quant file."""
    api = HfApi(token=token)
    info = api.model_info(repo_id, files_metadata=True)
    files = []
    total_weight_bytes = 0
    gguf = []
    for s in info.siblings or []:
        size = s.size or 0
        entry = {"filename": s.rfilename, "size_bytes": size,
                 "size_gb": round(size / 1024**3, 2),
                 "cache_key": getattr(getattr(s, "lfs", None), "sha256", None)
                              or getattr(s, "blob_id", None)}
        files.append(entry)
        if s.rfilename.endswith(".safetensors"):
            total_weight_bytes += size
        if s.rfilename.endswith(".gguf"):
            gguf.append({**entry, "quant": guess_gguf_quant(s.rfilename), "companion": gguf_companion(s.rfilename)})
    return {
        "repo_id": repo_id,
        "revision": getattr(info, "sha", None),
        "gated": bool(getattr(info, "gated", False)),
        "files": files,
        "gguf_files": sorted(_gguf_choices(repo_id, gguf, files), key=lambda f: (bool(f["companion"]), f["size_bytes"])),
        "safetensors_total_bytes": total_weight_bytes,
        "is_gguf": len(gguf) > 0,
    }


def _resolve_gguf_set(repo_id: str, filename: str,
                      available: set[str]) -> tuple[dict[str, str], list[str]]:
    """Map each shard name llama.cpp needs to the repository file that provides it."""
    path = PurePosixPath(filename)
    shard = _GGUF_SHARD_RE.fullmatch(path.stem) if path.suffix.lower() == ".gguf" else None
    if not shard:
        return {filename: filename}, []

    stem, part, count = shard.groups()
    if not 1 <= int(part) <= int(count):
        raise RuntimeError(f"Invalid GGUF shard number: {filename}")

    targets, missing = {}, []
    for index in range(1, int(count) + 1):
        destination = str(path.with_name(f"{stem}-{index:05d}-of-{count}{path.suffix}"))
        source = destination
        if source not in available:
            # ISTA documents reusing its shared n-gram table as the second shard.
            if (repo_id.casefold() == "ista-daslab/qwen4-35b-a3b-gsq-rco-gguf"
                    and stem.startswith("Qwen4-35B-A3B-GSQ-RCO-") and index == int(count) == 2):
                candidates = (f"ngram/Qwen4-35B-A3B-ngram-{quant}.gguf" for quant in ("Q8_0", "BF16"))
                source = next((name for name in candidates if name in available), destination)
            if source not in available:
                missing.append(destination)
                continue
        targets[destination] = source
    return targets, missing


def _gguf_targets(repo_id: str, filename: str, available: set[str]) -> dict[str, str]:
    if filename not in available:
        raise RuntimeError(f"File is no longer listed on Hugging Face: {filename}")
    targets, missing = _resolve_gguf_set(repo_id, filename, available)
    if missing:
        raise RuntimeError(f"Missing required GGUF shard on Hugging Face: {missing[0]}")
    return targets


def _gguf_choices(repo_id: str, gguf: List[Dict[str, Any]],
                  files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One download choice per GGUF set, sized as the whole set that Download fetches."""
    sizes = {f["filename"]: f["size_bytes"] for f in files}
    choices = []
    for entry in gguf:
        path = PurePosixPath(entry["filename"])
        shard = _GGUF_SHARD_RE.fullmatch(path.stem)
        if shard and int(shard.group(2)) != 1:
            first = str(path.with_name(f"{shard.group(1)}-00001-of-{shard.group(3)}{path.suffix}"))
            if first in sizes:
                continue  # listed once, under its first part
        try:
            targets, missing = _resolve_gguf_set(repo_id, entry["filename"], set(sizes))
        except RuntimeError:
            continue
        size = sum(sizes[source] for source in dict.fromkeys(targets.values()))
        choices.append({**entry, "size_bytes": size, "size_gb": round(size / 1024**3, 2),
                        "parts": len(targets) + len(missing), "missing_parts": missing})
    return choices


def _place_shard(downloaded: Path, link: Path) -> None:
    """Expose a downloaded file under the shard name llama.cpp expects."""
    if link.is_symlink() and not link.exists():
        link.unlink()  # dangling link left by an earlier download
    if link.exists():
        return
    try:
        link.symlink_to(os.path.relpath(downloaded, link.parent))
        return
    except FileExistsError:
        return
    except OSError:
        pass  # filesystems and Windows accounts that refuse symbolic links
    try:
        os.link(downloaded, link)
    except FileExistsError:
        return
    except OSError:
        shutil.copy2(downloaded, link)


class DownloadJob:
    def __init__(self, repo_id: str, filename: Optional[str], total_bytes: int,
                 targets: List[tuple[Optional[str], int]]) -> None:
        self.id = uuid.uuid4().hex[:10]
        self.repo_id = repo_id
        self.filename = filename
        self.total_bytes = total_bytes
        self.targets = targets
        self.status = "running"  # running | done | error
        self.error: Optional[str] = None

    def progress_bytes(self) -> int:
        """Bytes of this job's target blobs already present in the HF cache."""
        blobs = DEFAULT_HF_HUB / f"models--{self.repo_id.replace('/', '--')}" / "blobs"
        total = 0
        for key, size in self.targets:
            if not key:
                continue
            try:
                blob = blobs / key
                if blob.is_file():
                    present = blob.stat().st_size
                else:
                    # Hub uses <etag>.<random>.incomplete (older versions used
                    # <etag>.incomplete); the largest is this target's progress.
                    present = max((p.stat().st_size for p in blobs.glob(f"{key}*.incomplete")
                                   if p.name == f"{key}.incomplete" or p.name.startswith(f"{key}.")),
                                  default=0)
                total += min(present, size)
            except OSError:
                continue
        return total

    def to_dict(self) -> Dict[str, Any]:
        done = self.progress_bytes()
        pct = (min(int(done * 100 / self.total_bytes), 99)
               if self.total_bytes and all(key for key, _ in self.targets) else None)
        if self.status == "done":
            pct = 100
        return {
            "id": self.id, "repo_id": self.repo_id, "filename": self.filename,
            "status": self.status, "error": self.error,
            "bytes_done": done, "bytes_total": self.total_bytes, "percent": pct,
        }


class DownloadManager:
    def __init__(self) -> None:
        self.jobs: Dict[str, DownloadJob] = {}
        self._lock = threading.Lock()

    def start(self, repo_id: str, filename: Optional[str] = None,
              token: Optional[str] = None) -> DownloadJob:
        try:
            detail = repo_files(repo_id, token=token)
        except Exception as e:
            raise RuntimeError(_friendly_hub_error(e)) from e

        # vLLM reads top-level weights and prefers safetensors, so top-level .bin/.pt
        # files beside top-level safetensors are unused copies of the same weights.
        top = [f["filename"] for f in detail["files"] if "/" not in f["filename"]]
        ignore = _SNAPSHOT_IGNORE + ([glob.escape(n) for n in top if n.endswith((".bin", ".pt"))]
                                     if any(n.endswith(".safetensors") for n in top) else [])
        if filename:
            available = {f["filename"]: f for f in detail["files"]}
            gguf_targets = _gguf_targets(repo_id, filename, set(available))
            files = [available[source] for source in dict.fromkeys(gguf_targets.values())]
        else:
            files = list(filter_repo_objects(
                detail["files"], ignore_patterns=ignore,
                key=lambda item: item["filename"]))

        targets = [(f.get("cache_key"), f["size_bytes"]) for f in files]
        job = DownloadJob(repo_id, filename, sum(size for _, size in targets), targets)
        with self._lock:
            active = sum(1 for j in self.jobs.values() if j.status == "running")
            if active >= MAX_CONCURRENT_DOWNLOADS:
                raise RuntimeError(
                    f"Too many downloads already running ({active}). "
                    "Wait for one to finish before starting another."
                )
            self.jobs[job.id] = job

        def run() -> None:
            try:
                if filename:
                    revision = detail.get("revision")
                    paths = {source: Path(hf_hub_download(repo_id=repo_id, filename=source,
                                                          token=token, revision=revision))
                             for source in dict.fromkeys(gguf_targets.values())}
                    anchor = next((d for d, src in gguf_targets.items() if d == src), None)
                    if anchor is None:
                        raise RuntimeError(f"No GGUF part is stored under its own name: {filename}")
                    folder = paths[anchor].parent
                    for destination, source in gguf_targets.items():
                        if destination != source:
                            _place_shard(paths[source], folder / PurePosixPath(destination).name)
                else:
                    snapshot_download(repo_id=repo_id, token=token,
                                      ignore_patterns=ignore)
                job.status = "done"
            except Exception as e:  # surfaced to the GUI, must not kill the app
                job.error = _friendly_hub_error(e)
                job.status = "error"

        threading.Thread(target=run, daemon=True).start()
        return job

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = list(self.jobs.values())
        return [j.to_dict() for j in jobs]


def _friendly_hub_error(e: Exception) -> str:
    text = str(e)
    if "401" in text or "gated" in text.lower():
        return ("Access denied. If this model is gated, accept its license on huggingface.co "
                "and add your access token in Settings.")
    if "404" in text:
        return "Model not found — check the name."
    if "Connection" in text or "Timeout" in text:
        return "Network problem reaching huggingface.co — check your internet connection."
    return text[:300]
