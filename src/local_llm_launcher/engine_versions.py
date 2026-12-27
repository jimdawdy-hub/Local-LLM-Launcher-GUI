"""Installed engine versions, stable GitHub releases and source revisions."""
from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from .engines import tgi, vllm_docker
from .hardware import tabbyapi_python

REPOS = {"llamacpp": "ggml-org/llama.cpp", "vllm": "vllm-project/vllm",
         "ikllama": "ikawrakow/ik_llama.cpp", "tabbyapi": "theroyallab/tabbyAPI",
         "exllamav3": "turboderp-org/exllamav3",
         "strata": "Niko1221/Strata", "ninfer": "Neroued/ninfer", "tensorfold": "ashhart/TensorFold",
         "sglang": "sgl-project/sglang", "tgi": "huggingface/text-generation-inference"}
_SOURCE_ONLY = {"ikllama", "tabbyapi", "ninfer"}
_cache = {"at": 0.0, "latest": {}}
_lock = threading.Lock()


def _run(argv, timeout=5, env=None):
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return (out.stdout + "\n" + out.stderr).strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _python_package_version(name: str, executable: str | None = None, *,
                            interpreter: str | None = None) -> str | None:
    if executable:
        try:
            first = Path(executable).read_bytes().splitlines()[0].decode(errors="replace")
            parts = shlex.split(first[2:].strip()) if first.startswith("#!") else []
            interpreter = parts[0] if parts else None
            if interpreter and Path(interpreter).name == "env" and len(parts) > 1:
                interpreter = shutil.which(parts[1])
        except (OSError, ValueError):
            interpreter = None
    if executable or interpreter:
        if not interpreter or not Path(interpreter).is_file():
            return None
        code = "import importlib.metadata as m; print(m.version('" + name + "'))"
        # A pip --user vllm executable needs its interpreter's user site.
        result = _run([interpreter, "-E" if executable else "-I", "-c", code], timeout=5)
        return result if re.fullmatch(r"[0-9][A-Za-z0-9.+_-]*", result) else None
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _llama_version(binary: str | None) -> str | None:
    if not binary:
        return None
    env = dict(os.environ)
    directory = str(Path(binary).resolve().parent)
    env["LD_LIBRARY_PATH"] = directory + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    output = _run([binary, "--version"], timeout=5, env=env)
    match = re.search(r"version:\s*([^\s]+)(?:\s*\(build\s*(\d+))?", output)
    if not match:
        return None
    if match[2]:
        return f"{match[1]} (build {match[2]})"
    commit = re.search(r"version:\s*\d+\s+\(([0-9a-f]+)\)", output)
    if commit:
        return commit[1]
    return None if match[1] in ("0", "unknown") else match[1]


def _docker_tag(image: str) -> str | None:
    """Report only the exact local image the engine builder will launch."""
    labels = _run(["docker", "image", "inspect", image,
                   "--format", "{{json .Config.Labels}}"], timeout=5)
    if not labels:
        return None
    tag = image.rsplit(":", 1)[-1]
    if re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
        return tag.removeprefix("v")
    try:
        metadata = json.loads(labels)
        version = (metadata.get("org.opencontainers.image.version") or
                   metadata.get("ai.vllm.image.tag") or "").rsplit(":", 1)[-1]
        if re.fullmatch(r"v?\d+\.\d+\.\d+", version):
            return version.removeprefix("v")
    except (ValueError, TypeError, AttributeError):
        pass
    return f"{tag} tag (version unknown)"


def _upstream_version(engine: str) -> str | None:
    source = engine in _SOURCE_ONLY
    endpoint = "commits/HEAD" if source else "releases/latest"
    try:
        response = httpx.get(f"https://api.github.com/repos/{REPOS[engine]}/{endpoint}",
                             headers={"Accept": "application/vnd.github+json"}, timeout=3)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return None
        tag = data.get("sha" if source else "tag_name")
        if isinstance(tag, str):
            if source:
                return tag[:7] if re.fullmatch(r"[0-9a-f]{40}", tag) else None
            if re.fullmatch(r"v?[0-9][A-Za-z0-9._-]*", tag):
                return tag.removeprefix("v")
    except (httpx.HTTPError, ValueError):
        pass
    return None


def _latest_versions() -> dict[str, str | None]:
    with _lock:
        if time.monotonic() - _cache["at"] < 3600 and _cache["latest"]:
            return dict(_cache["latest"])
        with ThreadPoolExecutor(max_workers=len(REPOS)) as pool:
            latest = {key: version or _cache["latest"].get(key)
                      for key, version in zip(REPOS, pool.map(_upstream_version, REPOS))}
        _cache.update(at=time.monotonic(), latest=latest)
        return dict(latest)


def get_versions(llama_binary: str | None = None, vllm_binary: str | None = None, *,
                 ik_binary: str | None = None, tabbyapi_path: str | None = None,
                 local_paths: dict | None = None) -> dict:
    native_vllm = vllm_binary or shutil.which("vllm")
    latest = _latest_versions()
    tabby_python = tabbyapi_python(Path(tabbyapi_path)) if tabbyapi_path else None
    tabby_revision = None
    if tabbyapi_path and (Path(tabbyapi_path) / ".git").exists():
        tabby_revision = _run(["git", "-C", tabbyapi_path, "rev-parse", "--short=7", "HEAD"])
    local = {}
    for name in ("strata", "tensorfold", "ninfer"):
        binary = (local_paths or {}).get(name)
        installed = None
        if binary and name != "ninfer":
            match = re.search(r"\b\d+\.\d+\.\d+\b", _run([binary, "--version"]))
            installed = match[0] if match else None
        local[name] = {"installed": installed, "latest": latest.get(name)}
    return {
        **local,
        "llamacpp": {"installed": _llama_version(llama_binary), "latest": latest.get("llamacpp")},
        "ikllama": {"installed": _llama_version(ik_binary), "latest": latest.get("ikllama")},
        "tabbyapi": {"installed": tabby_revision or None, "latest": latest.get("tabbyapi")},
        "exllamav3": {"installed": _python_package_version("exllamav3", interpreter=str(tabby_python))
                      if tabby_python else None, "latest": latest.get("exllamav3")},
        "vllm": {"installed": _python_package_version("vllm", native_vllm) if native_vllm else None,
                 "latest": latest.get("vllm")},
        "vllm_docker": {"installed": _docker_tag(vllm_docker.IMAGE), "latest": latest.get("vllm")},
        "sglang": {"installed": _python_package_version("sglang"), "latest": latest.get("sglang")},
        "tgi": {"installed": _docker_tag(tgi.IMAGE),
                "latest": latest.get("tgi")},
    }
