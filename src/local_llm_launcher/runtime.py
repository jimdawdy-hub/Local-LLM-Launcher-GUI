"""Discover external inference engines and resolve their identity for local controls."""
from __future__ import annotations

import ipaddress
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psutil


DEFAULT_PORTS = {"llamacpp": 8080, "ikllama": 8080, "vllm-native": 8000,
                 "sglang": 30000, "exllamav3": 5000, "tgi": 80}


def _option(args: list[str], *names: str) -> str | None:
    result = None
    for index, arg in enumerate(args):
        flag, sep, value = arg.partition("=")
        if flag in names:
            value = value if sep else (args[index + 1] if index + 1 < len(args) else "")
            if value and not value.startswith("-"):
                result = value
    return result


def _engine(args: list[str], name: str, settings: dict) -> tuple[str, list[str]] | None:
    executable = Path(args[0])
    rest = args[1:]
    command = executable.stem if executable.suffix == ".exe" else executable.name
    if command in ("llama-server", "ik-llama-server", "ik_llama-server") or name == "llama-server":
        if any(flag in rest for flag in ("--version", "--help", "-h", "--list-devices", "--completion-bash")):
            return None
        ik = settings.get("ikllama_path")
        if (command.startswith(("ik-", "ik_")) or "ik_llama.cpp" in str(executable).lower()
                or (ik and executable.resolve() == Path(ik).expanduser().resolve())):
            return "ikllama", rest
        return "llamacpp", rest
    if command == "text-generation-launcher":
        return "tgi", rest
    if command == "vllm" and rest[:1] == ["serve"]:
        return "vllm-native", rest[1:]
    if not command.startswith(("python", "uvicorn")):
        return None
    if rest[:2] == ["-m", "sglang.launch_server"]:
        return "sglang", rest[2:]
    if rest[:2] == ["-m", "vllm.entrypoints.openai.api_server"]:
        return "vllm-native", rest[2:]
    if rest and Path(rest[0]).name == "vllm" and rest[1:2] == ["serve"]:
        return "vllm-native", rest[2:]
    if rest and Path(rest[0]).name == "main.py":
        tabby = settings.get("tabbyapi_path")
        if ("tabbyapi" in str(Path(rest[0]).parent).lower()
                or (tabby and Path(rest[0]).parent.resolve() == Path(tabby).expanduser().resolve())
                or _option(rest, "--backend") == "exllamav3"):
            return "exllamav3", rest[1:]
    return None


def _listener(process: psutil.Process, engine: str, args: list[str]) -> tuple[str, int] | None:
    net_connections = getattr(process, "net_connections", None) or process.connections
    try:
        sockets = {(conn.laddr.ip, conn.laddr.port) for conn in net_connections(kind="tcp")
                   if conn.status == psutil.CONN_LISTEN and conn.laddr}
    except psutil.AccessDenied:
        return None
    requested = _option(args, "--port")
    if requested is not None and not requested.isdecimal():
        return None
    port = int(requested) if requested else DEFAULT_PORTS[engine]
    candidates = [(host, bound) for host, bound in sockets if bound == port]
    if not candidates and (requested is None or port == 0) and len({bound for _, bound in sockets}) == 1:
        candidates = list(sockets)
    if not candidates:
        return None
    # Prefer IPv4 loopback or wildcard binds when a process listens on several addresses.
    return min(candidates, key=lambda item: (item[0] not in ("127.0.0.1", "0.0.0.0"), item[0]))


def _listener_url(host: str, port: int) -> tuple[str, bool]:
    address = ipaddress.ip_address(host)
    if address.is_unspecified:
        address = ipaddress.ip_address("127.0.0.1" if address.version == 4 else "::1")
    url_host = f"[{address}]" if address.version == 6 else str(address)
    return f"http://{url_host}:{port}", address.is_loopback


def scan(settings: dict, managed_pids: set[int]) -> list[dict]:
    detected = []
    with httpx.Client(timeout=0.3, trust_env=False) as client:
        for process in psutil.process_iter(("name", "cmdline")):
            if process.pid in managed_pids or not (args := process.info["cmdline"]):
                continue
            try:
                detected_engine = _engine(args, process.info["name"] or "", settings)
                if not detected_engine:
                    continue
                engine, flags = detected_engine
                started = psutil.Process(process.pid).create_time()
                listener = _listener(process, engine, flags)
                if not process.is_running():
                    continue
                port = listener[1] if listener else None
                url, loopback = _listener_url(*listener) if listener else (None, False)
            except (psutil.Error, OSError, ValueError):
                continue

            label = _option(flags, "--alias", "--served-model-name") or _option(
                flags, "--model", "-m", "--model-path", "--model-id", "--model-name", "--hf-repo", "-hf",
            )
            if not label and engine == "vllm-native" and flags and not flags[0].startswith("-"):
                label = flags[0]
            if label and (label.endswith(".gguf") or os.path.isabs(label)):
                label = Path(label).name
            if label and "://" in label:
                label = None
            health = None
            if loopback:
                try:
                    status = client.get(f"{url}/health").status_code
                    health = True if status == 200 else False if status == 503 else None
                except httpx.HTTPError:
                    pass  # A listening process can serve another health route or protocol.
            detected.append({
                "id": f"external-{process.pid}-{int(started * 1000)}",
                "managed": False, "engine": engine, "model": label or "Model name unavailable",
                "port": port, "pid": process.pid, "running": True, "healthy": health,
                "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
                "endpoint": f"{url}/v1" if url else None,
            })
    return sorted(detected, key=lambda server: (server["port"] is None, server["port"] or 0, server["pid"]))


def resolve_external(server_id: str, settings: dict) -> tuple[psutil.Process, str, str | None]:
    """Resolve the displayed process identity again immediately before use."""
    parts = server_id.split("-")
    if len(parts) != 3 or parts[0] != "external" or not all(p.isdecimal() for p in parts[1:]):
        raise LookupError("No such external server.")
    try:
        process = psutil.Process(int(parts[1]))
        if int(process.create_time() * 1000) != int(parts[2]):
            raise LookupError("The selected process has exited.")
        args = process.cmdline()
        detected = _engine(args, process.name(), settings) if args else None
        if not detected or not process.is_running():
            raise LookupError("The selected inference engine has exited.")
        if hasattr(os, "geteuid") and process.uids().effective != os.geteuid():
            raise PermissionError("This engine belongs to a different user.")
        engine, flags = detected
        listener = _listener(process, engine, flags)
        endpoint = _listener_url(*listener)[0] if listener else None
        return process, engine, endpoint
    except (psutil.NoSuchProcess, ValueError, OverflowError) as exc:
        raise LookupError("The selected process has exited.") from exc
    except psutil.AccessDenied as exc:
        raise PermissionError("The operating system denied access to this process.") from exc


def stop_external(process: psutil.Process) -> None:
    """Use the owning user service when it supervises this exact main process."""
    try:
        cgroup = Path(f"/proc/{process.pid}/cgroup").read_text()
    except OSError:
        cgroup = ""
    unit = next((line.rsplit("/", 1)[-1] for line in cgroup.splitlines()
                 if "/user@" in line and line.endswith(".service")), None)
    if unit and shutil.which("systemctl"):
        try:
            result = subprocess.run(["systemctl", "--user", "show", "--property=MainPID",
                                     "--value", "--", unit], capture_output=True, text=True, timeout=3)
            if result.returncode == 0 and result.stdout.strip() == str(process.pid) and process.is_running():
                stopped = subprocess.run(["systemctl", "--user", "stop", "--", unit],
                                         capture_output=True, timeout=35)
                if stopped.returncode:
                    raise RuntimeError(f"Could not stop {unit}.")
                process.wait(timeout=4)
                return
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Timed out contacting {unit}. Check its service status.") from exc
    # psutil verifies the PID and creation time before delivering the signal.
    try:
        process.terminate()
        process.wait(timeout=15)
    except psutil.NoSuchProcess:
        return
    except psutil.TimeoutExpired as exc:
        raise RuntimeError("The model is still shutting down. Refresh to check its status.") from exc
