"""Server process lifecycle: launch, monitor, tail logs, stop.

Adapted from vllm-cli's VLLMServer (https://github.com/Chen-zexi/vllm-cli by
Chen-zexi, MIT license), simplified: logs go straight to a file and are tailed
from disk, which survives GUI restarts.
"""
from __future__ import annotations

import os
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import psutil

from .. import catalog
from .credentials import argument_keys, read_env_file, read_key_file, redact, secret_values


class LocalServer:
    def __init__(
        self,
        server_id: str,
        engine: str,
        model_label: str,
        port: int,
        argv: List[str],
        env: Dict[str, str],
        log_dir: Path,
        container_name: Optional[str] = None,
        pid: Optional[int] = None,
        started_at: Optional[str] = None,
        log_path: Optional[str] = None,
        pid_create_time: Optional[float] = None,
        env_file: Optional[str] = None,
        watchdog_minutes: int = 0,
        config: Optional[Dict[str, Any]] = None,
        config_save_error: Optional[str] = None,
        load_status: str = "unknown",
        cwd: Optional[str] = None,
        api_key_file: Optional[str] = None,
    ) -> None:
        self.config, sanitization_error = catalog.safe_launch_config(engine, config) if config is not None else (None, None)
        self.config_save_error = config_save_error or sanitization_error
        self.load_status = load_status if load_status in ("unknown", "loading", "successful", "failed") else "unknown"
        self.server_id = server_id
        self.engine = engine
        self.model_label = model_label
        self.port = port
        self.cwd = cwd
        self.argv = argv
        self.env = env
        self.container_name = container_name
        self.process: Optional[subprocess.Popen] = None
        self.pid = pid
        self.pid_create_time = pid_create_time
        self.started_at = started_at
        self.env_file = Path(env_file) if env_file else None
        self.api_key_file = Path(api_key_file) if api_key_file else None
        self._secrets: list[str] = []
        # Minutes a frozen server may stay stuck before the watchdog stops it (0 = off).
        self.watchdog_minutes = watchdog_minutes
        self.stuck_since: Optional[float] = None
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if log_path:
            self.log_path = Path(log_path)
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = model_label.replace("/", "_")
            self.log_path = log_dir / f"{engine}_{safe}_{stamp}_{server_id}.log"

    # ------------------------------------------------------------------ control

    def _open_log(self):
        fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            if os.name == "posix":
                os.fchmod(fd, 0o600)
            return os.fdopen(fd, "ab")
        except OSError:
            os.close(fd)
            raise

    def start(self) -> bool:
        if self.is_running():
            return False
        env = os.environ.copy()
        env.update(self.env)
        self._secrets = secret_values(self.argv, env, self.env_file, self.engine)
        cmd = [sys.executable, "-m", "local_llm_launcher.engines.log_process"] if self._secrets else self.argv
        self.load_status = "loading"
        try:
            self.note("starting inference server")
            with self._open_log() as log_handle:
                self.process = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE if self._secrets else subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=self.cwd,
                    start_new_session=True,
                )
            self.pid = self.process.pid
            try:
                self.pid_create_time = psutil.Process(self.pid).create_time()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self.pid_create_time = None
            self.started_at = datetime.now(timezone.utc).isoformat()
            if self.process.stdin is not None:
                with self.process.stdin as stream:
                    stream.write(json.dumps({"argv": self.argv, "secrets": self._secrets}).encode())
            return True
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            self.load_status = "failed"
            if self.process is not None:
                self.stop()
            self.note(f"failed to start: {e}")
            return False

    def stop(self, timeout: float = 15.0) -> bool:
        # Docker containers need `docker stop`; killing the client can orphan them.
        if self.container_name:
            try:
                subprocess.run(["docker", "stop", "-t", "10", self.container_name],
                               capture_output=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
        pid = self.process.pid if self.process else self.pid
        if self.process is None and self.pid_create_time is not None and not self._pid_matches():
            self._cleanup_env_file()
            return True  # pid was recycled; never kill an innocent process
        if pid:
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    os.kill(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            deadline = time.time() + timeout
            while time.time() < deadline:
                if not self.is_running():
                    self._cleanup_env_file()
                    return True
                time.sleep(0.2)
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            time.sleep(0.3)
        if not self.is_running():
            self._cleanup_env_file()
        return not self.is_running()

    def _cleanup_env_file(self) -> None:
        """Remove launcher-owned credential files once the server is gone."""
        for attr in ("env_file", "api_key_file"):
            if path := getattr(self, attr):
                try:
                    path.unlink(missing_ok=True)
                    setattr(self, attr, None)
                except OSError:
                    pass

    # ------------------------------------------------------------------- status

    def is_running(self) -> bool:
        if self.process is not None:
            running = self.process.poll() is None
        elif self.pid:
            if self.pid_create_time is not None and not self._pid_matches():
                running = False  # pid recycled by an unrelated process
            else:
                try:
                    os.kill(self.pid, 0)
                    running = True
                except (ProcessLookupError, PermissionError, OSError):
                    running = False
        else:
            running = False
        if not running and self.started_at:
            self._cleanup_env_file()
        return running

    def _pid_matches(self) -> bool:
        """True only when the live process at self.pid has our stored start time."""
        try:
            return abs(psutil.Process(self.pid).create_time() - self.pid_create_time) < 1.0
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def exit_code(self) -> Optional[int]:
        if self.process is not None:
            return self.process.poll()
        return None

    def status(self) -> Dict[str, Any]:
        running = self.is_running()
        return {
            "id": self.server_id,
            "engine": self.engine,
            "model": self.model_label,
            "port": self.port,
            "config": self.config,
            "config_save_error": self.config_save_error,
            "load_status": self.load_status,
            "running": running,
            "pid": self.pid,
            "started_at": self.started_at,
            "exit_code": self.exit_code(),
            "log_path": str(self.log_path),
            "endpoint": f"http://127.0.0.1:{self.port}/v1",
        }

    def health(self) -> bool:
        try:
            r = httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def probe(self) -> str:
        """'ok', 'loading' (not answering yet, or answering 503), or 'stuck'.

        llama-server answers /health without its work loop, but /slots is queued on
        that loop. Any answer at all means the loop is alive; a request accepted and
        never answered means it froze. A refused connection is a server still loading.
        """
        base = f"http://127.0.0.1:{self.port}"
        try:
            if httpx.get(f"{base}/health", timeout=10.0).status_code != 200:
                return "loading"
            # Generous: the loop answers between micro-batches, and one micro-batch can
            # take most of a minute when llama.cpp has moved layers to the CPU.
            httpx.get(f"{base}/slots", timeout=60.0)
            return "ok"
        except httpx.TimeoutException:
            return "stuck"
        except httpx.HTTPError:
            return "loading"

    def note(self, text: str) -> None:
        """Append a launcher line to the server's log."""
        try:
            with self._open_log() as log_file:
                log_file.write(redact(f"[launcher] {datetime.now().isoformat()} {text}\n".encode(),
                                      self._secrets))
        except OSError:
            pass

    def tail_logs(self, n: int = 100) -> List[str]:
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 256 * 1024))
                data = f.read().decode("utf-8", errors="replace")
            lines = data.splitlines()
            return lines[-n:]
        except OSError:
            return []

    # -------------------------------------------------------------- persistence

    def to_record(self) -> Dict[str, Any]:
        return {
            "server_id": self.server_id,
            "engine": self.engine,
            "model_label": self.model_label,
            "port": self.port,
            "config": self.config,
            "config_save_error": self.config_save_error,
            "load_status": self.load_status,
            "env_keys": sorted(self.env.keys()),  # never persist env values (tokens)
            "container_name": self.container_name,
            "pid": self.pid,
            "pid_create_time": self.pid_create_time,
            "started_at": self.started_at,
            "log_path": str(self.log_path),
            "env_file": str(self.env_file) if self.env_file else None,
            "api_key_file": str(self.api_key_file) if self.api_key_file else None,
            "watchdog_minutes": self.watchdog_minutes,
        }

    @classmethod
    def from_record(cls, record: Dict[str, Any], log_dir: Path) -> "LocalServer":
        return cls(
            server_id=record["server_id"],
            engine=record["engine"],
            model_label=record["model_label"],
            port=record["port"],
            argv=[],
            env={},
            log_dir=log_dir,
            container_name=record.get("container_name"),
            pid=record.get("pid"),
            started_at=record.get("started_at"),
            log_path=record.get("log_path"),
            pid_create_time=record.get("pid_create_time"),
            env_file=record.get("env_file"),
            api_key_file=record.get("api_key_file"),
            watchdog_minutes=int(record.get("watchdog_minutes") or 0),
            config=record.get("config"),
            config_save_error=record.get("config_save_error"),
            load_status=record.get("load_status", "unknown"),
        )

    def auth_headers(self) -> dict[str, str]:
        keys = argument_keys(self.argv, self.engine) or read_key_file(self.api_key_file)
        env = {**os.environ, **self.env, **read_env_file(self.env_file)} if self.argv else read_env_file(self.env_file)
        if not self.argv and self.pid_create_time is not None and self._pid_matches():
            try:
                env.update(psutil.Process(self.pid).environ())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        env_name = ("LLAMA_API_KEY" if self.engine == "llamacpp" else
                    "VLLM_API_KEY" if self.engine.startswith("vllm") else "API_KEY" if self.engine == "tgi" else None)
        if env_name and env.get(env_name):
            value = env[env_name]
            keys.extend(argument_keys(["--api-key", value], self.engine) if env_name == "LLAMA_API_KEY" else [value])
        return {"Authorization": f"Bearer {keys[0]}"} if keys else {}
