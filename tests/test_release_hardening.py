import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from local_llm_launcher import hardware
from local_llm_launcher.config import Settings
from local_llm_launcher.engines import llamacpp, vllm_docker, vllm_native
from local_llm_launcher.engines.base import LocalServer
from local_llm_launcher.registry import ServerManager, find_free_port


MODEL = {"repo_id": "test/model", "format": "gguf", "path": "/tmp/test-model.gguf"}


def test_independent_settings_instances_merge_updates(tmp_path):
    first, second = Settings(tmp_path), Settings(tmp_path)
    first.append_record("favorites", {"id": "one"})
    second.update({"lan_access": True})
    second.append_record("favorites", {"id": "two"})
    saved = Settings(tmp_path).data
    assert saved["lan_access"] is True
    assert saved["favorites"] == [{"id": "one"}, {"id": "two"}]


def test_corrupt_settings_are_preserved_by_a_failed_update(tmp_path):
    settings = Settings(tmp_path)
    broken = '{"favorites":[{"id":"existing"}]'
    settings.path.write_text(broken)
    with pytest.raises(ValueError, match="settings.json"):
        settings.update({"lan_access": True})
    assert settings.path.read_text() == broken


def test_second_gui_cannot_own_the_same_registry(tmp_path):
    port = find_free_port(49730)
    env = {**os.environ, "LOCAL_LLM_LAUNCHER_HOME": str(tmp_path)}
    argv = [sys.executable, "-m", "local_llm_launcher", "--no-browser", "--port", str(port)]
    with subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as first:
        try:
            import httpx

            for _ in range(100):
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/api/about", timeout=0.3).is_success:
                        break
                except httpx.HTTPError:
                    time.sleep(0.05)
            else:
                pytest.fail("First launcher failed to start")
            with subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as second:
                try:
                    out, err = second.communicate(timeout=3)
                    assert second.returncode != 0
                    assert "already running" in out + err
                finally:
                    if second.poll() is None:
                        second.terminate()
        finally:
            first.terminate()


def test_registry_write_failure_stops_spawned_process(tmp_path, monkeypatch):
    manager = ServerManager(tmp_path)
    monkeypatch.setattr(manager, "build_spec", lambda *args: {
        "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
        "env": {}, "port": 45124,
    })
    children = []

    def fail():
        child, = manager.servers.values()
        children.append(child)
        assert child.is_running()
        raise OSError("registry read-only")

    monkeypatch.setattr(manager, "_save", fail)
    try:
        with pytest.raises(RuntimeError, match="save.*server|server.*record"):
            manager.launch("llamacpp", MODEL, {})
        assert manager.list() == []
        assert len(children) == 1 and not children[0].is_running()
    finally:
        for child in children:
            if child.is_running():
                child.stop()


def test_api_keys_are_delivered_in_private_channels():
    key = "test-only-launch-key"
    for engine in ("llamacpp", "ikllama"):
        spec = llamacpp.build(MODEL, {"api_key": key}, engine=engine)
        assert key not in spec["argv"]
        path = Path(spec["argv"][spec["argv"].index("--api-key-file") + 1])
        try:
            assert path.read_text() == key + "\n"
            assert path.stat().st_mode & 0o777 == 0o600
        finally:
            path.unlink()
    spec = vllm_native.build(MODEL, {"api_key": key})
    assert key not in spec["argv"] and spec["env"]["VLLM_API_KEY"] == key
    spec = vllm_docker.build(MODEL, {"api_key": key})
    path = Path(spec["env_file"])
    try:
        assert key not in spec["argv"]
        assert path.read_text() == f"VLLM_API_KEY={key}\n"
        assert path.stat().st_mode & 0o777 == 0o600
    finally:
        path.unlink()


def test_persisted_process_and_engine_output_do_not_include_keys(tmp_path):
    key = "test-only-raw-engine-key"
    argv = [sys.executable, "-c", "import sys; print('engine auth ' + sys.argv[-1]); print('ready')",
            "--api-key", key]
    server = LocalServer("test", "vllm-native", "test/model", 45124, argv, {}, tmp_path,
                         config={"extra_args": f"--api-key {key}"})
    assert server.start()
    assert server.process.wait(timeout=10) == 0
    assert key not in json.dumps(server.to_record())
    assert key not in server.log_path.read_text()
    assert any("ready" == line for line in server.tail_logs())
    assert server.log_path.stat().st_mode & 0o777 == 0o600


def test_upgrade_removes_legacy_credentials_from_disk(tmp_path):
    key = "test-only-historical-key"
    manager = ServerManager(tmp_path)
    server = LocalServer("old", "vllm-native", "test/model", 45124, [], {}, manager.log_dir)
    server.log_path.write_text(f"[launcher] old starting: vllm --api-key {key}\n"
                               f"engine printed {key}\nordinary diagnostic\n")
    manager.state_file.write_text(json.dumps([
        {**server.to_record(), "argv": ["vllm", "--api-key", key]},
    ]))
    upgraded = ServerManager(tmp_path)
    assert key not in upgraded.state_file.read_text()
    assert key not in server.log_path.read_text()
    assert "ordinary diagnostic" in server.log_path.read_text()
    assert upgraded.state_file.stat().st_mode & 0o777 == 0o600


def test_hardware_refresh_skips_llama_device_probe_when_vram_is_tight(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.touch()
    gpus = [hardware.GpuInfo("RTX 5000", 16384, 1500, "7.5", 0),
            hardware.GpuInfo("RTX 4000", 8192, 95, "7.5", 1)]
    monkeypatch.setattr(hardware, "_detect_nvidia", lambda: gpus)
    monkeypatch.setattr(hardware, "find_llamacpp", lambda _: str(binary))
    called = []

    def run(args, **kwargs):
        if args[0] == str(binary):
            called.append(args[1])
        return subprocess.CompletedProcess(args, 0, stdout="CUDA0: RTX 5000\n", stderr="")

    monkeypatch.setattr(hardware.subprocess, "run", run)
    assert hardware.detect_hardware().llama_devices == []
    assert "--list-devices" not in called
    monkeypatch.setattr(hardware, "_detect_nvidia", lambda: [])
    real_which = hardware.shutil.which
    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else real_which(name))
    assert hardware.detect_hardware().llama_devices == []
    assert "--list-devices" not in called
    monkeypatch.setattr(hardware, "_detect_nvidia", lambda: gpus)
    gpus[1].vram_free_mb = 1500
    assert hardware.detect_hardware().llama_devices[0]["name"] == "CUDA0"
    assert called.count("--list-devices") == 1
