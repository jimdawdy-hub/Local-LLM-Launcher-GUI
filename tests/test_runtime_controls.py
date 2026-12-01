import os
import subprocess
import sys

import psutil
import pytest
from fastapi.testclient import TestClient

from local_llm_launcher.app import create_app

LOCAL = {"X-Launcher-Intent": "model-control", "Origin": "http://127.0.0.1"}


@pytest.mark.skipif(os.name != "posix", reason="POSIX subprocess fixture")
@pytest.mark.parametrize("clear", [False, True])
def test_explicit_controls_stop_only_the_selected_external_engine(tmp_path, clear):
    command = tmp_path / "llama-server"
    command.symlink_to(sys.executable)
    script = "import socket,time; s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); print('ready',flush=True); time.sleep(60)"
    with subprocess.Popen([str(command), "-c", script], stdout=subprocess.PIPE) as proc:
        try:
            assert proc.stdout.readline() == b"ready\n"
            client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 8102))
            record = next(s for s in client.get("/api/servers").json()["servers"] if s.get("pid") == proc.pid)
            sid = record["id"]
            url = "/api/gpu/clear" if clear else f"/api/servers/{sid}/stop-model"
            body = {"ids": [sid]} if clear else {}
            assert client.post(url, json=body).status_code == 403
            assert client.post(f"/api/servers/{sid}0/stop-model", json={}, headers=LOCAL).status_code == 404
            assert proc.poll() is None
            response = client.post(url, json=body, headers=LOCAL)
            assert response.status_code == 200, response.text
            if clear:
                assert response.json()["stopped"] == [sid]
                assert response.json()["failed"] == []
            proc.wait(timeout=5)
            assert not psutil.pid_exists(proc.pid)
        finally:
            if proc.poll() is None:
                proc.terminate()


@pytest.mark.parametrize("flag", ["--list-devices", "--version", "--help"])
def test_llama_diagnostic_is_not_a_model_control_target(flag):
    from local_llm_launcher import runtime
    assert runtime._engine(["/bin/llama-server", flag], "llama-server", {}) is None
