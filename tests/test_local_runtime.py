"""Reproduce discovery failures through the public launcher API."""
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from local_llm_launcher import api, discovery
from local_llm_launcher.app import create_app


@pytest.fixture
def client():
    return TestClient(create_app(), base_url="http://127.0.0.1")


def test_models_include_nested_gguf_in_home_models(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(discovery, "DEFAULT_HF_HUB", tmp_path / "empty-hf-cache")
    monkeypatch.setattr(api, "get_hardware", lambda: {"engines": {}, "gpus": []})
    model_path = tmp_path / "models" / "quantized" / "Qwen3.8-27B-IQ4_KS.gguf"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"GGUF")
    api.settings.update({"gguf_folders": []})

    response = client.get("/api/models")

    assert response.status_code == 200
    model, = [model for model in response.json()["models"] if model["path"] == str(model_path)]
    assert model["format"] == "gguf"
    assert model["size_bytes"] == model_path.stat().st_size
    assert model["gguf_files"][0]["path"] == str(model_path)


def test_inventory_can_list_models_without_computing_fit(client, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(discovery, "DEFAULT_HF_HUB", tmp_path / "empty-hf-cache")
    monkeypatch.setattr(api, "get_hardware", lambda: {"engines": {"ikllama_path": "/bin/llama-server"}, "gpus": []})
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "Qwen-IQ4_KS.gguf").write_bytes(b"GGUF")

    response = client.get("/api/models?include_fit=false")

    assert response.status_code == 200
    model, = response.json()["models"]
    assert model["repo_id"] == "Qwen-IQ4_KS"
    assert model["recommended_engine"] == "ikllama"
    assert "fit" not in model


def test_models_merge_overlapping_folders_and_skip_incomplete_gguf(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(discovery, "DEFAULT_HF_HUB", tmp_path / "hf")
    cache = tmp_path / "llama-cache"
    cache.mkdir()
    monkeypatch.setenv("LLAMA_CACHE", str(cache))
    (cache / "other-Q4_K_M.gguf").write_bytes(b"GGUF")
    folder = tmp_path / "models" / "nested"
    folder.mkdir(parents=True)
    first = folder / "model-Q4_K_M-00001-of-00002.gguf"
    first.write_bytes(b"GGUF")
    (folder / "model-Q4_K_M-00002-of-00002.gguf").write_bytes(b"second")
    (folder / "incomplete-00001-of-00002.gguf").write_bytes(b"GGUF")
    (folder / "mmproj-model.gguf").write_bytes(b"GGUF")
    (folder / "empty.gguf").touch()

    models = discovery.list_installed([str(folder), str(cache)])

    assert {model.repo_id for model in models} == {"model-Q4_K_M", "other-Q4_K_M"}
    assert len(models) == 2
    sharded = next(model for model in models if model.path == str(first))
    assert sharded.size_bytes == 10
    assert sharded.gguf_files[0]["filename"] == first.name


def test_exit_needs_local_browser_intent_and_leaves_active_work_running(monkeypatch):
    exited = []
    app = create_app(extra_allowed_hosts=["launcher.example.ts.net"], on_exit=lambda: exited.append(True))
    headers = {"Origin": "http://127.0.0.1", "X-Launcher-Intent": "exit"}
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345)) as local:
        assert local.post("/api/exit").status_code == 403
        assert local.post("/api/exit", headers={**headers, "Origin": "http://localhost:8888"}).status_code == 403
        assert local.post("/api/exit", headers={**headers, "X-Forwarded-For": "127.0.0.1"}).status_code == 403
        assert local.post("/api/exit", headers={**headers, "Host": "launcher.example.ts.net"}).status_code == 403
        monkeypatch.setattr(api.servers, "list", lambda: [{"running": True}])
        assert local.post("/api/exit", headers=headers).status_code == 409
        assert not exited
        monkeypatch.setattr(api.servers, "list", lambda: [])
        assert local.post("/api/exit", headers=headers).status_code == 200
        assert exited == [True]


def test_settings_changes_require_the_launchers_origin_when_sent_by_a_browser(client):
    response = client.put("/api/settings", json={"lan_access": True}, headers={"Origin": "http://localhost:5555"})
    assert response.status_code == 403
    assert client.get("/api/settings").json()["lan_access"] is False

    response = client.put("/api/settings", json={"lan_access": True}, headers={"Origin": "http://127.0.0.1"})
    assert response.status_code == 200
    assert client.get("/api/settings").json()["lan_access"] is True


@pytest.mark.skipif(os.name != "posix", reason="Uses a symlinked CLI entry point and POSIX pipes")
def test_servers_find_external_llama_process_and_protect_its_lifecycle(client, tmp_path):
    executable = tmp_path / "llama-server"
    executable.symlink_to(sys.executable)
    secret = "unpublished-test-credential"
    listener = """
import http.server
server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
print(server.server_port, flush=True)
server.serve_forever()
"""
    with subprocess.Popen(
        [str(executable), "-c", listener, "--api-key", secret],
        stdout=subprocess.PIPE, text=True,
    ) as process:
        try:
            assert select.select([process.stdout], [], [], 5)[0], "test listener did not start"
            port = int(process.stdout.readline())

            response = client.get("/api/servers")

            assert response.status_code == 200
            match, = [entry for entry in response.json()["servers"] if entry["pid"] == process.pid]
            assert match["engine"] == "llamacpp"
            assert match["port"] == port
            assert match["managed"] is False
            assert secret not in response.text
            assert client.post(f"/api/servers/{match['id']}/stop").status_code == 404
            assert process.poll() is None
        finally:
            if process.poll() is None:
                process.terminate()
