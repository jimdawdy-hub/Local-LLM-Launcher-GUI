"""Version labels must describe the image that a builder actually starts."""
import sys
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from local_llm_launcher import engine_versions
from local_llm_launcher.app import create_app


def test_source_builds_show_revision_when_known(monkeypatch):
    monkeypatch.setattr(engine_versions, "_run", lambda *a, **kw: "version: 0 (unknown)")
    assert engine_versions._llama_version("llama-server") is None
    monkeypatch.setattr(engine_versions, "_run", lambda *a, **kw: "version: 3150 (fa3ca5b)")
    assert engine_versions._llama_version("llama-server") == "fa3ca5b"


def test_docker_tag_uses_exact_image(monkeypatch):
    calls = []

    def run(argv, **_kwargs):
        calls.append(argv)
        if argv[3] == "ghcr.io/huggingface/text-generation-inference:3.3.7":
            return '{"org.opencontainers.image.version":"3.3.7"}'
        return ""

    monkeypatch.setattr(engine_versions, "_run", run)
    assert engine_versions._docker_tag("ghcr.io/huggingface/text-generation-inference:3.3.7") == "3.3.7"
    assert engine_versions._docker_tag("vllm/vllm-openai:latest") is None
    assert calls == [
        ["docker", "image", "inspect", "ghcr.io/huggingface/text-generation-inference:3.3.7",
         "--format", "{{json .Config.Labels}}"],
        ["docker", "image", "inspect", "vllm/vllm-openai:latest",
         "--format", "{{json .Config.Labels}}"],
    ]


def test_latest_release_lookup_caches_success_and_keeps_last_value_on_failure(monkeypatch):
    calls = []
    now = [1000.0]
    offline = [False]

    def get(url, **_kwargs):
        calls.append(url)
        if offline[0]:
            raise httpx.ConnectError("offline")
        data = {"sha": "abcd1234" * 5} if url.endswith("/commits/HEAD") else {"tag_name": "v1.2.3"}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    monkeypatch.setattr(engine_versions, "_cache", {"at": 0.0, "latest": {}})
    monkeypatch.setattr(engine_versions.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(engine_versions.httpx, "get", get)

    first = engine_versions._latest_versions()
    assert set(first) == set(engine_versions.REPOS)
    assert first["ikllama"] == first["tabbyapi"] == "abcd123"
    assert first["exllamav3"] == first["llamacpp"] == first["sglang"] == first["vllm"] == "1.2.3"
    assert len(calls) == len(engine_versions.REPOS)
    assert engine_versions._latest_versions() == first
    assert len(calls) == len(engine_versions.REPOS)

    now[0] += 3601
    offline[0] = True
    assert engine_versions._latest_versions() == first
    assert len(calls) == 2 * len(engine_versions.REPOS)


def test_vllm_version_visible_when_installed_for_one_user(tmp_path, monkeypatch):
    executable = tmp_path / "vllm"
    executable.write_text(f"#!{sys.executable}\n")
    monkeypatch.setattr(engine_versions, "_run", lambda argv, **kw: "" if "-I" in argv else "0.22.0")
    assert engine_versions._python_package_version("vllm", str(executable)) == "0.22.0"


def test_tabby_revision_is_separate_from_engine_package(tmp_path, monkeypatch):
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o755)
    (tmp_path / "main.py").touch()

    def run(argv, **kwargs):
        if argv[0] == str(python) and "exllamav3" in argv[-1]:
            return "1.7.5"
        if argv[0] == "git":
            return "cafe123"
        return ""

    monkeypatch.setattr(engine_versions, "_run", run)
    monkeypatch.setattr(engine_versions, "_latest_versions", lambda: {
        "ikllama": "abc1234", "exllamav3": "1.7.6", "tabbyapi": "def1234"})
    assert engine_versions.get_versions(tabbyapi_path=str(tmp_path))["tabbyapi"]["installed"] is None
    (tmp_path / ".git").mkdir()
    versions = engine_versions.get_versions(tabbyapi_path=str(tmp_path))
    assert versions["ikllama"]["latest"] == "abc1234"
    assert versions["exllamav3"] == {"installed": "1.7.5", "latest": "1.7.6"}
    assert versions["tabbyapi"] == {"installed": "cafe123", "latest": "def1234"}


def test_engine_versions_endpoint_passes_detected_paths(monkeypatch):
    import local_llm_launcher.api as api

    captured = {}

    def get_versions(llama_binary, vllm_binary, *, ik_binary, tabbyapi_path, local_paths):
        assert set(local_paths) == {"strata", "ninfer", "tensorfold"}
        captured.update(llama=llama_binary, vllm=vllm_binary, ik=ik_binary, tabby=tabbyapi_path)
        return {"llamacpp": {"installed": "0.7.0", "latest": "0.7.0"}}

    monkeypatch.setattr(api, "get_hardware", lambda: {"engines": {
        "llamacpp_path": "/bin/llama-server", "ikllama_path": "/opt/ik/bin/llama-server",
        "tabbyapi_path": "/opt/tabbyAPI",
    }})
    monkeypatch.setattr(api.engine_versions, "get_versions", get_versions)
    response = TestClient(create_app(), base_url="http://127.0.0.1").get("/api/engine-versions")
    assert response.status_code == 200
    assert response.json()["llamacpp"] == {"installed": "0.7.0", "latest": "0.7.0"}
    assert captured["llama"] == "/bin/llama-server"
    assert captured["ik"] == "/opt/ik/bin/llama-server"
    assert captured["tabby"] == "/opt/tabbyAPI"
