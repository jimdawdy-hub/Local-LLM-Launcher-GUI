"""The native tools use different model inputs and loopback-only launch commands."""
import json

import pytest

from local_llm_launcher.engines import alternatives


def test_find_respects_path_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path.parent)
    for name in ("strata", "ninfer-serve", "tensorfold-native", "custom version"):
        binary = tmp_path / name
        binary.touch(mode=0o755)
    assert alternatives.find("strata") == str(tmp_path / "strata")
    assert alternatives.find("ninfer") == str(tmp_path / "ninfer-serve")
    assert alternatives.find("tensorfold") == str(tmp_path / "tensorfold-native")
    assert alternatives.find("tensorfold", "~/custom version") == str(tmp_path / "custom version")
    assert alternatives.find("tensorfold", "~/missing") is None
    assert alternatives.find("tensorfold", "./tensorfold-native") is None


def test_strata_uses_foreground_run_config(tmp_path):
    path = tmp_path / "strata-chat model.json"
    model = {"format": "strata", "path": str(path)}
    run = {"exe": "component:strata-engine", "tokenizer": "tokenizer", "args": ["--max-context", "8192"]}
    path.write_text(json.dumps(run))
    spec = alternatives.build("strata", model, {"max_queue": 0}, "strata")
    assert spec["argv"] == ["strata", "serve", "--config", str(path), "--offline",
                            "--host", "127.0.0.1", "--max-queue", "0", "--port", "8095"]
    assert spec["health_url"] == "http://127.0.0.1:8095/health"
    with pytest.raises(ValueError, match="trusted"):
        alternatives.build("strata", {**model, "source": "hf-cache"}, {}, "strata")
    for invalid in ({}, {**run, "before_load": ["tool"]}, {**run, "args": ["--slots", "2"]}):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="Strata"):
            alternatives.build("strata", model, {"parallel": 1}, "strata")


def test_ninfer_uses_main_file_and_can_disable_prompt_reuse(tmp_path):
    path = tmp_path / "my model.ninfer"
    path.touch()
    model = {"format": "ninfer", "path": str(path)}
    config = {"port": 8222, "context_length": 4096, "parallel": 2, "enable_prefix_caching": False}
    spec = alternatives.build("ninfer", model, config, "ninfer-serve")
    assert spec["argv"] == ["ninfer-serve", str(path), "--host", "127.0.0.1", "--port", "8222",
                            "--max-context", "4096", "--max-concurrency", "2", "--no-prefix-reuse"]
    assert spec["port"] == 8222
    with pytest.raises(ValueError, match="main file"):
        alternatives.build("ninfer", {**model, "path": str(path) + ".part-0001"}, {}, "ninfer-serve")


def test_tensorfold_checks_local_files_and_flags(tmp_path):
    model = {"format": "safetensors", "path": str(tmp_path)}
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="safetensors"):
        alternatives.build("tensorfold", model, {}, "tensorfold")
    (tmp_path / "model.safetensors").touch()
    config = {"context_length": 2048, "enable_multimodal": True, "no_drafts": True}
    spec = alternatives.build("tensorfold", model, config, "tensorfold")
    assert spec["argv"] == ["tensorfold", "serve", str(tmp_path), "--no-pull", "--host", "127.0.0.1",
                            "--context", "2048", "--vision", "--no-drafts", "--port", "8080"]
    for invalid in ({"context_length": True}, {"parallel": 0}, {"no_drafts": "false"}, {"port": 65536}):
        with pytest.raises(ValueError):
            alternatives.build("tensorfold", model, invalid, "tensorfold")


@pytest.mark.parametrize("engine", alternatives.ENGINES)
def test_refuse_remote_binding_and_unsupported_models(tmp_path, engine):
    model = {"format": "gguf", "path": str(tmp_path / "weights.gguf")}
    with pytest.raises(ValueError, match="127.0.0.1"):
        alternatives.build(engine, model, {"host": "0.0.0.0"}, engine)
    with pytest.raises(ValueError, match="Extra arguments"):
        alternatives.build(engine, model, {"extra_args": "--host 0.0.0.0"}, engine)
    with pytest.raises(ValueError, match="Settings"):
        alternatives.build(engine, model, {}, None)
    with pytest.raises(ValueError, match="Strata|ninfer|TensorFold"):
        alternatives.build(engine, model, {}, engine)


def test_selected_paths_are_explicit_and_do_not_publish_profile_contents(tmp_path):
    from local_llm_launcher import discovery

    profile = tmp_path / "config.json"
    profile.write_text('{"api_key":"example"}')
    (tmp_path / "weights.safetensors").write_bytes(b"test")
    model = tmp_path / "large.ninfer"
    model.write_bytes(b"test")
    (tmp_path / "large.ninfer.part-0001").write_bytes(b"part")
    assert not discovery.scan_gguf_folder(tmp_path)
    entries = discovery.selected_models([str(profile), str(model), str(tmp_path), str(profile)])
    assert [(m.source, m.size_bytes) for m in entries] == [("strata", 0), ("ninfer", 8), ("tensorfold", 4)]
    assert "api_key" not in json.dumps(entries[0].to_dict())


@pytest.mark.parametrize("engine", ["strata", "ninfer", "tensorfold"])
def test_settings_to_model_to_launch(tmp_path, monkeypatch, engine):
    from fastapi.testclient import TestClient
    from local_llm_launcher import api, discovery
    from local_llm_launcher.app import create_app
    from local_llm_launcher.engines.base import LocalServer

    binary = tmp_path / engine
    binary.touch(mode=0o755)
    profile = tmp_path / "run.json"
    profile.write_text(json.dumps({"exe": "local", "args": [], "tokenizer": "local"}))
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "weights.safetensors").write_bytes(b"sample")
    model = tmp_path / "local.ninfer"
    model.write_bytes(b"sample")
    selected = {"strata": profile, "ninfer": model, "tensorfold": tmp_path}[engine]
    monkeypatch.setattr(discovery, "list_installed", lambda *_: [])
    monkeypatch.setattr(api.hardware, "find_tabbyapi", lambda *_: None)
    monkeypatch.setattr(LocalServer, "start", lambda self: True)
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    assert client.patch("/api/settings", json={engine+"_path": str(binary),
                                               "local_model_paths": [str(selected)], "lan_access": True}).is_success
    assert client.get("/api/hardware").json()["engines"][engine+"_path"] == str(binary)
    entry, = client.get("/api/models").json()["models"]
    assert entry["recommended_engine"] == engine
    assert entry["fit"] == "yellow"
    params = {"engine_mode": engine, "repo_id": entry["repo_id"]}
    assert client.post("/api/advise", json={**params, "engine": engine, "config": {}}).json()["budget"]["fit_unknown"]
    response = client.post("/api/servers", json=params)
    assert response.status_code == 200, response.text
    argv = api.servers.get(response.json()["id"]).argv
    assert argv[0] == str(binary)
    assert str(selected) in argv and "127.0.0.1" in argv and "0.0.0.0" not in argv
