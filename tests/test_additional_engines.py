import sys

from fastapi.testclient import TestClient
import pytest

from local_llm_launcher import api, cli_options, hardware
from local_llm_launcher.app import create_app
from local_llm_launcher.registry import ServerManager


@pytest.fixture
def ik_server(tmp_path):
    binary = tmp_path / "ik_llama.cpp-test" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("""#!/bin/sh
case "$1" in
  --help)
    cat <<'EOF'
usage: llama-server [options]
  -m, --model FNAME            model path
  --host ADDR                   bind address
  -sm, --split-mode SPLIT_MODE  layer, graph or none
  -ts, --tensor-split SPLIT     GPU proportions
  -ngl N, --gpu-layers N
                               layers to offload
  --port N                     port
  --spec-type SPEC[:k=v,...]    speculative stage
                               types: none, draft, mtp, suffix
  -mqkv,  --merge-qkv           fuse projections
  --ctx-ckpt N, --ctx-checkpoints N
                               context checkpoints
  --validate-quants            validate input; see --first-doc-only, --other-doc-only
EOF
    exit 1 ;;
  --version) echo 'version: 1 (test-ik)' ;;
esac
""")
    binary.chmod(0o755)
    return binary


def test_discovers_ik_as_separate_build(tmp_path, monkeypatch, ik_server):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    projects = tmp_path / "Projects"
    projects.mkdir()
    ik_server.parents[2].rename(projects / ik_server.parents[2].name)
    assert hardware.find_ikllama() == str(projects / ik_server.relative_to(tmp_path))


def test_ik_catalog_and_launch_use_the_forks_cli(tmp_path, monkeypatch, ik_server):
    monkeypatch.setattr(api, "get_hardware", lambda: {"engines": {"ikllama_path": str(ik_server)}})
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    response = client.get("/api/catalog/ikllama")
    assert response.status_code == 200
    catalog = response.json()
    flags = {f["key"]: f for f in catalog["flags"]}
    assert flags["split_mode"]["choices"] == [None, "layer", "graph", "none"]
    assert flags["n_gpu_layers"]["flag"] == "--gpu-layers"
    assert "no_mmproj" not in flags
    upstream = {flag["flag"]: flag for flag in catalog["upstream_flags"]}
    assert upstream["--ctx-checkpoints"]["argument"] == "N"
    assert upstream["--merge-qkv"]["argument"] == ""
    assert "--other-doc-only" not in upstream
    assert "--gpu-layers" not in upstream

    model = {"repo_id": "Test IQ4_KS", "path": "/weights/model.gguf", "format": "gguf"}
    config = {"n_gpu_layers": 99, "split_mode": "graph", "tensor_split": "2,1",
              "port": 8766, "extra_args": "--merge-qkv --ctx-checkpoints 32"}
    spec = ServerManager(tmp_path).build_spec("ikllama", model, config, ikllama_binary=str(ik_server))
    assert spec["argv"] == [str(ik_server), "-m", model["path"], "--host", "127.0.0.1",
                           "--gpu-layers", "99", "--split-mode", "graph", "--tensor-split", "2,1",
                           "--port", "8766", "--merge-qkv", "--ctx-checkpoints", "32"]
    with pytest.raises(ValueError, match="graph"):
        ServerManager(tmp_path).build_spec("ikllama", model, {**config, "split_mode": "tensor"},
                                           ikllama_binary=str(ik_server))


def test_latest_reference_flags_available_without_a_binary(monkeypatch):
    monkeypatch.setattr(api, "get_hardware", lambda: {"engines": {}})
    monkeypatch.setattr(api.hardware.shutil, "which", lambda _name: None)
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    for engine, new_flags in (
        ("llamacpp", {"--models-memory-margin", "--spec-draft-n-ubatch", "--moe-cache-cpu-share",
                      "--shard", "--ui-agent", "--media-allow-private-urls", "--tts-lang", "--tts-voice"}),
        ("vllm", {"--cache-aware-admission-threshold", "--cache-aware-admission-window",
                  "--checkpoint-prepare-on-startup", "--enable-extensible-kv-cache",
                  "--headless-client-handshake-address", "--max-num-inflight-kv-loads",
                  "--monokernel", "--shuffle-safetensors-files", "--sleep-mode-backend",
                  "--watchdog-config"}),
    ):
        body = client.get(f"/api/catalog/{engine}").json()
        assert new_flags <= {f["flag"] for f in body["upstream_flags"]}
        assert body["upstream_source"]["kind"] == "reference"


def test_help_preserves_aliases_and_metavars_without_reading_prose():
    help_text = """  -ngl N,  --gpu-layers N        layers to offload
  --foo, --no-foo                 see --other, --documentation
  --list ITEM [ITEM ...]
                                        --example false
"""
    options = {item["flag"]: item for item in cli_options.parse_help(help_text)}
    assert set(options) == {"-ngl", "--gpu-layers", "--foo", "--no-foo", "--list"}
    assert options["--gpu-layers"]["aliases"] == ["-ngl", "--gpu-layers"]
    assert options["--gpu-layers"]["argument"] == "N"
    assert options["--no-foo"]["argument"] == ""
    assert options["--list"]["argument"] == "ITEM [ITEM ...]"


def test_vllm_catalog_distinguishes_live_options_from_reference(tmp_path):
    binary = tmp_path / "vllm"
    binary.write_text("""#!/bin/sh
[ "$1 $2" = "serve --help=all" ] || exit 1
printf '%s\n' '  --host HOST' '  --port PORT' '  --runtime-only VALUE'
""")
    binary.chmod(0o755)
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    assert client.patch("/api/settings", json={"vllm_path": str(binary)}).status_code == 200
    native = client.get("/api/catalog/vllm").json()
    flags = {item["flag"]: item for item in native["upstream_flags"]}
    assert flags["--runtime-only"] == {"flag": "--runtime-only", "argument": "VALUE",
                                       "available": True}
    assert flags["--watchdog-config"]["available"] is False
    assert "--host" not in flags and "--port" not in flags
    docker = client.get("/api/catalog/vllm?mode=vllm-docker").json()
    assert docker["upstream_source"]["kind"] == "reference"
    assert "--runtime-only" not in {item["flag"] for item in docker["upstream_flags"]}


def test_sglang_picker_excludes_managed_arguments_and_marks_sensitive_options():
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    body = client.get("/api/catalog/sglang").json()
    options = {item["flag"]: item for item in body["upstream_flags"]}
    assert "--disable-prefill-cuda-graph" in options
    assert options["--tool-server"]["manual"]
    assert not {"--host", "--port", "--model-path", "--api-key", "--admin-api-key",
                "--ssl-keyfile-password", "--disable-multimodal"} & options.keys()


def test_current_engine_controls_only_emit_on_request():
    from local_llm_launcher.engines._args import build_args_and_env

    for engine, config, expected in [
        ("llamacpp", {"no_chat_input_special": True}, ["--no-chat-input-special"]),
        ("llamacpp", {"jinja": False}, ["--no-jinja"]),
        ("ikllama", {"mtmd_flash_attn": "off", "color": True, "moe_cache_mib": 512},
         ["--mtmd-flash-attn", "off", "--color", "--moe-cache-mib", "512"]),
        ("vllm", {"release_weight_page_cache": True, "attention_backend": "CAKE"},
         ["--release-weight-page-cache", "--attention-backend", "CAKE"]),
        ("sglang", {"disable_multimodal": True, "weight_loader_drop_cache_after_load": True},
         ["--disable-multimodal", "--weight-loader-drop-cache-after-load"]),
        ("exllamav3", {"sparse_kv_sysmem_layers": 4}, ["--sparse-kv-sysmem-layers", "4"]),
        ("tgi", {"max_batch_prefill_tokens": 4096}, ["--max-batch-prefill-tokens", "4096"]),
    ]:
        assert build_args_and_env(engine, {})[0] == []
        assert build_args_and_env(engine, config)[0] == expected


def test_unavailable_chat_toggle_in_a_saved_setup_can_be_detected(ik_server, monkeypatch):
    from local_llm_launcher.engines import llamacpp

    monkeypatch.setattr(api, "get_hardware", lambda: {"engines": {"llamacpp_path": str(ik_server)}})
    flags = {entry["key"]: entry for entry in api.api_catalog("llamacpp")["flags"]}
    assert not flags["no_chat_input_special"]["available"]
    with pytest.raises(ValueError, match="--no-chat-input-special"):
        llamacpp.build({"path": "test.gguf"}, {"no_chat_input_special": True}, str(ik_server))
    assert "--no-chat-input-special" not in llamacpp.build(
        {"path": "test.gguf"}, {"no_chat_input_special": False}, str(ik_server))["argv"]


def test_pasted_control_tokens_require_jinja():
    from local_llm_launcher.engines import llamacpp

    with pytest.raises(ValueError, match="chat template"):
        llamacpp.build({"path": "test.gguf"}, {"no_chat_input_special": True, "jinja": False})


def test_removed_switches_are_not_offered_as_raw_flags():
    help_text = "--draft, --draft-max N    the argument has been removed. use --spec-draft-n-max"
    assert not cli_options.parse_help(help_text)
    assert "--draft-max" not in {o["flag"] for o in cli_options.reference("llamacpp")["options"]}


@pytest.mark.parametrize("legacy, current", [("glm45", "glm"), ("qwen25", "qwen")])
def test_sglang_legacy_tool_names_still_launch(legacy, current):
    from local_llm_launcher.engines import sglang

    cfg = {"tool_call_parser": legacy, "reasoning_parser": "glm45"}
    argv = sglang.build({"repo_id": "test"}, cfg)["argv"]
    assert argv[argv.index("--tool-call-parser") + 1] == current
    assert argv[argv.index("--reasoning-parser") + 1] == "glm45"
    assert cfg["tool_call_parser"] == legacy
    with pytest.raises(ValueError, match="multimodal"):
        sglang.build({"repo_id": "test"}, {"enable_multimodal": True, "disable_multimodal": True})


def test_tabbyapi_launch_binds_loopback_and_uses_local_model(tmp_path):
    checkout = tmp_path / "tabbyAPI"
    interpreter = checkout / "venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    (checkout / "main.py").touch()
    model_dir = tmp_path / "models" / "Qwen EXL3"
    model_dir.mkdir(parents=True)
    model = {"repo_id": "local/qwen", "format": "safetensors", "path": str(model_dir)}
    assert hardware.find_tabbyapi(str(checkout)) == str(checkout)
    manager = ServerManager(tmp_path)
    spec = manager.build_spec("exllamav3", model, {"port": 5001, "max_seq_len": 8192, "cache_mode": "8,4"},
                              tabbyapi_path=str(checkout))
    argv = spec["argv"]
    assert argv[:2] == [str(interpreter), str(checkout / "main.py")]
    assert spec["cwd"] == str(checkout)
    for flag, value in {"--host": "127.0.0.1", "--port": "5001", "--model-dir": str(model_dir.parent),
                        "--model-name": model_dir.name, "--backend": "exllamav3",
                        "--disable-auth": "true", "--log-auth-keys": "false",
                        "--max-seq-len": "8192", "--cache-mode": "8,4"}.items():
        assert argv[argv.index(flag) + 1] == value
    with pytest.raises(ValueError, match="loopback"):
        manager.build_spec("exllamav3", model, {"host": "0.0.0.0"}, tabbyapi_path=str(checkout))
    with pytest.raises(ValueError, match="safetensors"):
        manager.build_spec("exllamav3", {**model, "format": "gguf"}, {}, tabbyapi_path=str(checkout))


def test_tabbyapi_model_folder_and_launch_endpoints(tmp_path, monkeypatch):
    checkout = tmp_path / "tabbyAPI"
    interpreter = checkout / "venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    model = checkout / "models" / "Model EXL3"
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"quantization_config":{"quant_method":"exl3"}}')
    (model / "model.safetensors").write_bytes(b"test model")
    # Real process and HTTP server. The GPU runtime is independent of the lifecycle test.
    (checkout / "main.py").write_text("""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

p = argparse.ArgumentParser()
for option in ('model-dir', 'model-name', 'host', 'port'):
    p.add_argument('--' + option, required=True)
args, _ = p.parse_known_args()
assert Path.cwd() == Path(__file__).parent
assert (Path(args.model_dir) / args.model_name / 'model.safetensors').is_file()

class Handler(BaseHTTPRequestHandler):
    def reply(self, value):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

    def do_GET(self):
        self.reply({'ok': True})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert 'model' not in request
        self.reply({'choices': [{'message': {'content': 'Hello from TabbyAPI'}}]})

HTTPServer((args.host, int(args.port)), Handler).serve_forever()
""")
    monkeypatch.setattr(api.discovery, "list_installed", lambda _: [])
    monkeypatch.setattr(api, "get_hardware", lambda: {
        "engines": {"tabbyapi_path": str(checkout)}, "gpus": [], "numa": {},
    })
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    assert client.patch("/api/settings", json={"tabbyapi_path": str(checkout)}).status_code == 200
    models = client.get("/api/models").json()["models"]
    assert [(m["repo_id"], m["recommended_engine"]) for m in models] == [
        ("tabby/Model EXL3", "exllamav3")
    ]
    response = client.post("/api/servers", json={"engine_mode": "exllamav3", "repo_id": models[0]["repo_id"]})
    assert response.status_code == 200, response.text
    status = response.json()
    try:
        import time
        assert status["engine"] == "exllamav3"
        server = api.servers.get(status["id"])
        for _ in range(40):
            if server.health():
                break
            time.sleep(0.05)
        chat = client.post(f"/api/servers/{status['id']}/chat", json={"messages": [
            {"role": "user", "content": "Hello"}
        ]})
        assert chat.json()["content"] == "Hello from TabbyAPI"
    finally:
        client.delete(f"/api/servers/{status['id']}")
