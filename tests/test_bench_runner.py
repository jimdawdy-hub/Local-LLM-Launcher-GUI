"""Exercise benchmark jobs through the same API as the UI, without a GPU."""
import json
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm_launcher import api, bench_runner
from local_llm_launcher.app import create_app
from local_llm_launcher.config import Settings
from local_llm_launcher.engines.base import LocalServer

TARGET = {"repo_id": "local", "gguf_file": "weights.gguf"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "benchmark_job", bench_runner.BenchmarkJob())
    model = tmp_path / "weights.gguf"
    model.write_bytes(b"GGUF")
    files = [{"filename": name, "path": str(tmp_path / name)} for name in (
        "weights.gguf", "mmproj.gguf", "x-00002-of-00002.gguf")]
    for item in files:
        (tmp_path / item["filename"]).touch()
    monkeypatch.setattr(api, "installed_models", lambda: [{"repo_id": "local", "gguf_files": files}])
    monkeypatch.setattr(api, "_bench_binary", lambda: str(tmp_path / "llama-bench"))
    with TestClient(create_app(), base_url="http://127.0.0.1") as client:
        yield client


def job(client, state=None):
    for _ in range(200):
        status = client.get("/api/benchmarks/job").json()
        if status["state"] not in ("running", "stopping") or status["state"] == state:
            return status
        time.sleep(0.01)
    pytest.fail("Job failed to finish")


def bench(tmp_path, body):
    path = tmp_path / "llama-bench"
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o700)


def row(pp, tg, tps, depth=0):
    return json.dumps({"n_threads": 4, "n_cpu_moe": 0, "n_gpu_layers": -1, "split_mode": "layer",
                       "type_k": "f16", "type_v": "f16", "flash_attn": -1, "n_depth": depth,
                       "n_batch": 2048, "n_ubatch": 512, "n_prompt": pp, "n_gen": tg,
                       "avg_ns": 10500000, "avg_ts": tps, "samples_ts": [tps] * 5})


def test_quick_benchmark(client, tmp_path):
    bench(tmp_path, f"""
import sys
assert sys.argv[3:] == ['-o', 'jsonl', '-p', '512', '-n', '128', '-r', '5']
print({row(512, 0, 500)!r})
print({row(0, 128, 50)!r})
""")
    assert client.post("/api/benchmarks/run", json={"models": [TARGET]}).json()["total"] == 1
    assert job(client)["state"] == "complete"
    records = Settings(tmp_path).data["benchmarks"]
    assert client.get("/api/benchmarks").json()["benchmarks"] == records
    record, = records
    assert record["config"]["threads"] == 4
    assert record["config"]["gguf_file"] == "weights.gguf"
    assert record["metrics"]["prefill_tps"] == 500
    assert record["metrics"]["generation_tps"] == 50
    assert record["metrics"]["generation_ms"] == 10.5
    assert "combined_tps" not in record["metrics"]
    assert record["workload"] == {"prompt_tokens": 512, "generation_tokens": 128, "combined": False,
                                  "repetitions": 5}


def test_sweep_groups_by_settings_and_reads_real_combined_result(client, tmp_path):
    rows = [row(p, n, rate - depth, depth)
            for p, n, rate in [(32, 0, 500), (0, 8, 50), (32, 8, 80)] for depth in (0, 16)]
    bench(tmp_path, f"""
import sys
assert sys.argv[sys.argv.index('-pg') + 1] == '32,8'
assert sys.argv[sys.argv.index('-d') + 1] == '0,16'
for row in {rows!r}: print(row)
""")
    params = {"models": [TARGET], "combined": True, "prompt_tokens": 32, "generation_tokens": 8,
              "settings": {"context_depth": "0, 16, 16", "numa": "off,distribute"}}
    assert client.post("/api/benchmarks/run", json=params).json()["total"] == 4
    assert job(client)["state"] == "complete"
    records = api.settings.data["benchmarks"]
    assert [(r["config"]["numa"], r["config"]["context_depth"], r["metrics"]["combined_tps"])
            for r in records] == [("off", 0, 80), ("off", 16, 64), ("distribute", 0, 80), ("distribute", 16, 64)]


def test_two_models_share_sweep_but_load_separately():
    sweep = bench_runner.Sweep(models=[TARGET, {**TARGET, "gguf_file": "other.gguf"}], settings={
        "threads": "1,2", "n_gpu_layers": "0,10", "split_mode": "layer,row,tensor", "n_cpu_moe": "0",
        "batch_size": "1024", "ubatch_size": "512", "cache_type_k": "q8_0", "cache_type_v": "q4_0",
        "flash_attn": "on", "numa": "isolate"})
    options, count = sweep.options()
    commands = list(bench_runner.commands("llama-bench", sweep, ["a", "b"], options))
    assert count == 24
    assert [argv[2] for _, _, argv in commands] == ["a", "b"]
    for _, _, argv in commands:
        assert argv[11:] == ["-t", "1,2", "-ngl", "0,10", "-sm", "layer,row,tensor", "-ncmoe", "0",
                             "-b", "1024", "-ub", "512", "-ctk", "q8_0", "-ctv", "q4_0",
                             "-fa", "on", "--numa", "isolate"]


@pytest.mark.parametrize("settings", [
    {"threads": "1,0"}, {"threads": "4 -h"}, {"batch_size": "-1"}, {"context_depth": "-10"},
    {"numa": "yes"}, {"flash_attn": "sometimes"}, {"split_mode": "graph"}, {"extra_args": "--other"},
    {"threads": "1,2,3,4,5", "context_depth": "0,1,2,3,4", "split_mode": "none,layer,row"},
])
def test_invalid_sweep_never_starts(client, settings):
    response = client.post("/api/benchmarks/run", json={"models": [TARGET], "settings": settings})
    assert response.status_code == 400
    assert job(client)["state"] == "idle"


@pytest.mark.parametrize("name", ["mmproj.gguf", "../weights.gguf", "x-00002-of-00002.gguf"])
def test_only_installed_main_files_can_run(client, name):
    response = client.post("/api/benchmarks/run", json={"models": [{**TARGET, "gguf_file": name}]})
    assert response.status_code == 400


def test_split_requires_all_parts(tmp_path):
    first = tmp_path / "model-00001-of-00002.gguf"
    first.write_bytes(b"GGUF")
    model = {"gguf_files": [{"filename": first.name, "path": str(first)}]}
    with pytest.raises(ValueError, match="complete split"):
        bench_runner.gguf_path(model, first.name)
    (tmp_path / "model-00002-of-00002.gguf").write_bytes(b"more")
    assert bench_runner.gguf_path(model, first.name) == str(first)


@pytest.mark.parametrize("end", ["raise SystemExit(2)", "", "print('no json')", f"print({row(0, 128, 0)!r})"])
def test_failed_or_partial_measurement_is_never_a_result(client, tmp_path, end):
    bench(tmp_path, f"print({row(512, 0, 500)!r})\n{end}\n")
    client.post("/api/benchmarks/run", json={"models": [TARGET]})
    assert job(client)["state"] == "failed"
    assert not api.settings.data["benchmarks"]


def test_cancel_keeps_completed_runs_and_rejects_overlap(client, tmp_path):
    bench(tmp_path, f"""
import time
print({row(512, 0, 500)!r})
print({row(0, 128, 50)!r}, flush=True)
time.sleep(15)
""")
    params = {"models": [TARGET], "settings": {"context_depth": "0,1"}}
    started = client.post("/api/benchmarks/run", json=params).json()
    for _ in range(200):
        if job(client, "running")["completed"] == 1:
            break
        time.sleep(0.01)
    assert client.post("/api/benchmarks/run", json=params).status_code == 409
    assert client.post("/api/benchmarks/job/stale/cancel").json()["state"] == "running"
    client.post(f"/api/benchmarks/job/{started['id']}/cancel")
    assert job(client)["state"] == "cancelled"
    assert len(api.settings.data["benchmarks"]) == 1


@pytest.mark.parametrize("engine,data,rates", [
    ("strata", {"timings": {"prompt_per_second": 700, "predicted_per_second": 49}}, (700, 49)),
    ("ninfer", {"timings": {"prompt_per_second": 22}}, (22, None)),
    ("tensorfold", {"tensorfold": {"prefill_seconds": 2, "tokens_per_second": 11}}, (20, 11)),
    ("vllm-native", {}, (None, None)),
])
def test_live_request_uses_managed_endpoint_without_inventing_phases(client, tmp_path, monkeypatch,
                                                                    engine, data, rates):
    srv = LocalServer("test", engine, "friendly", 12345, [], {}, tmp_path, config={})
    monkeypatch.setattr(srv, "is_running", lambda: True)
    api.servers.servers["test"] = srv

    def handler(request):
        assert request.url.host == "127.0.0.1" and request.url.port == 12345
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "real-id"}]})
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content)["model"] == "real-id"
        return httpx.Response(200, json={**data, "usage": {"prompt_tokens": 50, "completion_tokens": 17,
                                                            "prompt_tokens_details": {"cached_tokens": 10}}})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    assert client.post("/api/servers/unknown/benchmark/run").status_code == 404
    assert client.post("/api/servers/test/benchmark/run").status_code == 200
    assert job(client)["state"] == "complete"
    record, = api.settings.data["benchmarks"]
    metrics = record["metrics"]
    assert (metrics.get("prefill_tps"), metrics.get("generation_tps")) == rates
    assert metrics["request_tps"] > 0 and metrics["generated_tokens"] == 17
    assert record["source"] == "server-request"
    assert "water" not in json.dumps(record)
