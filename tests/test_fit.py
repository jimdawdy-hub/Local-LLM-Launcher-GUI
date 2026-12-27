"""The download picker and the one-click change use the same estimates as Launch."""
from unittest.mock import Mock

import pytest

from local_llm_launcher import advisor, api, downloads, fit
from tests.test_advisor import CPU_ONLY, DUAL_GPU_16GB, GB, gguf_model, safetensors_model
from tests.test_downloads import _hub


def test_download_fit_uses_whole_set_without_opening_repo_paths(monkeypatch):
    _hub(monkeypatch, {"m-00001-of-00002.gguf": 5 * GB, "m-00002-of-00002.gguf": 5 * GB,
                       "m-Q8.gguf": 15 * GB, "m-Q2.gguf": 3 * GB, "mmproj-F16.gguf": GB,
                       "m-Q3-00001-of-00002.gguf": GB, "m-Q4-00001-of-00002.gguf": GB,
                       "m-Q4-00002-of-00002.gguf": None, "empty.gguf": 0})
    monkeypatch.setattr(api, "get_hardware", lambda: CPU_ONLY)
    probe = Mock()
    monkeypatch.setattr(advisor, "_gguf", probe)
    monkeypatch.setattr(downloads, "hf_hub_download", probe)
    repo = api.api_repo_detail("org/model-8B")
    probe.assert_not_called()
    assert repo["memory_estimate"]["context"] == 8192
    assert repo["memory_estimate"]["available_gb"] == 12.8
    rated = {f["filename"]: f["fit"] for f in repo["gguf_files"] if f.get("fit")}
    assert rated == {
        "m-00001-of-00002.gguf": {"level": "yellow", "needed_gb": 11.1},
        "m-Q8.gguf": {"level": "red", "needed_gb": 16.1},
        "m-Q2.gguf": {"level": "green", "needed_gb": 4.1},
    }


def test_shared_table_counts_once_and_is_not_a_model(monkeypatch):
    first = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    _hub(monkeypatch, {first: 9 * GB, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": 3 * GB})
    monkeypatch.setattr(api, "get_hardware", lambda: CPU_ONLY)
    repo = api.api_repo_detail("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
    assert [f["filename"] for f in repo["gguf_files"] if f.get("fit")] == [first]
    assert next(f for f in repo["gguf_files"] if f["filename"] == first)["fit"]["needed_gb"] > 12


def test_safetensors_fit_matches_one_chat_on_visible_gpus(monkeypatch):
    _hub(monkeypatch, {"model-00001-of-00002.safetensors": 4 * GB, "model-00002-of-00002.safetensors": 4 * GB})
    monkeypatch.setattr(api, "get_hardware", lambda: DUAL_GPU_16GB)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    repo = api.api_repo_detail("org/model-8B")
    assert repo["memory_estimate"]["engine"] == "vllm-native"
    assert repo["fit"] == {"level": "green", "needed_gb": 10.0}


@pytest.mark.parametrize("files", [
    {"model.safetensors": None}, {"adapter_model.safetensors": GB}, {"model-00001-of-00002.safetensors": GB},
    {"model-00001-of-00002.safetensors": GB, "model-00002-of-00002.safetensors": 0}, {"config.json": 50},
])
def test_incomplete_or_unsupported_snapshot_does_not_claim_fit(monkeypatch, files):
    _hub(monkeypatch, files)
    monkeypatch.setattr(api, "get_hardware", lambda: DUAL_GPU_16GB)
    assert not api.api_repo_detail("org/model").get("fit")


def test_undetected_memory_keeps_download_available(monkeypatch):
    _hub(monkeypatch, {"m.gguf": GB})
    monkeypatch.setattr(api, "get_hardware", lambda: {**CPU_ONLY, "ram_gb": 0})
    repo = api.api_repo_detail("org/model")
    assert repo["gguf_files"][0]["filename"] == "m.gguf"
    assert not repo["gguf_files"][0].get("fit")


@pytest.mark.parametrize("engine,model,hw,config,key,value", [
    ("llamacpp", gguf_model(10, 8), CPU_ONLY, {"ctx_size": 8192}, "ctx_size", 4096),
    ("vllm", safetensors_model(9, 8), DUAL_GPU_16GB, {"max_num_seqs": 4}, "max_num_seqs", 1),
    ("sglang", safetensors_model(10, 8), DUAL_GPU_16GB, {}, "max_running_requests", 1),
    ("tgi", safetensors_model(22, 8), DUAL_GPU_16GB,
     {"max_total_tokens": 4096, "max_input_tokens": 3072}, "max_total_tokens", 3584),
])
def test_preview_matches_recheck_without_mutating_inputs(monkeypatch, engine, model, hw, config, key, value):
    monkeypatch.setattr(api, "get_hardware", lambda: hw)
    monkeypatch.setattr(api, "find_model", lambda _: model)
    request = api.AdviseRequest(engine=engine, repo_id=model["repo_id"], config={**config, "port": 9130})
    report = api.api_advise(request)
    assert request.config == {**config, "port": 9130}
    change = report["memory_suggestion"]
    assert (change["key"], change["value"]) == (key, value)
    rechecked = advisor.advise(engine, model, {**request.config, key: value}, hw)
    assert change["needed_gb"] == rechecked["budget"]["needed_gb"] < report["budget"]["needed_gb"]


@pytest.mark.parametrize("model,config", [
    (gguf_model(2), {}), (gguf_model(10), {"extra_args": "--ctx-size 10000"}),
    (gguf_model(10), {"ctx_size": 512}), (safetensors_model(10), {}),
])
def test_no_proposal_for_roomy_unknown_unchangeable_or_blocked_cases(model, config):
    report = advisor.advise("llamacpp", model, config, CPU_ONLY)
    assert fit.memory_suggestion(report, model, config, CPU_ONLY) is None
