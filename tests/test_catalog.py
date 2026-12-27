"""Tests for the flag catalog loader."""
from local_llm_launcher import catalog


def test_load_both_catalogs():
    for engine in ("vllm", "llamacpp", "sglang", "tgi"):
        cat = catalog.load_catalog(engine)
        assert cat["engine"] == engine
        assert len(cat["flags"]) >= 10


def test_every_flag_has_required_fields():
    for engine in catalog.ENGINES:
        for f in catalog.load_catalog(engine)["flags"]:
            assert f["key"], f
            assert f["label"], f
            assert f["type"] in ("int", "float", "bool", "choice", "string"), f
            assert len(f["help"]) > 30, f"help too short for {f['key']}"
            assert f["category"] in ("essential", "performance", "api", "advanced"), f
            if f["type"] == "choice":
                assert "choices" in f and len(f["choices"]) >= 2, f


def test_common_controls_come_first_and_raw_flags_last():
    for engine in catalog.ENGINES:
        flags = catalog.load_catalog(engine)["flags"]
        if engine == "strata":
            assert flags[0]["key"] == "port"
        else:
            assert flags[0]["key"] in {"ctx_size", "context_length", "max_model_len", "max_total_tokens", "max_seq_len"}
        assert 1 <= sum(f["section"] == "Everyday settings" for f in flags) <= 4
        assert len({f["key"] for f in flags}) == len(flags)
        if engine not in ("exllamav3", "strata", "ninfer", "tensorfold"):
            assert flags[-1]["key"] == "extra_args"
        else:
            assert all(f["key"] != "extra_args" for f in flags)


def test_defaults_returns_flat_config():
    d = catalog.defaults("vllm")
    assert d["port"] == 8000
    assert d["gpu_memory_utilization"] == 0.85
    assert "quantization" not in d or d["quantization"] is None


def test_unknown_engine_raises():
    import pytest
    with pytest.raises(ValueError):
        catalog.load_catalog("ollama")
