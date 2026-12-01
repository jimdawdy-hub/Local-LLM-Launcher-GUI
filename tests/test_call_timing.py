import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from local_llm_launcher.timing import CallTiming, last_log_call


def test_last_ten_seconds_use_token_completions_not_whole_call_rate():
    call = CallTiming("qwen")
    for second in range(1, 21):
        count = second if second <= 10 else 10 + (second - 10) * 3
        call.observe({"timings": {"predicted_n": count, "predicted_ms": second * 1000,
                                  "prompt_n": 12, "prompt_ms": 1000}})
    snapshot = call.snapshot()
    assert snapshot["decode"] == {"tps": 3.0, "seconds": 10.0, "basis": "window"}
    assert snapshot["prefill"] == {"tps": 12.0, "seconds": 1.0, "basis": "window"}


def test_prefill_progress_excludes_cached_prompt_tokens():
    call = CallTiming("qwen")
    for second in range(1, 21):
        count = second if second <= 10 else 10 + (second - 10) * 4
        call.observe({"prompt_progress": {"processed": count + 400, "cache": 400,
                                          "time_ms": second * 1000}})
    call.observe({"timings": {"prompt_n": 50, "prompt_ms": 20_000}})
    assert call.snapshot()["prefill"] == {"tps": 4.0, "seconds": 10.0, "basis": "window"}


def test_long_phases_with_only_totals_are_identified_as_whole_phase():
    call = CallTiming("qwen")
    call.observe({"timings": {"prompt_n": 360, "prompt_ms": 12_000, "predicted_n": 1,
                              "predicted_ms": 0.001, "predicted_per_second": 0}})
    assert call.snapshot()["prefill"] == {"tps": 30.0, "seconds": 12.0, "basis": "phase"}
    assert call.snapshot()["decode"]["tps"] is None


def test_last_completed_request_log_excludes_interleaved_and_unfinished_tasks():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    lines = [
        "0.10.000.000 I slot print_timing: id 0 | task 2 | prompt eval time = 1000.00 ms / 5 tokens",
        "0.10.100.000 I slot print_timing: id 1 | task 3 | prompt eval time = 1000.00 ms / 7 tokens",
        "0.10.200.000 I slot print_timing: id 0 | task 2 | eval time = 2000.00 ms / 12 tokens",
        "0.10.200.000 I slot print_timing: id 0 | task 2 | total time = 3000.00 ms / 17 tokens",
        "0.10.201.000 I slot print_timing: id 1 | task 3 | eval time = 4000.00 ms / 7 tokens",
    ]
    snapshot = last_log_call(((None, line) for line in lines), "qwen", start.timestamp())
    assert snapshot["prefill"]["tps"] == 5
    assert snapshot["decode"]["tps"] == 6
    assert snapshot["completed_at"] == pytest.approx(start.timestamp() + 10.2)


def test_dashboard_recovers_last_external_ik_call_from_reverse_journal_and_retains_it_after_stop(monkeypatch, tmp_path):
    from local_llm_launcher import api, timing

    messages = [
        "slot print_timing: id 0 | task 1 |",
        "prompt eval time = 1200.00 ms / 12 tokens",
        "       eval time = 2000.00 ms / 16 tokens",
        "      total time = 3200.00 ms / 28 tokens",
    ]
    output = "\n".join(json.dumps({"MESSAGE": msg, "__REALTIME_TIMESTAMP": str(2_000_000 + i)})
                       for i, msg in reversed(list(enumerate(messages))))
    monkeypatch.setattr(timing, "APP_DIR", tmp_path)
    monkeypatch.setattr(timing.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=output.encode()))
    monkeypatch.setattr(api.servers, "list", lambda: [])
    records = [{"managed": False, "model": "Qwen", "id": "external-1", "engine": "ikllama",
                "pid": 1, "started_at": "1970-01-01T00:00:01+00:00"}]
    monkeypatch.setattr(timing.runtime, "scan", lambda *_: records)
    response = timing.latest()
    assert response["model"] == "Qwen"
    assert response["prefill"] == {"tps": 10.0, "seconds": 1.2, "basis": "window"}
    assert response["decode"] == {"tps": 8.0, "seconds": 2.0, "basis": "window"}
    assert response["completed_at"] == "1970-01-01T00:00:02.000003+00:00"
    records.clear()
    assert timing.latest() == response


def test_finishing_call_replaces_older_snapshot_and_saves_no_chat_content(monkeypatch, tmp_path):
    from local_llm_launcher import timing

    monkeypatch.setattr(timing, "APP_DIR", tmp_path)
    first = CallTiming("qwen", "server-1")
    first.observe({"choices": [{"message": {"content": "private answer"}}],
                   "timings": {"predicted_n": 6, "predicted_ms": 1000}})
    first.finish()
    state = tmp_path / "last-call-timing.json"
    assert "private answer" not in state.read_text()
    assert json.loads(state.read_text())["decode"]["tps"] == 6
    # Engines with missing timing data must supersede the preceding request.
    CallTiming("another model").finish()
    assert json.loads(state.read_text())["decode"]["tps"] is None


def test_non_streaming_chat_records_engine_phase_totals(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from local_llm_launcher.app import create_app
    from local_llm_launcher import api, timing
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    monkeypatch.setattr(timing, 'APP_DIR', tmp_path)
    monkeypatch.setattr(api.servers, 'get', lambda _: SimpleNamespace(
        is_running=lambda: True, port=8000, model_label='test', engine='llamacpp', auth_headers=lambda: {}))
    result = {'choices': [{'message': {'content': 'OK'}}], 'model': 'served-model',
              'timings': {'prompt_n': 300, 'prompt_ms': 12_000, 'predicted_n': 24, 'predicted_ms': 2_000}}
    monkeypatch.setattr(api.httpx, 'post', lambda *args, **kwargs: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: result))
    response = client.post('/api/servers/test/chat', json={'messages': [{'role': 'user', 'content': 'Hello'}]})
    assert response.json() == {'content': 'OK', 'reasoning': ''}
    saved = json.loads((tmp_path / 'last-call-timing.json').read_text())
    assert saved['model'] == 'served-model'
    assert saved['prefill'] == {'tps': 25, 'seconds': 12, 'basis': 'phase'}
    assert saved['decode'] == {'tps': 12, 'seconds': 2, 'basis': 'window'}
