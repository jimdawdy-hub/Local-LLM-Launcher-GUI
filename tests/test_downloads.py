"""Download job progress and admission control."""
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from local_llm_launcher import downloads


def test_repo_files_exposes_hub_cache_keys(monkeypatch):
    siblings = [
        SimpleNamespace(rfilename="large.gguf", size=10, blob_id="git-pointer",
                        lfs=SimpleNamespace(sha256="lfs-hash")),
        SimpleNamespace(rfilename="config.json", size=2, blob_id="git-blob", lfs=None),
    ]
    monkeypatch.setattr(downloads, "HfApi", lambda token=None: SimpleNamespace(
        model_info=lambda *a, **k: SimpleNamespace(siblings=siblings, gated=False)))
    files = downloads.repo_files("org/model")["files"]
    assert [f["cache_key"] for f in files] == ["lfs-hash", "git-blob"]


def test_progress_counts_only_requested_cache_blob(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "DEFAULT_HF_HUB", tmp_path)
    blobs = tmp_path / "models--org--model" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "old-quant").write_bytes(b"x" * 100)
    (blobs / "wanted.abc123.incomplete").write_bytes(b"y" * 4)
    job = downloads.DownloadJob("org/model", "wanted.gguf", 10, [("wanted", 10)])
    assert job.to_dict()["bytes_done"] == 4
    assert job.to_dict()["percent"] == 40


def test_snapshot_total_excludes_ignored_files(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "DEFAULT_HF_HUB", tmp_path)
    monkeypatch.setattr(downloads, "repo_files", lambda *a, **k: {"files": [
        {"filename": "model.safetensors", "size_bytes": 10, "cache_key": "model"},
        {"filename": "q4.gguf", "size_bytes": 20, "cache_key": "gguf"},
        {"filename": "original/weights.bin", "size_bytes": 30, "cache_key": "original"},
        {"filename": "README.md", "size_bytes": 2, "cache_key": "readme"},
    ]})
    monkeypatch.setattr(downloads, "snapshot_download", lambda **kwargs: None)
    job = downloads.DownloadManager().start("org/model")
    assert job.total_bytes == 12


def test_progress_unknown_when_cache_key_missing():
    job = downloads.DownloadJob("org/model", "wanted.gguf", 10, [(None, 10)])
    assert job.to_dict()["percent"] is None


def test_concurrent_starts_obey_limit(monkeypatch):
    monkeypatch.setattr(downloads, "MAX_CONCURRENT_DOWNLOADS", 1)
    metadata_barrier = Barrier(2)
    worker_release = Event()

    def repo_files(*args, **kwargs):
        metadata_barrier.wait(timeout=5)
        return {"files": [{"filename": "model.gguf", "size_bytes": 1, "cache_key": "key"}]}

    monkeypatch.setattr(downloads, "repo_files", repo_files)
    monkeypatch.setattr(downloads, "hf_hub_download", lambda **kwargs: worker_release.wait(timeout=5))
    manager = downloads.DownloadManager()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(manager.start, "org/model", "model.gguf") for _ in range(2)]
            outcomes = []
            for future in futures:
                try:
                    outcomes.append(future.result(timeout=5))
                except RuntimeError as exc:
                    outcomes.append(exc)
        assert sum(isinstance(value, downloads.DownloadJob) for value in outcomes) == 1
        assert sum(isinstance(value, RuntimeError) for value in outcomes) == 1
    finally:
        worker_release.set()


@pytest.mark.parametrize("files, total, skips_bin", [
    ([("model.safetensors", 10), ("pytorch_model.bin", 10), ("config.json", 1)], 11, True),
    ([("pytorch_model.bin", 10), ("config.json", 1)], 11, False),
    # vLLM only reads top-level weights; a nested safetensors file is not a copy of them.
    ([("pytorch_model.bin", 10), ("2_Dense/model.safetensors", 3)], 13, False),
    ([("model.safetensors", 10), ("pytorch_model.bin", 10), ("2_Dense/pytorch_model.bin", 3)], 13, True),
])
def test_snapshot_skips_bin_copies_only_when_safetensors_exist(tmp_path, monkeypatch, files, total, skips_bin):
    monkeypatch.setattr(downloads, "DEFAULT_HF_HUB", tmp_path)
    monkeypatch.setattr(downloads, "repo_files", lambda *a, **k: {"files": [
        {"filename": name, "size_bytes": size, "cache_key": name} for name, size in files]})
    calls = []
    monkeypatch.setattr(downloads, "snapshot_download", lambda **kwargs: calls.append(kwargs))
    job = downloads.DownloadManager().start("org/model")
    assert job.total_bytes == total
    deadline = time.monotonic() + 5
    while job.status == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert ("pytorch_model.bin" in calls[0]["ignore_patterns"]) is skips_bin


@pytest.mark.parametrize("shared_table", [False, True], ids=["numbered", "shared-ngram"])
def test_selected_split_gguf_downloads_both_shards(tmp_path, monkeypatch, shared_table):
    repo_id = ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" if shared_table else "org/model")
    prefix = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S" if shared_table else "quant/model-Q4"
    first = f"{prefix}-00001-of-00002.gguf"
    second = f"{prefix}-00002-of-00002.gguf"
    source = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" if shared_table else second
    files = {first: 10, source: 20, "other-quant.gguf": 40}
    monkeypatch.setattr(downloads, "repo_files", lambda *a, **k: {
        "revision": "test-commit",
        "files": [{"filename": name, "size_bytes": size, "cache_key": name}
                  for name, size in files.items()],
    })
    calls = []

    def download(*, filename, **kwargs):
        calls.append((filename, kwargs.get("revision")))
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * files[filename])
        return str(path)

    monkeypatch.setattr(downloads, "hf_hub_download", download)
    job = downloads.DownloadManager().start(repo_id, first)
    deadline = time.monotonic() + 5
    while job.status == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)

    assert job.status == "done", job.error
    assert (tmp_path / first).stat().st_size == 10
    assert (tmp_path / second).stat().st_size == 20
    assert job.total_bytes == 30
    assert calls == [(first, "test-commit"), (source, "test-commit")]


def test_incomplete_split_gguf_fails_before_download(monkeypatch):
    first = "model-00001-of-00002.gguf"
    monkeypatch.setattr(downloads, "repo_files", lambda *a, **k: {
        "files": [{"filename": first, "size_bytes": 10}],
    })
    with pytest.raises(RuntimeError, match="model-00002-of-00002.gguf"):
        downloads.DownloadManager().start("org/model", first)


def _hub(monkeypatch, sizes):
    siblings = [SimpleNamespace(rfilename=n, size=s, blob_id=n, lfs=None) for n, s in sizes.items()]
    monkeypatch.setattr(downloads, "HfApi", lambda token=None: SimpleNamespace(
        model_info=lambda *a, **k: SimpleNamespace(siblings=siblings, gated=False, sha="rev")))


def test_gguf_downloads_label_companions_and_list_the_main_model_first(monkeypatch):
    _hub(monkeypatch, {"model.gguf": 9000, "subdir/DSpark-model.gguf": 28, "mmproj-F16.gguf": 40})
    model, draft, vision = downloads.repo_files("org/model")["gguf_files"]
    assert model["filename"] == "model.gguf"
    assert draft["companion"] == "DSpark draft"
    assert vision["companion"] == "Image projector"


def test_repo_files_lists_each_split_set_once_with_its_total_size(monkeypatch):
    _hub(monkeypatch, {"q/m-Q4-00001-of-00002.gguf": 10, "q/m-Q4-00002-of-00002.gguf": 20,
                       "m-Q8.gguf": 25, "m-Q2-00001-of-00002.gguf": 5})
    choices = {f["filename"]: f for f in downloads.repo_files("org/model")["gguf_files"]}
    assert set(choices) == {"q/m-Q4-00001-of-00002.gguf", "m-Q8.gguf", "m-Q2-00001-of-00002.gguf"}
    split = choices["q/m-Q4-00001-of-00002.gguf"]
    assert (split["size_bytes"], split["parts"], split["missing_parts"]) == (30, 2, [])
    assert (choices["m-Q8.gguf"]["parts"], choices["m-Q8.gguf"]["missing_parts"]) == (1, [])
    assert choices["m-Q2-00001-of-00002.gguf"]["missing_parts"] == ["m-Q2-00002-of-00002.gguf"]


def test_repo_files_counts_ista_shared_table_in_the_set_size(monkeypatch):
    first = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    _hub(monkeypatch, {first: 10, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": 20,
                       "ngram/Qwen4-35B-A3B-ngram-BF16.gguf": 40})
    files = downloads.repo_files("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")["gguf_files"]
    choice = next(f for f in files if f["filename"] == first)
    assert (choice["size_bytes"], choice["parts"]) == (30, 2)


def _run_ista_download(tmp_path, monkeypatch):
    repo_id = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    first = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    table = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    files = {first: 10, table: 20}
    monkeypatch.setattr(downloads, "repo_files", lambda *a, **k: {
        "revision": "rev", "files": [{"filename": n, "size_bytes": s, "cache_key": n}
                                     for n, s in files.items()]})

    def download(*, filename, **kwargs):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * files[filename])
        return str(path)

    monkeypatch.setattr(downloads, "hf_hub_download", download)
    job = downloads.DownloadManager().start(repo_id, first)
    deadline = time.monotonic() + 5
    while job.status == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return job, tmp_path / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf"


@pytest.mark.parametrize("hard_links", [True, False], ids=["hard-link", "copy"])
def test_shared_table_is_placed_when_symbolic_links_are_refused(tmp_path, monkeypatch, hard_links):
    def refuse(*args, **kwargs):
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(downloads.Path, "symlink_to", refuse)
    if not hard_links:
        monkeypatch.setattr(downloads.os, "link", refuse)
    job, second = _run_ista_download(tmp_path, monkeypatch)
    assert job.status == "done", job.error
    assert not second.is_symlink() and second.stat().st_size == 20


def test_dangling_shard_link_is_replaced(tmp_path, monkeypatch):
    stale = tmp_path / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
    stale.symlink_to("ngram/removed-table.gguf")
    job, second = _run_ista_download(tmp_path, monkeypatch)
    assert job.status == "done", job.error
    assert second.stat().st_size == 20
