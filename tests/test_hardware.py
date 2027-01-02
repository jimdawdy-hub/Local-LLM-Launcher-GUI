"""Tests for hardware detection. Parse functions are pure so we feed them canned output."""
from local_llm_launcher import hardware


NVIDIA_SMI_CSV = (
    "Example NVIDIA GPU, 16311, 15090, 12.0, 0\n"
    "Example NVIDIA GPU, 16311, 16100, 12.0, 1\n"
)


def test_parse_nvidia_smi_two_gpus():
    gpus = hardware.parse_nvidia_smi(NVIDIA_SMI_CSV)
    assert len(gpus) == 2
    assert gpus[0].name == "Example NVIDIA GPU"
    assert gpus[0].vram_total_mb == 16311
    assert gpus[0].vram_free_mb == 15090
    assert gpus[0].compute_capability == "12.0"
    assert gpus[0].index == 0
    assert gpus[1].index == 1


def test_parse_nvidia_smi_empty():
    assert hardware.parse_nvidia_smi("") == []


def test_parse_nvidia_smi_garbage_line_skipped():
    gpus = hardware.parse_nvidia_smi("not,a,gpu\n" + NVIDIA_SMI_CSV)
    assert len(gpus) == 2

NVIDIA_SMI_CSV_UNIFIED = (
    "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU), [N/A], [N/A], 12.1, 0\n"
)


def test_parse_nvidia_smi_keeps_gpu_with_unified_memory_na():
    gpus = hardware.parse_nvidia_smi(NVIDIA_SMI_CSV_UNIFIED)
    assert len(gpus) == 1
    assert gpus[0].name.startswith("NVIDIA RTX Spark")
    assert gpus[0].vram_total_mb == 0
    assert gpus[0].vram_free_mb == 0
    assert gpus[0].compute_capability == "12.1"


def test_detect_nvidia_falls_back_to_cuda_driver_memory(monkeypatch):
    class Result:
        returncode = 0
        stdout = NVIDIA_SMI_CSV_UNIFIED

    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: Result())
    monkeypatch.setattr(hardware, "_cuda_driver_memory", lambda index: (123145, 102350))
    gpus = hardware._detect_nvidia()
    assert len(gpus) == 1
    assert gpus[0].vram_total_mb == 123145
    assert gpus[0].vram_free_mb == 102350


def test_detect_nvidia_drops_gpu_when_memory_stays_unknown(monkeypatch):
    class Result:
        returncode = 0
        stdout = NVIDIA_SMI_CSV_UNIFIED

    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: Result())
    monkeypatch.setattr(hardware, "_cuda_driver_memory", lambda index: None)
    assert hardware._detect_nvidia() == []


def test_hardware_summary_dual_gpu():
    gpus = hardware.parse_nvidia_smi(NVIDIA_SMI_CSV)
    hw = hardware.Hardware(
        gpus=gpus, apple_silicon=None, cpu_cores=24, ram_gb=31.0, disk_free_gb=500.0,
        engines=hardware.EngineAvailability(vllm_native=False, vllm_docker=True, llamacpp_path=None, sglang=False),
    )
    assert hw.total_vram_mb == 32622
    s = hw.summary()
    assert "2x Example NVIDIA GPU" in s
    assert "32 GB" in s  # total VRAM rounded


def test_hardware_summary_apple():
    hw = hardware.Hardware(
        gpus=[], apple_silicon=hardware.AppleSilicon(chip="Apple M3 Pro", memory_gb=36),
        cpu_cores=12, ram_gb=36.0, disk_free_gb=500.0,
        engines=hardware.EngineAvailability(vllm_native=False, vllm_docker=False, llamacpp_path="/opt/homebrew/bin/llama-server", sglang=False),
    )
    s = hw.summary()
    assert "Apple M3 Pro" in s and "36 GB" in s


def test_hardware_summary_cpu_only():
    hw = hardware.Hardware(
        gpus=[], apple_silicon=None, cpu_cores=8, ram_gb=16.0, disk_free_gb=100.0,
        engines=hardware.EngineAvailability(vllm_native=False, vllm_docker=False, llamacpp_path=None, sglang=False),
    )
    assert "no GPU" in hw.summary().lower() or "cpu" in hw.summary().lower()


def test_to_dict_roundtrip():
    gpus = hardware.parse_nvidia_smi(NVIDIA_SMI_CSV)
    hw = hardware.Hardware(
        gpus=gpus, apple_silicon=None, cpu_cores=24, ram_gb=31.0, disk_free_gb=500.0,
        engines=hardware.EngineAvailability(vllm_native=True, vllm_docker=False, llamacpp_path=None, sglang=False),
    )
    d = hw.to_dict()
    assert d["gpus"][0]["name"] == "Example NVIDIA GPU"
    assert d["total_vram_mb"] == 32622
    assert d["engines"]["vllm_native"] is True
    assert isinstance(d["summary"], str)


def test_detect_hardware_runs_without_crashing():
    """Integration: on any machine this must return a Hardware object, never raise."""
    hw = hardware.detect_hardware()
    assert isinstance(hw, hardware.Hardware)
    assert hw.cpu_cores >= 1
    assert hw.ram_gb > 0


def test_find_llamacpp_prefers_source_build_over_path(tmp_path, monkeypatch):
    source = tmp_path / "source" / "llama-server"
    source.parent.mkdir()
    source.write_text("binary")
    source.chmod(0o755)
    monkeypatch.setattr(hardware, "_LLAMA_LOCATIONS", [str(source)])
    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/llama-server")
    assert hardware.find_llamacpp() == str(source)
