"""Hardware detection: NVIDIA GPUs, Apple Silicon, CPU, RAM, disk, and engine availability.

GPU detection approach adapted from vllm-cli (https://github.com/Chen-zexi/vllm-cli)
by Chen-zexi, MIT license.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .engines import alternatives

import psutil
from .cli_options import library_env

_SMI_QUERY = "gpu_name,memory.total,memory.free,compute_cap,index"
_CUDA_PROBE_HEADROOM_MB = 512


@dataclass
class GpuInfo:
    name: str
    vram_total_mb: int
    vram_free_mb: int
    compute_capability: str
    index: int


@dataclass
class AppleSilicon:
    chip: str
    memory_gb: float


@dataclass
class EngineAvailability:
    vllm_native: bool
    vllm_docker: bool
    llamacpp_path: Optional[str]
    sglang: bool
    tgi: bool = False
    ikllama_path: Optional[str] = None
    tabbyapi_path: Optional[str] = None
    strata_path: Optional[str] = None
    ninfer_path: Optional[str] = None
    tensorfold_path: Optional[str] = None


@dataclass
class Hardware:
    gpus: List[GpuInfo]
    apple_silicon: Optional[AppleSilicon]
    cpu_cores: int
    ram_gb: float
    disk_free_gb: float
    engines: EngineAvailability
    notes: List[str] = field(default_factory=list)
    numa: Dict[str, Any] = field(default_factory=dict)
    llama_devices: List[Dict[str, str]] = field(default_factory=list)

    @property
    def total_vram_mb(self) -> int:
        return sum(g.vram_total_mb for g in self.gpus)

    def summary(self) -> str:
        if self.gpus:
            names: Dict[str, int] = {}
            for g in self.gpus:
                names[g.name] = names.get(g.name, 0) + 1
            parts = [f"{n}x {name}" for name, n in names.items()]
            total_gb = round(self.total_vram_mb / 1024)
            ceiling = _model_ceiling_text(self.total_vram_mb)
            return (
                f"{', '.join(parts)} — {total_gb} GB of GPU memory (VRAM) total. {ceiling}"
            )
        if self.apple_silicon:
            a = self.apple_silicon
            return (
                f"{a.chip} with {a.memory_gb:.0f} GB unified memory. "
                f"llama.cpp with Metal acceleration is the recommended engine."
            )
        return (
            f"No GPU detected — CPU only ({self.cpu_cores} cores, {self.ram_gb:.0f} GB RAM). "
            f"Small models via llama.cpp will work, but expect slow generation."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpus": [vars(g) for g in self.gpus],
            "apple_silicon": vars(self.apple_silicon) if self.apple_silicon else None,
            "cpu_cores": self.cpu_cores,
            "ram_gb": round(self.ram_gb, 1),
            "disk_free_gb": round(self.disk_free_gb, 1),
            "total_vram_mb": self.total_vram_mb,
            "engines": vars(self.engines),
            "summary": self.summary(),
            "notes": self.notes,
            "numa": self.numa,
            "llama_devices": self.llama_devices,
        }


def _model_ceiling_text(total_vram_mb: int) -> str:
    gb = total_vram_mb / 1024
    if gb >= 70:
        return "Good for models up to ~70B at 4-bit quantization."
    if gb >= 44:
        return "Good for models up to ~70B at 4-bit quantization (tight) or ~35B comfortably."
    if gb >= 28:
        return "Good for models up to ~35B at 4-bit quantization."
    if gb >= 14:
        return "Good for models up to ~14B at 4-bit quantization."
    if gb >= 7:
        return "Good for models up to ~8B at 4-bit quantization."
    return "Best suited to small models (up to ~3B)."


def _memory_mb(value: str) -> int:
    try:
        return int(float(value))
    except ValueError:
        return 0


def parse_nvidia_smi(output: str) -> List[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    gpus: List[GpuInfo] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            index = int(parts[4])
        except ValueError:
            continue
        gpus.append(
            GpuInfo(
                name=parts[0],
                vram_total_mb=_memory_mb(parts[1]),
                vram_free_mb=_memory_mb(parts[2]),
                compute_capability=parts[3],
                index=index,
            )
        )
    return gpus


def _cuda_driver_memory(index: int) -> Optional[tuple[int, int]]:
    """Return (total_mb, free_mb) from the CUDA driver API, or None.

    Some unified-memory GPUs (for example NVIDIA GB10 / RTX Spark) report
    `N/A` for memory.total and memory.free in nvidia-smi, while the CUDA
    driver API still reports the capacity and current free memory.
    """
    try:
        import ctypes
        lib = ctypes.CDLL("libcuda.so.1")
    except (ImportError, OSError):
        return None
    try:
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        if lib.cuInit(0) != 0:
            return None

        dev = ctypes.c_int()
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        if lib.cuDeviceGet(ctypes.byref(dev), index) != 0:
            return None

        total_fn = getattr(lib, "cuDeviceTotalMem_v2", None) or lib.cuDeviceTotalMem
        total_fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        total_fn.restype = ctypes.c_int
        total_bytes = ctypes.c_size_t()
        if total_fn(ctypes.byref(total_bytes), dev) != 0 or total_bytes.value == 0:
            return None

        ctx = ctypes.c_void_p()
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        if lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
            return None
        try:
            lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
            lib.cuCtxSetCurrent.restype = ctypes.c_int
            if lib.cuCtxSetCurrent(ctx) != 0:
                return None
            free_bytes = ctypes.c_size_t()
            info_total = ctypes.c_size_t()
            mem_info = getattr(lib, "cuMemGetInfo_v2", None) or lib.cuMemGetInfo
            mem_info.argtypes = [
                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
            ]
            mem_info.restype = ctypes.c_int
            if mem_info(ctypes.byref(free_bytes), ctypes.byref(info_total)) != 0:
                return None
            total = info_total.value or total_bytes.value
            return int(total / 1024 / 1024), int(free_bytes.value / 1024 / 1024)
        finally:
            lib.cuCtxSetCurrent(ctypes.c_void_p(0))
            lib.cuDevicePrimaryCtxRelease.argtypes = [ctypes.c_int]
            lib.cuDevicePrimaryCtxRelease.restype = ctypes.c_int
            lib.cuDevicePrimaryCtxRelease(dev)
    except Exception:
        return None


def _detect_nvidia() -> List[GpuInfo]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, f"--query-gpu={_SMI_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return []
        gpus = parse_nvidia_smi(out.stdout)
        for gpu in gpus:
            if gpu.vram_total_mb <= 0 or gpu.vram_free_mb <= 0:
                memory = _cuda_driver_memory(gpu.index)
                if memory:
                    total_mb, free_mb = memory
                    if gpu.vram_total_mb <= 0:
                        gpu.vram_total_mb = total_mb
                    if gpu.vram_free_mb <= 0:
                        gpu.vram_free_mb = free_mb
        return [gpu for gpu in gpus if gpu.vram_total_mb > 0]
    except (OSError, subprocess.SubprocessError):
        return []


def _detect_apple_silicon() -> Optional[AppleSilicon]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    chip = "Apple Silicon"
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            chip = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    mem_gb = psutil.virtual_memory().total / (1024**3)
    return AppleSilicon(chip=chip, memory_gb=round(mem_gb))


def _vllm_native_available() -> bool:
    if shutil.which("vllm"):
        return True
    try:
        return importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):
        return False


def _vllm_docker_available() -> bool:
    docker = shutil.which("docker")
    if not docker:
        return False
    try:
        out = subprocess.run(
            [docker, "image", "ls", "--format", "{{.Repository}}"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return False
        return any("vllm" in line for line in out.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return False


def _sglang_available() -> bool:
    try:
        return importlib.util.find_spec("sglang") is not None
    except (ImportError, ValueError):
        return False


def _tgi_available() -> bool:
    docker = shutil.which("docker")
    if not docker:
        return False
    try:
        out = subprocess.run([docker, "image", "inspect",
                              "ghcr.io/huggingface/text-generation-inference:3.3.7"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# Source builds (usually CUDA/Metal-optimized) take priority over generic
# prebuilt binaries, which are often CPU-only.
_LLAMA_LOCATIONS = [
    os.path.expanduser("~/Projects/llama.cpp/build-cuda/bin/llama-server"),
    os.path.expanduser("~/Projects/llama.cpp/build/bin/llama-server"),
    os.path.expanduser("~/llama.cpp/build/bin/llama-server"),
    "/usr/local/bin/llama-server",
    "/opt/homebrew/bin/llama-server",
    os.path.expanduser("~/.local/bin/llama-server"),
    os.path.expanduser("~/.local/opt/llama.cpp/llama-server"),
    os.path.expanduser("~/.local/opt/llama.cpp/bin/llama-server"),
]


def find_llamacpp(extra_path: Optional[str] = None) -> Optional[str]:
    if extra_path and os.path.isfile(extra_path) and os.access(extra_path, os.X_OK):
        return extra_path
    for candidate in _LLAMA_LOCATIONS[:3]:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("llama-server")
    if found:
        return found
    for candidate in _LLAMA_LOCATIONS[3:]:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def find_ikllama(path: Optional[str] = None) -> Optional[str]:
    if path:
        return shutil.which(os.path.expanduser(path))
    if binary := shutil.which("ik-llama-server") or shutil.which("ik_llama-server"):
        return binary
    home = Path.home()
    projects = home / "Projects"
    roots = [projects / "ik_llama.cpp", home / "ik_llama.cpp",
             *sorted(projects.glob("ik_llama.cpp-*"), reverse=True),
             home / ".local/opt/ik_llama.cpp"]
    return next((exe for root in roots for relative in
                 ("build-cuda/bin/llama-server", "build/bin/llama-server", "bin/llama-server")
                 if (exe := shutil.which(str(root / relative)))), None)


def tabbyapi_python(root: Path) -> Optional[Path]:
    if not (root / "main.py").is_file():
        return None
    for name in ("venv", ".venv"):
        for launcher in ("bin/python", "Scripts/python.exe"):
            interpreter = root / name / launcher
            if interpreter.is_file() and os.access(interpreter, os.X_OK):
                return interpreter
    return None


def find_tabbyapi(path: Optional[str] = None) -> Optional[str]:
    home = Path.home()
    roots = [Path(path).expanduser()] if path else [
        parent / name for parent in (home / "Projects", home) for name in ("tabbyAPI", "tabbyapi")
    ]
    return next((str(root.absolute()) for root in roots if tabbyapi_python(root)), None)


def detect_hardware(llamacpp_hint: Optional[str] = None, vllm_hint: Optional[str] = None,
                    ikllama_hint: Optional[str] = None, tabbyapi_hint: Optional[str] = None,
                    local_paths: Optional[Dict[str, str]] = None) -> Hardware:
    """Detect everything. Must never raise — degrade gracefully on any failure."""
    notes: List[str] = []
    try:
        gpus = _detect_nvidia()
    except Exception:
        gpus = []
    apple = None
    try:
        apple = _detect_apple_silicon()
    except Exception:
        pass
    try:
        ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:
        ram_gb = 1.0
    try:
        disk_free_gb = shutil.disk_usage(os.path.expanduser("~")).free / (1024**3)
    except Exception:
        disk_free_gb = 0.0

    engines = EngineAvailability(
        vllm_native=(bool(vllm_hint and os.path.isfile(vllm_hint) and os.access(vllm_hint, os.X_OK))
                     if vllm_hint else _vllm_native_available()),
        vllm_docker=_vllm_docker_available(),
        llamacpp_path=find_llamacpp(llamacpp_hint),
        sglang=_sglang_available(),
        tgi=_tgi_available(),
        ikllama_path=find_ikllama(ikllama_hint),
        tabbyapi_path=find_tabbyapi(tabbyapi_hint),
        **{f"{engine}_path": alternatives.find(engine, (local_paths or {}).get(engine))
           for engine in alternatives.ENGINES},
    )
    if apple and (engines.vllm_native or engines.vllm_docker):
        notes.append("vLLM has no Apple Silicon GPU support — llama.cpp is recommended here.")

    devices = []
    if engines.llamacpp_path:
        if not gpus and shutil.which("nvidia-smi"):
            notes.append("llama.cpp device enumeration is deferred until GPU memory can be queried.")
        elif any(gpu.vram_free_mb < _CUDA_PROBE_HEADROOM_MB for gpu in gpus):
            notes.append("llama.cpp device enumeration is deferred while GPU memory is low.")
        else:
            devices = llama_devices(engines.llamacpp_path)
    return Hardware(
        gpus=gpus,
        apple_silicon=apple,
        cpu_cores=os.cpu_count() or 1,
        ram_gb=ram_gb,
        disk_free_gb=disk_free_gb,
        engines=engines,
        notes=notes,
        numa=detect_numa(),
        llama_devices=devices,
    )


def _node_set(value: str) -> set[int]:
    nodes = set()
    for part in value.strip().split(','):
        bounds = [int(n) for n in part.split('-')]
        if len(bounds) > 2 or min(bounds) < 0 or max(bounds) > 65535:
            raise ValueError('Invalid node list')
        nodes.update(range(bounds[0], bounds[-1] + 1))
    return nodes


def detect_numa(online=None, status=None) -> Dict[str, Any]:
    from pathlib import Path
    linux = platform.system() == 'Linux'
    nodes = None
    if linux:
        try:
            visible = _node_set(Path(online or '/sys/devices/system/node/online').read_text())
            lines = Path(status or '/proc/self/status').read_text().splitlines()
            allowed = next(line.split(':', 1)[1] for line in lines if line.startswith('Mems_allowed_list:'))
            nodes = sorted(visible & _node_set(allowed))
        except (OSError, ValueError, StopIteration):
            pass
    return {'nodes': nodes, 'node_count': len(nodes) if nodes is not None else None,
            'numactl_path': shutil.which('numactl') if linux else None, 'linux': linux}


def _llama_output(binary: str, option: str) -> str:
    env = library_env(binary)
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    try:
        out = subprocess.run([binary, option], capture_output=True, text=True, timeout=8, env=env)
        output = out.stdout + '\n' + out.stderr
        # ik_llama.cpp prints the complete help registry with exit code 1.
        if option == '--help' and out.returncode == 1 and '--model' in output and '--port' in output:
            return output
        return output if out.returncode == 0 else ''
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ''


@lru_cache(maxsize=16)
def _llama_capabilities_cached(binary: str, mtime: int) -> Dict[str, Any]:
    result = {'load_mode': False, 'mtp': None, 'build': None, 'server_options': {}}
    if output := _llama_output(binary, '--help'):
        result['load_mode'] = bool(re.search(r'(?<![\w-])--load-mode(?=\s|=|$)', output))
        for key in ('system_prompt', 'system_prompt_file', 'color', 'no_chat_input_special'):
            flag = '--' + key.replace('_', '-')
            result['server_options'][key] = bool(re.search(r'(?<![\w-])' + re.escape(flag) + r'(?=\s|=|$)', output))
        result['mtp'] = bool(re.search(r'(?<![\w-])--spec-type\s+\S*(?<![\w-])draft-mtp(?![\w-])', output))
    output = _llama_output(binary, '--version')
    match = re.search(r'\(build (\d+)', output) or re.search(r'version: (\d+) \(', output)
    result['build'] = int(match[1]) if match else None
    # The build number counts git commits: 0 without git, tiny in a shallow clone.
    if result['build'] is not None and result['mtp'] and result['build'] < 9180:
        result['build'] = None
    return result


def _llama_identity(binary: str) -> tuple[str, int]:
    resolved = shutil.which(binary) or binary
    try:
        stamp = os.stat(resolved).st_mtime_ns
    except OSError:
        stamp = 0
    return resolved, stamp


def llama_capabilities(binary: str) -> Dict[str, Any]:
    return _llama_capabilities_cached(*_llama_identity(binary))


@lru_cache(maxsize=16)
def _llama_devices_cached(binary: str, mtime: int, visible_devices: str | None) -> list[dict[str, str]]:
    return [{'name': match[1], 'description': match[2]}
            for line in _llama_output(binary, '--list-devices').splitlines()
            if (match := re.match(r'^\s*([A-Za-z][A-Za-z0-9_]*\d+):\s+(.+)$', line))]


def llama_devices(binary: str) -> list[dict[str, str]]:
    return _llama_devices_cached(*_llama_identity(binary), os.environ.get('CUDA_VISIBLE_DEVICES'))
