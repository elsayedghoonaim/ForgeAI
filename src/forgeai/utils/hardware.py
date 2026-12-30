"""
Cross-platform hardware profiling and capability classification for ForgeAI.

Probes CPU cores, live host RAM, NVIDIA CUDA GPUs, AMD ROCm, Apple Silicon
unified memory / Metal, and installed inference backends with zero heavy eager
imports so startup stays instant on both edge laptops and multi-GPU servers.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import psutil

from forgeai.utils.gpu import GPUInfo, GPUTopology, detect_gpus


class HardwareTier(str, Enum):
    """Coarse hardware capability tier used by the automatic runtime planner."""

    EDGE = "edge"                # Weak CPU-only (<12 GiB free RAM), 8 GiB Mac, or <3.5 GiB GPU
    CONSTRAINED = "constrained"  # Entry GPU (3.5-10 GiB free VRAM), 12-22 GiB Apple Silicon, or >=12 GiB CPU
    MEDIUM = "medium"            # Mid GPU (10-22 GiB free VRAM) or >=24 GiB Apple Silicon
    HIGH = "high"                # High-end workstation/server GPU (22-60 GiB total free VRAM)
    ULTRA = "ultra"              # Multi-GPU powerhouse (>=40 GiB across 2+ GPUs) or >=60 GiB single GPU


@dataclass(frozen=True)
class CPUInfo:
    """Host CPU and system RAM summary."""

    architecture: str
    brand: str
    physical_cores: int
    logical_cores: int
    total_ram_mb: float
    available_ram_mb: float
    supports_bf16: bool = False

    @property
    def recommended_threads(self) -> int:
        """Compute thread budget that maximizes decode speed without starving the event loop."""
        if self.physical_cores <= 2:
            return max(1, self.physical_cores)
        if self.physical_cores <= 4:
            return self.physical_cores - 1
        return max(2, self.physical_cores - 1)


@dataclass(frozen=True)
class AppleSiliconInfo:
    """Apple Silicon unified-memory / Metal summary."""

    is_apple_silicon: bool = False
    chip_name: str = ""
    unified_memory_mb: float = 0.0
    available_memory_mb: float = 0.0
    gpu_budget_mb: float = 0.0


@dataclass(frozen=True)
class InstalledBackends:
    """Fast availability probe of optional inference libraries (via importlib.util.find_spec)."""

    vllm: bool = False
    mlx_lm: bool = False
    mlx: bool = False
    transformers: bool = False
    torch: bool = False
    accelerate: bool = False
    bitsandbytes: bool = False

    def available_inference_backends(self, *, is_apple_silicon: bool = False) -> tuple[str, ...]:
        """Return installed inference backend names in general performance priority."""
        available: list[str] = []
        if self.vllm:
            available.append("vllm")
        if is_apple_silicon and self.mlx_lm:
            available.append("mlx")
        if self.transformers and self.torch:
            available.append("transformers")
        return tuple(available)


@dataclass(frozen=True)
class HardwareProfile:
    """Complete snapshot of host hardware and installed runtime capabilities."""

    os_name: str
    os_release: str
    is_wsl: bool
    cpu: CPUInfo
    gpu_topology: GPUTopology = field(default_factory=GPUTopology)
    is_rocm: bool = False
    apple_silicon: AppleSiliconInfo = field(default_factory=AppleSiliconInfo)
    installed_backends: InstalledBackends = field(default_factory=InstalledBackends)
    tier: HardwareTier = HardwareTier.EDGE
    accelerator_kind: str = "cpu"  # "cuda", "rocm", "mps", "cpu"
    effective_memory_mb: float = 0.0
    effective_free_memory_mb: float = 0.0

    @property
    def has_cuda(self) -> bool:
        return self.accelerator_kind == "cuda" and self.gpu_topology.gpu_count > 0

    @property
    def has_rocm(self) -> bool:
        return self.accelerator_kind == "rocm" and self.gpu_topology.gpu_count > 0

    @property
    def has_discrete_gpu(self) -> bool:
        return self.has_cuda or self.has_rocm

    @property
    def has_apple_gpu(self) -> bool:
        return self.apple_silicon.is_apple_silicon

    @property
    def max_compute_capability(self) -> tuple[int, int]:
        if not self.gpu_topology.gpus:
            return (0, 0)
        return max(g.compute_capability for g in self.gpu_topology.gpus)

    @property
    def min_compute_capability(self) -> tuple[int, int]:
        if not self.gpu_topology.gpus:
            return (0, 0)
        return min(g.compute_capability for g in self.gpu_topology.gpus)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to JSON-friendly dictionary for CLI/API diagnostics."""
        return {
            "os": self.os_name,
            "os_release": self.os_release,
            "is_wsl": self.is_wsl,
            "tier": self.tier.value,
            "accelerator": self.accelerator_kind,
            "effective_memory_mb": round(self.effective_memory_mb, 1),
            "effective_free_memory_mb": round(self.effective_free_memory_mb, 1),
            "cpu": {
                "architecture": self.cpu.architecture,
                "brand": self.cpu.brand,
                "physical_cores": self.cpu.physical_cores,
                "logical_cores": self.cpu.logical_cores,
                "recommended_threads": self.cpu.recommended_threads,
                "total_ram_mb": round(self.cpu.total_ram_mb, 1),
                "available_ram_mb": round(self.cpu.available_ram_mb, 1),
                "supports_bf16": self.cpu.supports_bf16,
            },
            "gpus": [
                {
                    "index": g.index,
                    "name": g.name,
                    "total_memory_mb": round(g.total_memory_mb, 1),
                    "free_memory_mb": round(g.free_memory_mb, 1),
                    "used_memory_mb": round(g.used_memory_mb, 1),
                    "compute_capability": f"{g.compute_capability[0]}.{g.compute_capability[1]}",
                    "numa_node": g.numa_node,
                }
                for g in self.gpu_topology.gpus
            ],
            "gpu_summary": {
                "count": self.gpu_topology.gpu_count,
                "driver_version": self.gpu_topology.driver_version,
                "has_nvlink": self.gpu_topology.has_nvlink,
                "recommended_tp_size": self.gpu_topology.recommended_tp_size,
                "is_rocm": self.is_rocm,
            },
            "apple_silicon": {
                "detected": self.apple_silicon.is_apple_silicon,
                "chip": self.apple_silicon.chip_name,
                "unified_memory_mb": round(self.apple_silicon.unified_memory_mb, 1),
                "gpu_budget_mb": round(self.apple_silicon.gpu_budget_mb, 1),
            },
            "installed_backends": {
                "vllm": self.installed_backends.vllm,
                "mlx_lm": self.installed_backends.mlx_lm,
                "transformers": self.installed_backends.transformers,
                "torch": self.installed_backends.torch,
                "accelerate": self.installed_backends.accelerate,
                "bitsandbytes": self.installed_backends.bitsandbytes,
                "available_engines": list(
                    self.installed_backends.available_inference_backends(
                        is_apple_silicon=self.apple_silicon.is_apple_silicon
                    )
                ),
            },
        }


def _module_available(name: str) -> bool:
    """Fast check whether a Python module is importable without executing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def detect_installed_backends() -> InstalledBackends:
    """Probe which optional inference packages are installed in the current environment."""
    return InstalledBackends(
        vllm=_module_available("vllm"),
        mlx_lm=_module_available("mlx_lm"),
        mlx=_module_available("mlx"),
        transformers=_module_available("transformers"),
        torch=_module_available("torch"),
        accelerate=_module_available("accelerate"),
        bitsandbytes=_module_available("bitsandbytes"),
    )


def _detect_cpu_brand(os_name: str) -> str:
    """Best-effort human-readable CPU/SoC model string."""
    if os_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    elif os_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        _, val = line.split(":", 1)
                        val = val.strip()
                        if val:
                            return val
        except OSError:
            pass
    proc = platform.processor()
    return proc or platform.machine() or "unknown"


def _detect_is_wsl(os_name: str, os_release: str) -> bool:
    return os_name == "Linux" and (
        "wsl" in os_release.lower()
        or "microsoft" in os_release.lower()
        or os.environ.get("WSL_DISTRO_NAME") is not None
        or os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop")
    )


def _detect_is_rocm() -> bool:
    return bool(
        os.environ.get("ROCM_HOME")
        or os.environ.get("HIP_VISIBLE_DEVICES")
        or os.environ.get("FORGEAI_IS_ROCM") == "1"
    )


def _detect_gpus_via_torch_if_loaded() -> GPUTopology | None:
    """Fallback GPU query using PyTorch only if torch is already imported (zero import penalty)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        if not (hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available()):
            return None
        count = int(torch_mod.cuda.device_count())
        if count <= 0:
            return None
        gpus: list[GPUInfo] = []
        for idx in range(count):
            props = torch_mod.cuda.get_device_properties(idx)
            total_mb = float(props.total_memory) / (1024 * 1024)
            free_mb = total_mb * 0.90
            try:
                free_b, total_b = torch_mod.cuda.mem_get_info(idx)
                free_mb = float(free_b) / (1024 * 1024)
                total_mb = float(total_b) / (1024 * 1024)
            except Exception:
                pass
            cc = (int(getattr(props, "major", 0)), int(getattr(props, "minor", 0)))
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=str(getattr(props, "name", f"GPU {idx}")),
                    total_memory_mb=total_mb,
                    free_memory_mb=free_mb,
                    used_memory_mb=max(0.0, total_mb - free_mb),
                    compute_capability=cc,
                )
            )
        from forgeai.utils.gpu import _calculate_tp_size

        topo = GPUTopology(gpus=gpus)
        topo.recommended_tp_size = _calculate_tp_size(topo)
        return topo
    except Exception:
        return None


def classify_hardware_tier(
    *,
    gpu_topology: GPUTopology,
    apple_silicon: AppleSiliconInfo,
    cpu: CPUInfo,
) -> tuple[HardwareTier, str, float, float]:
    """
    Classify host into (tier, accelerator_kind, effective_memory_mb, effective_free_memory_mb).

    All thresholds use GiB (1024 MiB) so consumer GPUs (4/6/8/12/16/24 GiB) and
    datacenter GPUs (40/80 GiB+) map intuitively.
    """
    is_rocm = _detect_is_rocm()

    if gpu_topology.gpu_count > 0:
        accel = "rocm" if is_rocm else "cuda"
        total_vram = gpu_topology.total_memory_mb
        free_vram = gpu_topology.total_free_memory_mb
        gpu_count = gpu_topology.gpu_count

        if (gpu_count >= 2 and free_vram >= 40 * 1024) or free_vram >= 60 * 1024:
            return HardwareTier.ULTRA, accel, total_vram, free_vram
        if free_vram >= 20 * 1024:
            return HardwareTier.HIGH, accel, total_vram, free_vram
        if free_vram >= 10 * 1024:
            return HardwareTier.MEDIUM, accel, total_vram, free_vram
        if free_vram >= 3.5 * 1024:
            return HardwareTier.CONSTRAINED, accel, total_vram, free_vram
        return HardwareTier.EDGE, accel, total_vram, free_vram

    if apple_silicon.is_apple_silicon:
        unified = apple_silicon.unified_memory_mb
        budget = apple_silicon.gpu_budget_mb
        if unified >= 64 * 1024:
            return HardwareTier.HIGH, "mps", unified, budget
        if unified >= 24 * 1024:
            return HardwareTier.MEDIUM, "mps", unified, budget
        if unified >= 12 * 1024:
            return HardwareTier.CONSTRAINED, "mps", unified, budget
        return HardwareTier.EDGE, "mps", unified, budget

    # CPU-only host
    if cpu.available_ram_mb >= 12 * 1024:
        return HardwareTier.CONSTRAINED, "cpu", cpu.total_ram_mb, cpu.available_ram_mb
    return HardwareTier.EDGE, "cpu", cpu.total_ram_mb, cpu.available_ram_mb


_PROFILE_CACHE: tuple[float, HardwareProfile] | None = None
_PROFILE_CACHE_TTL_SECONDS = 5.0


def detect_hardware(
    *,
    refresh: bool = False,
    gpu_topology: GPUTopology | None = None,
    installed_backends: InstalledBackends | None = None,
) -> HardwareProfile:
    """
    Detect host hardware and installed backends, classifying the device tier.

    Results are cached briefly (5s) unless ``refresh=True`` or overrides are supplied.
    """
    global _PROFILE_CACHE
    use_cache = gpu_topology is None and installed_backends is None and not refresh
    if use_cache and _PROFILE_CACHE is not None:
        ts, cached = _PROFILE_CACHE
        if (time.monotonic() - ts) < _PROFILE_CACHE_TTL_SECONDS:
            return cached

    os_name = platform.system()
    os_release = platform.release()
    arch = platform.machine().lower()
    is_wsl = _detect_is_wsl(os_name, os_release)
    is_rocm = _detect_is_rocm()

    vm = psutil.virtual_memory()
    total_ram_mb = float(vm.total) / (1024 * 1024)
    available_ram_mb = float(vm.available) / (1024 * 1024)
    physical_cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    logical_cores = psutil.cpu_count(logical=True) or physical_cores
    brand = _detect_cpu_brand(os_name)
    supports_bf16 = arch in ("arm64", "aarch64")

    cpu = CPUInfo(
        architecture=arch,
        brand=brand,
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        total_ram_mb=total_ram_mb,
        available_ram_mb=available_ram_mb,
        supports_bf16=supports_bf16,
    )

    is_apple = os_name == "Darwin" and arch in ("arm64", "aarch64")
    if is_apple:
        # Leave at least ~3 GiB (or 28% of unified RAM) for macOS window server and OS.
        safe_ceiling = max(0.0, total_ram_mb - max(3072.0, total_ram_mb * 0.28))
        gpu_budget_mb = min(available_ram_mb * 0.85, safe_ceiling)
        apple_info = AppleSiliconInfo(
            is_apple_silicon=True,
            chip_name=brand,
            unified_memory_mb=total_ram_mb,
            available_memory_mb=available_ram_mb,
            gpu_budget_mb=max(0.0, gpu_budget_mb),
        )
    else:
        apple_info = AppleSiliconInfo()

    topo = gpu_topology
    if topo is None:
        if is_apple:
            topo = GPUTopology()
        else:
            try:
                topo = detect_gpus()
            except Exception:
                topo = GPUTopology()
            if topo.gpu_count == 0:
                torch_topo = _detect_gpus_via_torch_if_loaded()
                if torch_topo is not None:
                    topo = torch_topo

    backends = installed_backends if installed_backends is not None else detect_installed_backends()
    tier, accel, eff_total, eff_free = classify_hardware_tier(
        gpu_topology=topo,
        apple_silicon=apple_info,
        cpu=cpu,
    )

    profile = HardwareProfile(
        os_name=os_name,
        os_release=os_release,
        is_wsl=is_wsl,
        cpu=cpu,
        gpu_topology=topo,
        is_rocm=is_rocm,
        apple_silicon=apple_info,
        installed_backends=backends,
        tier=tier,
        accelerator_kind=accel,
        effective_memory_mb=eff_total,
        effective_free_memory_mb=eff_free,
    )

    if use_cache:
        _PROFILE_CACHE = (time.monotonic(), profile)

    return profile


def clear_hardware_cache() -> None:
    """Clear the short-lived hardware detection cache (useful in tests)."""
    global _PROFILE_CACHE
    _PROFILE_CACHE = None


def build_simulated_hardware(
    *,
    os_name: str = "Linux",
    gpus: int = 0,
    vram_gb_per_gpu: float = 0.0,
    free_vram_ratio: float = 0.92,
    compute_capability: tuple[int, int] = (8, 9),
    has_nvlink: bool = False,
    ram_gb: float = 16.0,
    free_ram_ratio: float = 0.75,
    cpu_cores: int = 8,
    apple_silicon: bool = False,
    installed_backends: InstalledBackends | None = None,
) -> HardwareProfile:
    """Construct a synthetic HardwareProfile for dry-run planning (`forgeai plan`) and tests."""
    total_ram_mb = ram_gb * 1024.0
    avail_ram_mb = total_ram_mb * free_ram_ratio
    arch = "arm64" if apple_silicon else "x86_64"
    effective_os = "Darwin" if apple_silicon else os_name

    cpu = CPUInfo(
        architecture=arch,
        brand="Apple Silicon (Simulated)" if apple_silicon else f"Simulated {cpu_cores}-core CPU",
        physical_cores=max(1, cpu_cores),
        logical_cores=max(1, cpu_cores * (1 if apple_silicon else 2)),
        total_ram_mb=total_ram_mb,
        available_ram_mb=avail_ram_mb,
        supports_bf16=apple_silicon or cpu_cores >= 8,
    )

    gpu_list: list[GPUInfo] = []
    if not apple_silicon and gpus > 0 and vram_gb_per_gpu > 0:
        for i in range(gpus):
            total_v = vram_gb_per_gpu * 1024.0
            free_v = total_v * free_vram_ratio
            gpu_list.append(
                GPUInfo(
                    index=i,
                    name=f"Simulated GPU {vram_gb_per_gpu:.0f}GB",
                    total_memory_mb=total_v,
                    free_memory_mb=free_v,
                    used_memory_mb=total_v - free_v,
                    compute_capability=compute_capability,
                    numa_node=0,
                )
            )

    from forgeai.utils.gpu import _calculate_tp_size

    topo = GPUTopology(gpus=gpu_list, has_nvlink=has_nvlink)
    topo.recommended_tp_size = _calculate_tp_size(topo)

    if apple_silicon:
        safe_ceiling = max(0.0, total_ram_mb - max(3072.0, total_ram_mb * 0.28))
        apple_info = AppleSiliconInfo(
            is_apple_silicon=True,
            chip_name=f"Apple Silicon ({ram_gb:.0f} GB Unified)",
            unified_memory_mb=total_ram_mb,
            available_memory_mb=avail_ram_mb,
            gpu_budget_mb=min(avail_ram_mb * 0.85, safe_ceiling),
        )
    else:
        apple_info = AppleSiliconInfo()

    if installed_backends is None:
        installed_backends = InstalledBackends(
            vllm=(effective_os == "Linux" and len(gpu_list) > 0),
            mlx_lm=apple_silicon,
            mlx=apple_silicon,
            transformers=True,
            torch=True,
            accelerate=True,
            bitsandbytes=(len(gpu_list) > 0),
        )

    tier, accel, eff_total, eff_free = classify_hardware_tier(
        gpu_topology=topo,
        apple_silicon=apple_info,
        cpu=cpu,
    )

    return HardwareProfile(
        os_name=effective_os,
        os_release="simulated",
        is_wsl=False,
        cpu=cpu,
        gpu_topology=topo,
        is_rocm=False,
        apple_silicon=apple_info,
        installed_backends=installed_backends,
        tier=tier,
        accelerator_kind=accel,
        effective_memory_mb=eff_total,
        effective_free_memory_mb=eff_free,
    )
