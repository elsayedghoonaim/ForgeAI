"""
Automatic hardware-adaptive runtime planner for ForgeAI.

Inspects live host hardware and model metadata to choose the best inference
backend (vLLM, MLX, or Transformers), scale parallelism/batching/context up to
unleash powerhouse GPUs, tighten memory budgets on weak or constrained devices,
and precompute an ordered OOM fallback cascade.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forgeai.core.config import BackendType
from forgeai.utils.gpu import recommend_gpu_memory_utilization
from forgeai.utils.hardware import HardwareProfile, HardwareTier, detect_hardware
from forgeai.utils.memory_estimator import estimate_vram

# Regex for parameter hints in Hugging Face repo IDs (e.g., 0.6B, 1.5B, 7B, E2B, 8x7B)
_MOE_PARAM_RE = re.compile(r"(?:^|[^a-z0-9])(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b(?:[^a-z0-9]|$)", re.IGNORECASE)
_DENSE_PARAM_RE = re.compile(r"(?:^|[^a-z0-9])e?(\d+(?:\.\d+)?)\s*b(?:[^a-z0-9]|$)", re.IGNORECASE)


@dataclass(frozen=True)
class ModelSpec:
    """Best-effort architectural and footprint metadata for a model."""

    model_ref: str
    param_count_billions: float = 7.0
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    native_max_model_len: int = 32768
    disk_weights_mb: float | None = None
    pre_quantized: str | None = None  # "awq", "gptq", "fp8", "bitsandbytes", "int4", "int8"
    from_local_config: bool = False


@dataclass(frozen=True)
class ExecutionPlan:
    """Resolved runtime configuration plus human-readable rationale and OOM fallbacks."""

    backend: BackendType
    device: str
    hardware_tier: HardwareTier
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 4096
    max_num_seqs: int = 4
    max_num_batched_tokens: int | None = None
    dtype: str = "auto"
    weight_quantization: str = "none"
    kv_cache_dtype: str = "auto"
    enforce_eager: bool = False
    enable_prefix_caching: bool | None = None
    enable_chunked_prefill: bool | None = None
    cpu_offload_gb: float = 0.0
    cpu_threads: int = 4
    low_cpu_mem_usage: bool = True
    estimated_memory_mb: float = 0.0
    available_memory_mb: float = 0.0
    fits_comfortably: bool = True
    backend_installed: bool = True
    install_hint: str = ""
    reasons: tuple[str, ...] = field(default_factory=tuple)
    fallback_plans: tuple[ExecutionPlan, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend.value,
            "device": self.device,
            "hardware_tier": self.hardware_tier.value,
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "dtype": self.dtype,
            "weight_quantization": self.weight_quantization,
            "kv_cache_dtype": self.kv_cache_dtype,
            "enforce_eager": self.enforce_eager,
            "enable_prefix_caching": self.enable_prefix_caching,
            "enable_chunked_prefill": self.enable_chunked_prefill,
            "cpu_offload_gb": self.cpu_offload_gb,
            "cpu_threads": self.cpu_threads,
            "low_cpu_mem_usage": self.low_cpu_mem_usage,
            "estimated_memory_mb": round(self.estimated_memory_mb, 1),
            "available_memory_mb": round(self.available_memory_mb, 1),
            "fits_comfortably": self.fits_comfortably,
            "backend_installed": self.backend_installed,
            "install_hint": self.install_hint,
            "reasons": list(self.reasons),
            "fallback_count": len(self.fallback_plans),
            "fallbacks": [
                {
                    "backend": fb.backend.value,
                    "device": fb.device,
                    "max_model_len": fb.max_model_len,
                    "max_num_seqs": fb.max_num_seqs,
                    "enforce_eager": fb.enforce_eager,
                    "gpu_memory_utilization": fb.gpu_memory_utilization,
                    "cpu_offload_gb": fb.cpu_offload_gb,
                    "weight_quantization": fb.weight_quantization,
                    "kv_cache_dtype": fb.kv_cache_dtype,
                    "reasons": list(fb.reasons),
                }
                for fb in self.fallback_plans
            ],
        }


def _detect_pre_quantization_from_name(model_ref: str) -> str | None:
    lower = model_ref.lower()
    if "awq" in lower:
        return "awq"
    if "gptq" in lower:
        return "gptq"
    if "fp8" in lower:
        return "fp8"
    if "4bit" in lower or "4-bit" in lower or "bnb-4bit" in lower:
        return "int4"
    if "8bit" in lower or "8-bit" in lower:
        return "int8"
    return None


def _estimate_params_from_name(model_ref: str) -> float:
    moe = _MOE_PARAM_RE.search(model_ref)
    if moe:
        experts = int(moe.group(1))
        per_expert = float(moe.group(2))
        # MoE total params are typically ~0.82 * experts * per_expert due to shared layers
        return max(1.0, round(experts * per_expert * 0.82, 2))
    dense = _DENSE_PARAM_RE.search(model_ref)
    if dense:
        val = float(dense.group(1))
        if 0.05 <= val <= 2000.0:
            return val
    lower = model_ref.lower()
    if "tiny" in lower or "mini" in lower or "small" in lower or "gpt2" in lower:
        return 1.5
    return 7.0


def inspect_model_spec(
    model_ref: str,
    snapshot_path: Path | str | None = None,
) -> ModelSpec:
    """Inspect local model config.json and safetensors sizes when present, else infer from name."""
    candidate_dir: Path | None = None
    if snapshot_path is not None:
        p = Path(snapshot_path)
        if p.is_dir():
            candidate_dir = p
    if candidate_dir is None and model_ref:
        p = Path(model_ref)
        if p.is_dir():
            candidate_dir = p

    pre_quant = _detect_pre_quantization_from_name(model_ref)
    param_b = _estimate_params_from_name(model_ref)
    num_layers = 32
    num_kv_heads = 8
    head_dim = 128
    native_max_len = 32768
    disk_mb: float | None = None
    from_local = False

    if candidate_dir is not None:
        config_path = candidate_dir / "config.json"
        if config_path.is_file():
            try:
                cfg = json.loads(config_path.read_text(encoding="utf-8"))
                from_local = True
                if isinstance(cfg.get("num_hidden_layers"), int) and cfg["num_hidden_layers"] > 0:
                    num_layers = cfg["num_hidden_layers"]
                elif isinstance(cfg.get("n_layer"), int) and cfg["n_layer"] > 0:
                    num_layers = cfg["n_layer"]

                n_heads = cfg.get("num_attention_heads") or cfg.get("n_head") or 32
                n_kv = cfg.get("num_key_value_heads") or n_heads
                if isinstance(n_kv, int) and n_kv > 0:
                    num_kv_heads = n_kv

                hidden_size = cfg.get("hidden_size") or cfg.get("n_embd") or 4096
                if isinstance(cfg.get("head_dim"), int) and cfg["head_dim"] > 0:
                    head_dim = cfg["head_dim"]
                elif isinstance(hidden_size, int) and isinstance(n_heads, int) and n_heads > 0:
                    head_dim = max(32, hidden_size // n_heads)

                max_pos = (
                    cfg.get("max_position_embeddings")
                    or cfg.get("max_seq_len")
                    or cfg.get("n_positions")
                )
                if isinstance(max_pos, int) and max_pos >= 256:
                    native_max_len = max_pos

                qcfg = cfg.get("quantization_config") or cfg.get("quantization")
                if isinstance(qcfg, dict):
                    qmethod = str(qcfg.get("quant_method", "")).lower()
                    bits = qcfg.get("bits")
                    if qmethod in ("awq", "gptq", "fp8", "bitsandbytes"):
                        pre_quant = qmethod
                    elif bits == 4:
                        pre_quant = "int4"
                    elif bits == 8:
                        pre_quant = "int8"
            except Exception:
                pass

        try:
            st_files = list(candidate_dir.rglob("*.safetensors"))
            if st_files:
                total_bytes = sum(f.stat().st_size for f in st_files if f.is_file())
                if total_bytes > 0:
                    disk_mb = total_bytes / (1024 * 1024)
                    # Estimate param count from actual safetensors size if name lacked a hint
                    bpp = 0.5 if pre_quant in ("awq", "gptq", "int4") else 1.0 if pre_quant in ("fp8", "int8") else 2.0
                    inferred_b = (total_bytes / bpp) / 1e9
                    if inferred_b >= 0.05:
                        param_b = round(inferred_b, 2)
        except OSError:
            pass

    return ModelSpec(
        model_ref=model_ref,
        param_count_billions=param_b,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        native_max_model_len=native_max_len,
        disk_weights_mb=disk_mb,
        pre_quantized=pre_quant,
        from_local_config=from_local,
    )


def _precision_for_quant(weight_quant: str, default_dtype: str = "float16") -> str:
    q = weight_quant.lower().strip()
    if q in ("awq", "gptq", "int4", "bitsandbytes"):
        return "int4"
    if q in ("fp8", "int8"):
        return "int8"
    if default_dtype in ("float32", "fp32"):
        return "float32"
    return "float16"


def _round_context_len(tokens: int, floor: int = 1024, ceiling: int = 32768) -> int:
    """Snap a safe context length to a clean power-of-two / 512-token boundary."""
    clamped = max(floor, min(tokens, ceiling))
    for step in (131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512):
        if clamped >= step:
            return step
    return max(256, (clamped // 256) * 256)


class AutoRuntimePlanner:
    """
    Hardware-adaptive planner that turns raw hardware + model specs into a concrete
    ExecutionPlan and ordered OOM fallback cascade.
    """

    def __init__(self, hardware: HardwareProfile | None = None) -> None:
        self._hardware = hardware

    @property
    def hardware(self) -> HardwareProfile:
        return self._hardware if self._hardware is not None else detect_hardware()

    def plan(
        self,
        model_ref: str,
        *,
        hardware: HardwareProfile | None = None,
        snapshot_path: Path | str | None = None,
        requested_backend: BackendType | str = BackendType.AUTO,
        requested_device: str = "auto",
        requested_tp: int | None = None,
        requested_pp: int = 1,
        requested_gpu_util: float | None = None,
        requested_max_model_len: int | None = None,
        requested_max_num_seqs: int | None = None,
        requested_kv_cache_dtype: str | None = None,
        requested_weight_quantization: str | None = None,
        requested_enforce_eager: bool | None = None,
        requested_dtype: str | None = None,
        requested_cpu_offload_gb: float | None = None,
        requested_cpu_threads: int | None = None,
        auto_tune: bool = True,
    ) -> ExecutionPlan:
        """Compute the optimal ExecutionPlan and OOM recovery fallbacks for ``model_ref``."""
        hw = hardware if hardware is not None else self.hardware
        spec = inspect_model_spec(model_ref, snapshot_path=snapshot_path)

        backend_enum = (
            requested_backend
            if isinstance(requested_backend, BackendType)
            else BackendType(str(requested_backend).lower().strip())
        )

        # Resolve which backend to target
        chosen_backend, backend_reasons, installed, install_hint = self._select_backend(
            hw=hw,
            spec=spec,
            requested_backend=backend_enum,
            requested_device=requested_device,
        )

        if chosen_backend == BackendType.VLLM:
            primary = self._plan_vllm(
                hw=hw,
                spec=spec,
                reasons=backend_reasons,
                installed=installed,
                install_hint=install_hint,
                requested_tp=requested_tp,
                requested_pp=requested_pp,
                requested_gpu_util=requested_gpu_util,
                requested_max_model_len=requested_max_model_len,
                requested_max_num_seqs=requested_max_num_seqs,
                requested_kv_cache_dtype=requested_kv_cache_dtype,
                requested_weight_quantization=requested_weight_quantization,
                requested_enforce_eager=requested_enforce_eager,
                requested_dtype=requested_dtype,
                requested_cpu_offload_gb=requested_cpu_offload_gb,
                auto_tune=auto_tune,
            )
            fallbacks = self._build_vllm_fallbacks(primary, hw, spec) if auto_tune else ()
            return ExecutionPlan(**{**primary.__dict__, "fallback_plans": fallbacks})

        if chosen_backend == BackendType.MLX:
            primary = self._plan_mlx(
                hw=hw,
                spec=spec,
                reasons=backend_reasons,
                installed=installed,
                install_hint=install_hint,
                requested_max_model_len=requested_max_model_len,
                requested_max_num_seqs=requested_max_num_seqs,
                requested_weight_quantization=requested_weight_quantization,
                auto_tune=auto_tune,
            )
            fallbacks = self._build_mlx_fallbacks(primary, hw, spec) if auto_tune else ()
            return ExecutionPlan(**{**primary.__dict__, "fallback_plans": fallbacks})

        # Universal Transformers backend (CPU, Apple MPS, Windows/Linux low-VRAM CUDA)
        primary = self._plan_transformers(
            hw=hw,
            spec=spec,
            reasons=backend_reasons,
            installed=installed,
            install_hint=install_hint,
            requested_device=requested_device,
            requested_max_model_len=requested_max_model_len,
            requested_max_num_seqs=requested_max_num_seqs,
            requested_weight_quantization=requested_weight_quantization,
            requested_dtype=requested_dtype,
            requested_cpu_threads=requested_cpu_threads,
            auto_tune=auto_tune,
        )
        fallbacks = self._build_transformers_fallbacks(primary, hw, spec) if auto_tune else ()
        return ExecutionPlan(**{**primary.__dict__, "fallback_plans": fallbacks})

    def _select_backend(
        self,
        *,
        hw: HardwareProfile,
        spec: ModelSpec,
        requested_backend: BackendType,
        requested_device: str,
    ) -> tuple[BackendType, list[str], bool, str]:
        reasons: list[str] = []
        inst = hw.installed_backends

        if requested_backend != BackendType.AUTO:
            if requested_backend == BackendType.VLLM:
                reasons.append("Backend explicitly set to 'vllm'.")
                return (
                    BackendType.VLLM,
                    reasons,
                    inst.vllm,
                    "" if inst.vllm else "pip install 'forgeai[gpu]'",
                )
            if requested_backend == BackendType.MLX:
                reasons.append("Backend explicitly set to 'mlx'.")
                return (
                    BackendType.MLX,
                    reasons,
                    inst.mlx_lm,
                    "" if inst.mlx_lm else "pip install 'forgeai[mlx]'",
                )
            reasons.append("Backend explicitly set to 'transformers'.")
            tf_ok = inst.transformers and inst.torch
            return (
                BackendType.TRANSFORMERS,
                reasons,
                tf_ok,
                "" if tf_ok else "pip install 'forgeai[cpu]'",
            )

        # AUTO mode: choose the strongest compatible engine for the host!
        if requested_device == "cpu":
            reasons.append("Device explicitly forced to 'cpu' → selecting portable 'transformers' backend.")
            tf_ok = inst.transformers and inst.torch
            return (
                BackendType.TRANSFORMERS,
                reasons,
                tf_ok,
                "" if tf_ok else "pip install 'forgeai[cpu]'",
            )

        # 1. Strong/Mid/Constrained CUDA or ROCm GPU on Linux/WSL2 -> vLLM
        can_use_vllm_hw = (
            hw.os_name == "Linux"
            and hw.has_discrete_gpu
            and hw.effective_free_memory_mb >= 3.5 * 1024
        )
        if can_use_vllm_hw and inst.vllm:
            reasons.append(
                f"Detected {hw.gpu_topology.gpu_count}x {hw.accelerator_kind.upper()} GPU "
                f"({hw.effective_free_memory_mb / 1024:.1f} GiB free, tier={hw.tier.value}) "
                "with vLLM installed → selecting high-throughput 'vllm' backend."
            )
            return BackendType.VLLM, reasons, True, ""

        # 2. Apple Silicon unified memory -> MLX (native Metal) if installed, else Transformers MPS
        if hw.has_apple_gpu:
            if inst.mlx_lm:
                reasons.append(
                    f"Detected Apple Silicon ({hw.apple_silicon.chip_name}, "
                    f"{hw.apple_silicon.unified_memory_mb / 1024:.0f} GiB unified, tier={hw.tier.value}) "
                    "→ selecting native Metal 'mlx' backend."
                )
                return BackendType.MLX, reasons, True, ""
            if inst.transformers and inst.torch:
                reasons.append(
                    f"Detected Apple Silicon ({hw.apple_silicon.chip_name}); mlx-lm not installed "
                    "→ selecting 'transformers' on Apple Metal (MPS)."
                )
                return BackendType.TRANSFORMERS, reasons, True, "pip install 'forgeai[mlx]' for faster native Metal"
            reasons.append(
                f"Detected Apple Silicon ({hw.apple_silicon.chip_name}); no inference extra installed yet."
            )
            return BackendType.MLX, reasons, False, "pip install 'forgeai[portable]'"

        # 3. Discrete GPU without vLLM installed (e.g. Windows CUDA, or Linux dev env with torch/transformers)
        if hw.has_discrete_gpu and inst.transformers and inst.torch:
            reasons.append(
                f"Detected {hw.accelerator_kind.upper()} GPU on {hw.os_name} without vLLM "
                "→ selecting adaptive 'transformers' backend on GPU."
            )
            hint = "pip install 'forgeai[gpu]'" if hw.os_name == "Linux" else ""
            return BackendType.TRANSFORMERS, reasons, True, hint

        # 4. Weak GPU (<3.5 GiB) or CPU-only host -> Transformers portable backend
        if inst.transformers and inst.torch:
            reasons.append(
                f"Detected {hw.accelerator_kind.upper()} host ({hw.cpu.available_ram_mb / 1024:.1f} GiB free RAM, "
                f"tier={hw.tier.value}) → selecting portable 'transformers' backend."
            )
            return BackendType.TRANSFORMERS, reasons, True, ""

        # 5. Nothing installed yet: recommend the optimal extra for this machine
        if can_use_vllm_hw:
            reasons.append(
                f"Detected {hw.accelerator_kind.upper()} GPU on Linux; install vLLM extra for full GPU speed."
            )
            return BackendType.VLLM, reasons, False, "pip install 'forgeai[gpu]'"

        reasons.append(
            f"Detected {hw.os_name}/{hw.accelerator_kind.upper()} (tier={hw.tier.value}); "
            "install portable runtime for CPU/MPS/low-VRAM inference."
        )
        return BackendType.TRANSFORMERS, reasons, False, "pip install 'forgeai[portable]'"

    def _plan_vllm(
        self,
        *,
        hw: HardwareProfile,
        spec: ModelSpec,
        reasons: list[str],
        installed: bool,
        install_hint: str,
        requested_tp: int | None,
        requested_pp: int,
        requested_gpu_util: float | None,
        requested_max_model_len: int | None,
        requested_max_num_seqs: int | None,
        requested_kv_cache_dtype: str | None,
        requested_weight_quantization: str | None,
        requested_enforce_eager: bool | None,
        requested_dtype: str | None,
        requested_cpu_offload_gb: float | None,
        auto_tune: bool,
    ) -> ExecutionPlan:
        topo = hw.gpu_topology
        rec_tp = max(1, topo.recommended_tp_size)

        # 1. Weight quantization
        if requested_weight_quantization and requested_weight_quantization not in ("auto", "none"):
            weight_quant = requested_weight_quantization
        elif spec.pre_quantized in ("awq", "gptq", "fp8", "bitsandbytes"):
            weight_quant = spec.pre_quantized
            reasons.append(f"Detected pre-quantized '{weight_quant}' model weights.")
        else:
            weight_quant = "none"

        precision = _precision_for_quant(weight_quant)
        single_gpu_free_mb = topo.gpus[0].free_memory_mb if topo.gpus else hw.effective_free_memory_mb
        single_gpu_total_mb = topo.gpus[0].total_memory_mb if topo.gpus else hw.effective_memory_mb

        # Estimate raw weight footprint on 1 GPU to decide whether multi-GPU TP helps
        bpp = 0.5 if precision == "int4" else 1.0 if precision == "int8" else 2.0
        raw_weights_mb = (
            spec.disk_weights_mb
            if spec.disk_weights_mb is not None
            else (spec.param_count_billions * 1e9 * bpp) / (1024 * 1024)
        )

        # 2. Automatic Tensor Parallelism (unleash multi-GPU power automatically!)
        if requested_tp is not None:
            tp = max(1, requested_tp)
        elif auto_tune and rec_tp > 1:
            # Shard across GPUs if weights exceed 60% of 1 GPU OR model >= 12B on multi-GPU rig
            if raw_weights_mb > single_gpu_free_mb * 0.60 or spec.param_count_billions >= 12.0:
                tp = rec_tp
                reasons.append(
                    f"Auto-scaling tensor_parallel_size={tp} across {topo.gpu_count} homogeneous GPUs "
                    f"({'NVLink' if topo.has_nvlink else 'same NUMA'})."
                )
            else:
                tp = 1
                reasons.append(
                    f"Model (~{raw_weights_mb / 1024:.1f} GiB) fits comfortably on 1 GPU; "
                    "keeping tensor_parallel_size=1 to avoid cross-GPU communication overhead."
                )
        else:
            tp = 1

        # 3. Dynamic GPU memory utilization from live free VRAM
        tier = hw.tier
        max_util_by_tier = {
            HardwareTier.ULTRA: 0.92,
            HardwareTier.HIGH: 0.90,
            HardwareTier.MEDIUM: 0.88,
            HardwareTier.CONSTRAINED: 0.82,
            HardwareTier.EDGE: 0.75,
        }
        if requested_gpu_util is not None:
            gpu_util = requested_gpu_util
        elif auto_tune and topo.gpu_count > 0:
            gpu_util = recommend_gpu_memory_utilization(
                topo,
                tensor_parallel_size=tp,
                requested_max=max_util_by_tier[tier],
            )
            reasons.append(
                f"Auto-tuned gpu_memory_utilization={gpu_util:.2f} from live free VRAM "
                f"({single_gpu_free_mb / 1024:.1f}/{single_gpu_total_mb / 1024:.1f} GiB free)."
            )
        else:
            gpu_util = 0.85

        # 4. Eager mode vs CUDA graphs + Prefix caching + Chunked prefill
        if requested_enforce_eager is not None:
            enforce_eager = requested_enforce_eager
        elif auto_tune:
            enforce_eager = tier in (HardwareTier.EDGE, HardwareTier.CONSTRAINED)
            if enforce_eager:
                reasons.append(
                    "Enabled enforce_eager=True on constrained VRAM tier to save ~1-2 GiB CUDA graph memory."
                )
            else:
                reasons.append(
                    f"Enabled CUDA graphs (enforce_eager=False) on {tier.value} tier for peak decode speed."
                )
        else:
            enforce_eager = False

        enable_prefix_caching: bool | None = (
            tier in (HardwareTier.MEDIUM, HardwareTier.HIGH, HardwareTier.ULTRA)
            if auto_tune
            else None
        )
        enable_chunked_prefill: bool | None = True if auto_tune else None

        # 5. Concurrency (max_num_seqs) scaling from weak -> powerhouse
        seqs_by_tier = {
            HardwareTier.ULTRA: 64,
            HardwareTier.HIGH: 32,
            HardwareTier.MEDIUM: 8,
            HardwareTier.CONSTRAINED: 2 if single_gpu_free_mb >= 6 * 1024 else 1,
            HardwareTier.EDGE: 1,
        }
        max_num_seqs = requested_max_num_seqs if requested_max_num_seqs is not None else seqs_by_tier[tier]

        # 6. KV-cache dtype (auto-upgrade to fp8 on Ada/Hopper/Blackwell CC >= 8.9 under tight VRAM)
        kv_dtype = requested_kv_cache_dtype or "auto"
        per_gpu_vram_mb = max(1024.0, single_gpu_total_mb)
        usable_per_gpu_mb = per_gpu_vram_mb * gpu_util

        est_probe = estimate_vram(
            param_count_billions=spec.param_count_billions,
            precision=precision,
            max_model_len=min(spec.native_max_model_len, 8192),
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            tensor_parallel_size=tp,
            available_vram_mb=per_gpu_vram_mb,
            gpu_memory_utilization=gpu_util,
            max_num_seqs=max_num_seqs,
            kv_cache_dtype=kv_dtype,
        )

        if (
            auto_tune
            and requested_kv_cache_dtype is None
            and not hw.is_rocm
            and hw.min_compute_capability >= (8, 9)
            and est_probe.safe_max_model_len < 8192
        ):
            kv_dtype = "fp8"
            reasons.append(
                f"Auto-selected kv_cache_dtype='fp8' on CUDA CC "
                f"{hw.min_compute_capability[0]}.{hw.min_compute_capability[1]} to double KV-cache capacity."
            )
            est_probe = estimate_vram(
                param_count_billions=spec.param_count_billions,
                precision=precision,
                max_model_len=min(spec.native_max_model_len, 8192),
                num_layers=spec.num_layers,
                num_kv_heads=spec.num_kv_heads,
                head_dim=spec.head_dim,
                tensor_parallel_size=tp,
                available_vram_mb=per_gpu_vram_mb,
                gpu_memory_utilization=gpu_util,
                max_num_seqs=max_num_seqs,
                kv_cache_dtype=kv_dtype,
            )

        # 7. Automatic CPU weight offloading on constrained GPUs when weights exceed VRAM
        cpu_offload_gb = requested_cpu_offload_gb if requested_cpu_offload_gb is not None else 0.0
        weights_per_gpu_mb = raw_weights_mb / tp
        if (
            auto_tune
            and requested_cpu_offload_gb is None
            and weights_per_gpu_mb > usable_per_gpu_mb * 0.80
        ):
            shortfall_mb = (weights_per_gpu_mb * 1.15) - (usable_per_gpu_mb * 0.72)
            # Keep at least 3 GiB host RAM free for OS & Python process
            safe_host_ram_gb = max(0.0, (hw.cpu.available_ram_mb - 3072.0) / 1024.0)
            desired_offload_gb = math.ceil(max(0.0, shortfall_mb) / 1024.0)
            if desired_offload_gb > 0 and safe_host_ram_gb >= 1.0:
                cpu_offload_gb = float(min(desired_offload_gb, int(safe_host_ram_gb)))
                enforce_eager = True
                max_num_seqs = min(max_num_seqs, 2)
                reasons.append(
                    f"Model weights (~{weights_per_gpu_mb / 1024:.1f} GiB/GPU) exceed comfortable VRAM; "
                    f"auto-enabling cpu_offload_gb={cpu_offload_gb:.0f} GiB to host RAM."
                )

        # 8. Dynamic max_model_len sized to hardware tier + remaining KV budget
        max_len_ceiling_by_tier = {
            HardwareTier.ULTRA: 32768,
            HardwareTier.HIGH: 16384,
            HardwareTier.MEDIUM: 8192,
            HardwareTier.CONSTRAINED: 4096,
            HardwareTier.EDGE: 2048,
        }
        if requested_max_model_len is not None:
            max_model_len = requested_max_model_len
        else:
            effective_vram_for_kv = per_gpu_vram_mb + (cpu_offload_gb * 1024.0)
            est_for_ctx = estimate_vram(
                param_count_billions=spec.param_count_billions,
                precision=precision,
                max_model_len=min(spec.native_max_model_len, max_len_ceiling_by_tier[tier]),
                num_layers=spec.num_layers,
                num_kv_heads=spec.num_kv_heads,
                head_dim=spec.head_dim,
                tensor_parallel_size=tp,
                available_vram_mb=effective_vram_for_kv,
                gpu_memory_utilization=gpu_util,
                max_num_seqs=max_num_seqs,
                kv_cache_dtype=kv_dtype,
            )
            ceiling = min(spec.native_max_model_len, max_len_ceiling_by_tier[tier])
            max_model_len = _round_context_len(est_for_ctx.safe_max_model_len, floor=1024, ceiling=ceiling)
            reasons.append(
                f"Auto-sized max_model_len={max_model_len}, max_num_seqs={max_num_seqs} for {tier.value} tier."
            )

        final_est = estimate_vram(
            param_count_billions=spec.param_count_billions,
            precision=precision,
            max_model_len=max_model_len,
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            tensor_parallel_size=tp,
            available_vram_mb=per_gpu_vram_mb + (cpu_offload_gb * 1024.0),
            gpu_memory_utilization=gpu_util,
            max_num_seqs=max_num_seqs,
            kv_cache_dtype=kv_dtype,
        )

        # Tune batched tokens on constrained GPUs to cap prefill scratchpad memory
        batched_tokens: int | None = None
        if auto_tune and tier in (HardwareTier.CONSTRAINED, HardwareTier.EDGE):
            batched_tokens = min(max_model_len, 2048)

        return ExecutionPlan(
            backend=BackendType.VLLM,
            device=hw.accelerator_kind if hw.has_discrete_gpu else "cuda",
            hardware_tier=tier,
            tensor_parallel_size=tp,
            pipeline_parallel_size=requested_pp,
            gpu_memory_utilization=gpu_util,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=batched_tokens,
            dtype=requested_dtype or "auto",
            weight_quantization=weight_quant,
            kv_cache_dtype=kv_dtype,
            enforce_eager=enforce_eager,
            enable_prefix_caching=enable_prefix_caching,
            enable_chunked_prefill=enable_chunked_prefill,
            cpu_offload_gb=cpu_offload_gb,
            cpu_threads=hw.cpu.recommended_threads,
            low_cpu_mem_usage=True,
            estimated_memory_mb=final_est.total_mb,
            available_memory_mb=per_gpu_vram_mb * gpu_util + (cpu_offload_gb * 1024.0),
            fits_comfortably=final_est.fits_in_vram,
            backend_installed=installed,
            install_hint=install_hint,
            reasons=tuple(reasons),
        )

    def _plan_mlx(
        self,
        *,
        hw: HardwareProfile,
        spec: ModelSpec,
        reasons: list[str],
        installed: bool,
        install_hint: str,
        requested_max_model_len: int | None,
        requested_max_num_seqs: int | None,
        requested_weight_quantization: str | None,
        auto_tune: bool,
    ) -> ExecutionPlan:
        tier = hw.tier
        budget_mb = max(2048.0, hw.apple_silicon.gpu_budget_mb or hw.effective_free_memory_mb)
        weight_quant = (
            requested_weight_quantization
            if requested_weight_quantization and requested_weight_quantization != "auto"
            else (spec.pre_quantized or "none")
        )
        precision = _precision_for_quant(weight_quant)

        seqs_by_tier = {
            HardwareTier.ULTRA: 8,
            HardwareTier.HIGH: 4,
            HardwareTier.MEDIUM: 2,
            HardwareTier.CONSTRAINED: 1,
            HardwareTier.EDGE: 1,
        }
        max_num_seqs = requested_max_num_seqs if requested_max_num_seqs is not None else seqs_by_tier[tier]
        ctx_ceiling_by_tier = {
            HardwareTier.ULTRA: 32768,
            HardwareTier.HIGH: 16384,
            HardwareTier.MEDIUM: 8192,
            HardwareTier.CONSTRAINED: 4096,
            HardwareTier.EDGE: 2048,
        }

        est = estimate_vram(
            param_count_billions=spec.param_count_billions,
            precision=precision,
            max_model_len=min(spec.native_max_model_len, ctx_ceiling_by_tier[tier]),
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            available_vram_mb=budget_mb,
            gpu_memory_utilization=0.90,
            max_num_seqs=max_num_seqs,
            kv_cache_dtype="auto",
        )
        max_model_len = (
            requested_max_model_len
            if requested_max_model_len is not None
            else _round_context_len(
                est.safe_max_model_len,
                floor=1024,
                ceiling=min(spec.native_max_model_len, ctx_ceiling_by_tier[tier]),
            )
        )
        reasons.append(
            f"Auto-sized MLX unified-memory budget ({budget_mb / 1024:.1f} GiB): "
            f"max_model_len={max_model_len}, max_num_seqs={max_num_seqs}."
        )
        if not est.fits_in_vram:
            reasons.append(
                f"Model (~{est.total_mb / 1024:.1f} GiB) is tight for Metal budget ({budget_mb / 1024:.1f} GiB); "
                "consider a 4-bit MLX Hugging Face checkpoint for fastest speed."
            )

        return ExecutionPlan(
            backend=BackendType.MLX,
            device="mps",
            hardware_tier=tier,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            gpu_memory_utilization=0.75,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            dtype="float16",
            weight_quantization=weight_quant,
            kv_cache_dtype="auto",
            enforce_eager=False,
            cpu_threads=hw.cpu.recommended_threads,
            low_cpu_mem_usage=True,
            estimated_memory_mb=est.total_mb,
            available_memory_mb=budget_mb,
            fits_comfortably=est.fits_in_vram,
            backend_installed=installed,
            install_hint=install_hint,
            reasons=tuple(reasons),
        )

    def _plan_transformers(
        self,
        *,
        hw: HardwareProfile,
        spec: ModelSpec,
        reasons: list[str],
        installed: bool,
        install_hint: str,
        requested_device: str,
        requested_max_model_len: int | None,
        requested_max_num_seqs: int | None,
        requested_weight_quantization: str | None,
        requested_dtype: str | None,
        requested_cpu_threads: int | None,
        auto_tune: bool,
    ) -> ExecutionPlan:
        # Resolve concrete PyTorch device
        if requested_device != "auto":
            device = requested_device
        elif hw.has_cuda:
            device = "cuda"
        elif hw.has_rocm:
            device = "cuda"  # PyTorch exposes ROCm via torch.cuda API
        elif hw.has_apple_gpu:
            device = "mps"
        else:
            device = "cpu"

        # Choose precision & quantization automatically for weak/mid devices
        if requested_dtype and requested_dtype != "auto":
            dtype = requested_dtype
        elif device == "cuda":
            dtype = "bfloat16" if hw.min_compute_capability >= (8, 0) else "float16"
        elif device == "mps":
            dtype = "float16"
        else:
            dtype = "bfloat16" if hw.cpu.supports_bf16 else "float32"

        if device == "cuda":
            avail_mb = max(1024.0, hw.effective_free_memory_mb)
        elif device == "mps":
            avail_mb = max(2048.0, hw.apple_silicon.gpu_budget_mb or hw.effective_free_memory_mb)
        else:
            # Leave ~1.5 GiB headroom for OS on CPU-only weak devices
            avail_mb = max(1024.0, hw.cpu.available_ram_mb - 1536.0)

        # Auto-enable 4-bit/8-bit quantization on CUDA when weights won't fit in FP16 and bitsandbytes is installed
        weight_quant = (
            requested_weight_quantization
            if requested_weight_quantization and requested_weight_quantization != "auto"
            else (spec.pre_quantized or "none")
        )
        raw_fp16_mb = (spec.param_count_billions * 1e9 * 2.0) / (1024 * 1024)
        if (
            auto_tune
            and device == "cuda"
            and weight_quant == "none"
            and hw.installed_backends.bitsandbytes
            and raw_fp16_mb > avail_mb * 0.72
        ):
            weight_quant = "int4"
            reasons.append(
                f"Auto-enabled 4-bit bitsandbytes quantization so ~{spec.param_count_billions:.1f}B model "
                f"fits in {avail_mb / 1024:.1f} GiB GPU VRAM."
            )

        precision = _precision_for_quant(weight_quant, default_dtype=dtype)
        cpu_threads = requested_cpu_threads or hw.cpu.recommended_threads
        max_num_seqs = requested_max_num_seqs if requested_max_num_seqs is not None else 1

        ctx_ceiling = (
            8192
            if (device == "cuda" and avail_mb >= 12 * 1024)
            else 4096
            if (device in ("cuda", "mps") and avail_mb >= 6 * 1024)
            else 2048
            if avail_mb >= 6 * 1024
            else 1024
        )
        est = estimate_vram(
            param_count_billions=spec.param_count_billions,
            precision=precision,
            max_model_len=min(spec.native_max_model_len, ctx_ceiling),
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            available_vram_mb=avail_mb,
            gpu_memory_utilization=0.85,
            max_num_seqs=max_num_seqs,
            kv_cache_dtype="auto",
        )
        max_model_len = (
            requested_max_model_len
            if requested_max_model_len is not None
            else _round_context_len(
                est.safe_max_model_len,
                floor=512 if hw.tier == HardwareTier.EDGE else 1024,
                ceiling=min(spec.native_max_model_len, ctx_ceiling),
            )
        )

        if device == "cpu":
            reasons.append(
                f"CPU-adaptive mode: dtype={dtype}, threads={cpu_threads}/{hw.cpu.physical_cores} physical cores, "
                f"max_model_len={max_model_len}, low_cpu_mem_usage=True."
            )
        else:
            reasons.append(
                f"Adaptive PyTorch '{device}' mode: dtype={dtype}, quant={weight_quant}, "
                f"max_model_len={max_model_len}, low_cpu_mem_usage=True."
            )

        if not est.fits_in_vram:
            reasons.append(
                f"Estimated footprint (~{est.total_mb / 1024:.1f} GiB) exceeds free {device.upper()} memory "
                f"({avail_mb / 1024:.1f} GiB); accelerate/disk offload or a smaller model (e.g. 0.5B-3B) is recommended."
            )

        return ExecutionPlan(
            backend=BackendType.TRANSFORMERS,
            device=device,
            hardware_tier=hw.tier,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            gpu_memory_utilization=0.80,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            dtype=dtype,
            weight_quantization=weight_quant,
            kv_cache_dtype="auto",
            enforce_eager=True,
            cpu_threads=cpu_threads,
            low_cpu_mem_usage=True,
            estimated_memory_mb=est.total_mb,
            available_memory_mb=avail_mb,
            fits_comfortably=est.fits_in_vram,
            backend_installed=installed,
            install_hint=install_hint,
            reasons=tuple(reasons),
        )

    def _build_vllm_fallbacks(
        self,
        primary: ExecutionPlan,
        hw: HardwareProfile,
        spec: ModelSpec,
    ) -> tuple[ExecutionPlan, ...]:
        """Build an ordered OOM recovery cascade for vLLM loads."""
        fallbacks: list[ExecutionPlan] = []

        # Step 1: Lower VRAM pressure inside vLLM (eager mode, smaller context, single seq, tighter util)
        reduced_len = max(512, primary.max_model_len // 2)
        reduced_util = max(0.50, round(primary.gpu_memory_utilization - 0.06, 2))
        if (
            not primary.enforce_eager
            or reduced_len < primary.max_model_len
            or primary.max_num_seqs > 1
            or reduced_util < primary.gpu_memory_utilization
        ):
            fallbacks.append(
                ExecutionPlan(
                    backend=BackendType.VLLM,
                    device=primary.device,
                    hardware_tier=primary.hardware_tier,
                    tensor_parallel_size=primary.tensor_parallel_size,
                    pipeline_parallel_size=primary.pipeline_parallel_size,
                    gpu_memory_utilization=reduced_util,
                    max_model_len=reduced_len,
                    max_num_seqs=1,
                    max_num_batched_tokens=min(reduced_len, 1024),
                    dtype=primary.dtype,
                    weight_quantization=primary.weight_quantization,
                    kv_cache_dtype=primary.kv_cache_dtype,
                    enforce_eager=True,
                    enable_prefix_caching=False,
                    enable_chunked_prefill=True,
                    cpu_offload_gb=primary.cpu_offload_gb,
                    cpu_threads=primary.cpu_threads,
                    low_cpu_mem_usage=True,
                    estimated_memory_mb=primary.estimated_memory_mb * 0.75,
                    available_memory_mb=primary.available_memory_mb,
                    fits_comfortably=True,
                    backend_installed=primary.backend_installed,
                    reasons=(
                        "OOM fallback #1: vLLM eager mode, reduced context "
                        f"({reduced_len}), max_num_seqs=1, gpu_util={reduced_util:.2f}.",
                    ),
                )
            )

        # Step 2: Offload model weights into available host RAM via vLLM cpu_offload_gb
        safe_host_gb = max(0.0, (hw.cpu.available_ram_mb - 3072.0) / 1024.0)
        next_offload = max(primary.cpu_offload_gb + 2.0, 4.0)
        if safe_host_gb >= 2.0 and next_offload <= safe_host_gb:
            fallbacks.append(
                ExecutionPlan(
                    backend=BackendType.VLLM,
                    device=primary.device,
                    hardware_tier=primary.hardware_tier,
                    tensor_parallel_size=primary.tensor_parallel_size,
                    pipeline_parallel_size=primary.pipeline_parallel_size,
                    gpu_memory_utilization=max(0.50, round(primary.gpu_memory_utilization - 0.10, 2)),
                    max_model_len=max(1024, min(reduced_len, 2048)),
                    max_num_seqs=1,
                    max_num_batched_tokens=1024,
                    dtype=primary.dtype,
                    weight_quantization=primary.weight_quantization,
                    kv_cache_dtype=primary.kv_cache_dtype,
                    enforce_eager=True,
                    enable_prefix_caching=False,
                    enable_chunked_prefill=True,
                    cpu_offload_gb=float(int(next_offload)),
                    cpu_threads=primary.cpu_threads,
                    low_cpu_mem_usage=True,
                    estimated_memory_mb=primary.estimated_memory_mb * 0.6,
                    available_memory_mb=primary.available_memory_mb + next_offload * 1024.0,
                    fits_comfortably=True,
                    backend_installed=primary.backend_installed,
                    reasons=(
                        f"OOM fallback #2: vLLM with cpu_offload_gb={int(next_offload)} GiB "
                        "and eager mode.",
                    ),
                )
            )

        # Step 3: Cross-backend fallback to Transformers (4-bit CUDA/hybrid or CPU) if installed
        if hw.installed_backends.transformers and hw.installed_backends.torch:
            tf_plan = self._plan_transformers(
                hw=hw,
                spec=spec,
                reasons=["OOM fallback #3: switching to adaptive 'transformers' hybrid/CPU backend."],
                installed=True,
                install_hint="",
                requested_device="cpu" if not hw.installed_backends.bitsandbytes else "auto",
                requested_max_model_len=max(1024, min(primary.max_model_len, 2048)),
                requested_max_num_seqs=1,
                requested_weight_quantization="int4" if hw.installed_backends.bitsandbytes else None,
                requested_dtype=None,
                requested_cpu_threads=hw.cpu.recommended_threads,
                auto_tune=True,
            )
            fallbacks.append(tf_plan)

        return tuple(fallbacks)

    def _build_mlx_fallbacks(
        self,
        primary: ExecutionPlan,
        hw: HardwareProfile,
        spec: ModelSpec,
    ) -> tuple[ExecutionPlan, ...]:
        fallbacks: list[ExecutionPlan] = []
        if primary.max_model_len > 1024:
            fallbacks.append(
                ExecutionPlan(
                    backend=BackendType.MLX,
                    device="mps",
                    hardware_tier=primary.hardware_tier,
                    max_model_len=max(1024, primary.max_model_len // 2),
                    max_num_seqs=1,
                    dtype=primary.dtype,
                    weight_quantization=primary.weight_quantization,
                    cpu_threads=primary.cpu_threads,
                    low_cpu_mem_usage=True,
                    estimated_memory_mb=primary.estimated_memory_mb * 0.75,
                    available_memory_mb=primary.available_memory_mb,
                    fits_comfortably=True,
                    backend_installed=primary.backend_installed,
                    reasons=("Memory fallback #1: MLX with halved context and max_num_seqs=1.",),
                )
            )
        if hw.installed_backends.transformers and hw.installed_backends.torch:
            fallbacks.append(
                self._plan_transformers(
                    hw=hw,
                    spec=spec,
                    reasons=["Memory fallback #2: switching from MLX to portable 'transformers' CPU mode."],
                    installed=True,
                    install_hint="",
                    requested_device="cpu",
                    requested_max_model_len=min(primary.max_model_len, 2048),
                    requested_max_num_seqs=1,
                    requested_weight_quantization=None,
                    requested_dtype=None,
                    requested_cpu_threads=hw.cpu.recommended_threads,
                    auto_tune=True,
                )
            )
        return tuple(fallbacks)

    def _build_transformers_fallbacks(
        self,
        primary: ExecutionPlan,
        hw: HardwareProfile,
        spec: ModelSpec,
    ) -> tuple[ExecutionPlan, ...]:
        fallbacks: list[ExecutionPlan] = []
        if primary.device != "cpu":
            fallbacks.append(
                self._plan_transformers(
                    hw=hw,
                    spec=spec,
                    reasons=[
                        f"OOM fallback: falling back from '{primary.device}' to CPU execution."
                    ],
                    installed=primary.backend_installed,
                    install_hint=primary.install_hint,
                    requested_device="cpu",
                    requested_max_model_len=max(512, min(primary.max_model_len, 2048)),
                    requested_max_num_seqs=1,
                    requested_weight_quantization=None,
                    requested_dtype=None,
                    requested_cpu_threads=hw.cpu.recommended_threads,
                    auto_tune=True,
                )
            )
        elif primary.max_model_len > 512:
            fallbacks.append(
                ExecutionPlan(
                    backend=BackendType.TRANSFORMERS,
                    device="cpu",
                    hardware_tier=primary.hardware_tier,
                    max_model_len=max(512, primary.max_model_len // 2),
                    max_num_seqs=1,
                    dtype=primary.dtype,
                    weight_quantization=primary.weight_quantization,
                    enforce_eager=True,
                    cpu_threads=max(1, primary.cpu_threads // 2),
                    low_cpu_mem_usage=True,
                    estimated_memory_mb=primary.estimated_memory_mb * 0.85,
                    available_memory_mb=primary.available_memory_mb,
                    fits_comfortably=True,
                    backend_installed=primary.backend_installed,
                    reasons=("Memory fallback: CPU with halved context and reduced threads.",),
                )
            )
        return tuple(fallbacks)
