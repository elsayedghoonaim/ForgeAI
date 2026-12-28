"""Configuration management for the ForgeAI hardware-adaptive runtime."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings


class BackendType(str, Enum):
    """Supported inference backend identifiers."""

    AUTO = "auto"
    VLLM = "vllm"
    MLX = "mlx"
    TRANSFORMERS = "transformers"


class QuantizationType(str, Enum):
    """Known weight quantization identifiers."""

    NONE = "none"
    AWQ = "awq"
    GPTQ = "gptq"
    FP8 = "fp8"
    BITSANDBYTES = "bitsandbytes"
    INT8 = "int8"
    INT4 = "int4"
    AUTO = "auto"


# Single source of truth for KV-cache dtypes accepted by runtime config, manifests
# and saved profiles. ``turboquant_3bit_nc`` is a POC-only profile and is rejected.
RUNTIME_KV_CACHE_DTYPES: tuple[str, ...] = ("auto", "fp8", "turboquant_k8v4", "turboquant_4bit_nc")
POC_ONLY_KV_CACHE_DTYPES: frozenset[str] = frozenset({"turboquant_3bit_nc"})

SUPPORTED_BACKEND_NAMES: frozenset[str] = frozenset({e.value for e in BackendType})
LEGACY_LLAMACPP_BACKEND_NAMES: frozenset[str] = frozenset(
    {"llama_cpp", "llamacpp", "llama-cpp", "llama.cpp", "gguf"}
)
VALID_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "rocm", "mps", "cpu"})


def normalize_kv_cache_dtype(value: Any) -> str:
    """Normalize and validate a runtime KV-cache dtype (raises ValueError if unsupported)."""
    val = value.lower().strip() if isinstance(value, str) else ""
    if val in POC_ONLY_KV_CACHE_DTYPES:
        raise ValueError(
            f"{val} is an aggressive POC-only profile and is not accepted in normal runtime config."
        )
    if val not in RUNTIME_KV_CACHE_DTYPES:
        raise ValueError(
            f"Invalid kv_cache_dtype '{value}'. Must be one of {sorted(RUNTIME_KV_CACHE_DTYPES)}."
        )
    return val


def is_gguf_reference(model: str | None) -> bool:
    """Return True if a model path/name/tag refers to a GGUF file."""
    return bool(model) and ".gguf" in str(model).lower()


def reject_gguf(model: str | None) -> None:
    """Raise ValueError with an actionable message if ``model`` refers to GGUF."""
    if is_gguf_reference(model):
        raise ValueError(
            f"ERROR: GGUF model format is unsupported in ForgeAI v2.0+ (model: {str(model).strip()!r}). "
            "llama.cpp has been removed in favor of safetensors-native backends (vLLM, MLX, Transformers). "
            "Remediation: Specify a Hugging Face repo ID or local safetensors directory."
        )


class KVCacheSettings(BaseSettings):
    """vLLM KV-cache quantization configuration settings."""

    dtype: str = Field(default="auto", description="KV cache quantization format")

    @field_validator("dtype", mode="before")
    @classmethod
    def validate_dtype(cls, value: str) -> str:
        return normalize_kv_cache_dtype(value)


class DevToolSettings(BaseSettings):
    """
    Central configuration for ForgeAI runtime and server.

    All settings can be overridden via environment variables prefixed with
    ``forgeai_``.
    """

    model_config = {"env_prefix": "forgeai_", "case_sensitive": False}

    # --- Model ---
    model_name: str = Field(default="", description="Model name or HuggingFace repo ID")
    model_path: str | None = Field(default=None, description="Local path to model weights")
    tokenizer: str | None = Field(default=None, description="Custom tokenizer model or directory path")
    revision: str | None = Field(default=None, description="Hugging Face model revision or commit hash")
    max_model_len: int | None = Field(default=None, ge=1, description="Maximum context length")
    trust_remote_code: bool = Field(default=False, description="Allow remote code execution")

    # --- Backend & Hardware Adaptation ---
    backend: BackendType = Field(
        default=BackendType.AUTO,
        description="Inference backend (auto, vllm, mlx, transformers)",
    )
    auto_tune: bool = Field(
        default=True,
        description="Automatically adapt backend, memory budget, parallelism, and OOM fallbacks to hardware",
    )
    device: str = Field(
        default="auto",
        description="Compute device preference (auto, cuda, rocm, mps, cpu)",
    )
    quantization: QuantizationType = Field(
        default=QuantizationType.AUTO,
        description="Quantization format",
    )

    # --- GPU / CPU / Parallelism ---
    tensor_parallel_size: int = Field(default=1, ge=1, description="Tensor parallel GPUs")
    pipeline_parallel_size: int = Field(default=1, ge=1, description="Pipeline parallel GPUs")
    dtype: str = Field(default="auto", description="Model weights data type")
    gpu_memory_utilization: float = Field(
        default=0.85,
        ge=0.1,
        le=1.0,
        description="Target GPU memory utilization",
    )
    enforce_eager: bool = Field(
        default=False,
        description="Favor eager execution over compile-heavy startup",
    )
    max_num_batched_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Maximum tokens scheduled in a single batch",
    )
    max_num_seqs: int = Field(default=4, ge=1, description="Max concurrent sequences")
    cpu_offload_gb: float = Field(
        default=0.0,
        ge=0.0,
        description="GiB of model weights per GPU to offload to host RAM (vLLM)",
    )
    enable_prefix_caching: bool | None = Field(
        default=None,
        description="Enable automatic prefix caching when supported (vLLM)",
    )
    enable_chunked_prefill: bool | None = Field(
        default=None,
        description="Enable chunked prefill to bound peak prefill memory (vLLM)",
    )
    cpu_threads: int | None = Field(
        default=None,
        ge=1,
        description="CPU inference thread count (portable/CPU backend)",
    )

    # --- Shared Engine Lifecycle & Admission ---
    max_loaded_models: int = Field(default=1, ge=1, description="Max loaded engines in memory")
    load_concurrency: int = Field(default=1, ge=1, description="Model load concurrency limit")
    request_queue_depth: int = Field(default=32, ge=1, description="Max queued load requests")
    default_keep_alive: str = Field(default="5m", description="Default engine keep_alive TTL")
    kv_cache_dtype: str = Field(default="auto", description="KV cache quantization format")

    # --- Server ---
    host: str = Field(default="127.0.0.1", description="API server host")
    port: int = Field(default=8000, ge=1, le=65535, description="API server port")
    request_id_header: str = Field(default="X-Request-ID", description="Request ID header name")
    log_json: bool = Field(default=False, description="Emit JSON logs instead of Rich logs")

    # --- Paths ---
    cache_dir: str = Field(
        default_factory=lambda: os.path.join(
            os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
            "hub",
        ),
        description="Model cache directory",
    )
    profiles_dir: str = Field(
        default_factory=lambda: os.path.join(
            os.path.expanduser("~"),
            ".forgeai",
            "profiles",
        ),
        description="Deployment profiles directory",
    )
    audit_log_dir: str = Field(
        default_factory=lambda: os.path.join(
            os.path.expanduser("~"),
            ".forgeai",
            "audit",
        ),
        description="Audit log directory",
    )

    # --- Telemetry ---
    telemetry_enabled: bool = Field(default=False, description="Enable opt-in telemetry")

    # --- Security ---
    enforce_version_check: bool = Field(default=True, description="Block vulnerable engine versions")
    enable_safety_scan: bool = Field(default=True, description="Run a post-download safety scan")
    audit_logging_enabled: bool = Field(default=True, description="Enable audit logging")
    rate_limit_enabled: bool = Field(default=True, description="Enable in-memory rate limiting")
    rate_limit_requests: int = Field(
        default=120,
        ge=1,
        description="Allowed requests per rate-limit window",
    )
    rate_limit_window_seconds: int = Field(
        default=60,
        ge=1,
        description="Rate-limit window length in seconds",
    )

    # --- Auth ---
    auth_enabled: bool = Field(default=False, description="Enable API authentication")
    auth_secret_key: str = Field(
        default="",
        description="JWT signing secret (>= 32 bytes, required when auth is enabled)",
    )
    auth_algorithm: str = Field(default="HS256", description="JWT algorithm")
    auth_token_expire_minutes: int = Field(default=60, description="Token expiration in minutes")
    bootstrap_api_key: str | None = Field(
        default=None,
        description="Bootstrap API key to register on startup",
    )
    bootstrap_api_key_name: str = Field(default="bootstrap", description="Bootstrap API key label")
    bootstrap_api_key_role: str = Field(default="admin", description="Bootstrap API key role")

    docs_enabled: bool | None = Field(
        default=None,
        description="Serve /docs, /redoc and /openapi.json (default: only when auth is disabled)",
    )
    cors_allow_origins: list[str] = Field(
        default_factory=list,
        description="Allowed CORS origins (empty disables CORS)",
    )

    @field_validator("auth_algorithm")
    @classmethod
    def validate_auth_algorithm_field(cls, value: str) -> str:
        from forgeai.security.auth import validate_auth_algorithm

        return validate_auth_algorithm(value)

    @field_validator("model_name", mode="before")
    @classmethod
    def strip_model_name(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value

    @field_validator("request_id_header", mode="before")
    @classmethod
    def normalize_request_id_header(cls, value: str) -> str:
        header = value.strip() if isinstance(value, str) else value
        return header or "X-Request-ID"

    @field_validator("kv_cache_dtype", mode="before")
    @classmethod
    def validate_kv_cache_dtype(cls, value: str) -> str:
        return normalize_kv_cache_dtype(value)

    @field_validator("device", mode="before")
    @classmethod
    def validate_device(cls, value: Any) -> str:
        val = value.lower().strip() if isinstance(value, str) else "auto"
        if val not in VALID_DEVICES:
            raise ValueError(
                f"Invalid device '{value}'. Must be one of {sorted(VALID_DEVICES)}."
            )
        return val

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_llamacpp_options(cls, values: Any) -> Any:
        """Reject removed llama.cpp options and legacy backend choices with an actionable error."""
        if not isinstance(values, dict):
            return values

        legacy_fields = {"n_gpu_layers", "n_ctx", "n_batch", "chat_format"}
        lowered_keys = {str(k).lower(): k for k in values}
        detected_legacy = [lowered_keys[k] for k in legacy_fields if k in lowered_keys]

        backend_val = values.get("backend")
        backend_str = ""
        if isinstance(backend_val, str):
            backend_str = backend_val.lower().strip()
        elif (backend_enum_val := getattr(backend_val, "value", None)) is not None:
            backend_str = str(backend_enum_val).lower().strip()

        is_legacy_backend = bool(backend_str) and backend_str not in SUPPORTED_BACKEND_NAMES

        quant_val = values.get("quantization")
        quant_str = ""
        if isinstance(quant_val, str):
            quant_str = quant_val.lower().strip()
        elif (quant_enum_val := getattr(quant_val, "value", None)) is not None:
            quant_str = str(quant_enum_val).lower().strip()

        is_legacy_quant = quant_str == "gguf"

        if is_legacy_quant:
            raise ValueError(
                f"ERROR: GGUF model format and quantization variants are unsupported in ForgeAI v2.0+ (quantization={quant_val!r}). "
                "llama.cpp has been removed in favor of safetensors-native backends (vLLM, MLX, Transformers). "
                "Remediation: Specify Hugging Face repo IDs or local safetensors directories."
            )

        if detected_legacy or is_legacy_backend:
            reasons = []
            if is_legacy_backend:
                reasons.append(f"backend={backend_val!r}")
            if detected_legacy:
                reasons.append(f"legacy fields: {sorted(detected_legacy)}")

            raise ValueError(
                f"ERROR: llama.cpp backend and legacy options have been removed in ForgeAI v2.0+ ({', '.join(reasons)}). "
                f"Supported backends are: {', '.join(sorted(SUPPORTED_BACKEND_NAMES))}. "
                "Remediation: Specify Hugging Face repo IDs or local safetensors directories and ForgeAI v2+ settings."
            )
        return values

    @model_validator(mode="after")
    def validate_runtime_scope(self) -> DevToolSettings:
        """Validate backend consistency and concurrency constraints."""
        model_str = (self.model_path or self.model_name).strip()
        reject_gguf(model_str)
        if self.load_concurrency > self.max_loaded_models:
            raise ValueError(
                f"load_concurrency ({self.load_concurrency}) cannot exceed max_loaded_models ({self.max_loaded_models})."
            )
        return self

    def ensure_directories(self) -> None:
        """Create required directories if they don't exist."""

        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.profiles_dir).mkdir(parents=True, exist_ok=True)
        Path(self.audit_log_dir).mkdir(parents=True, exist_ok=True)

    def to_vllm_kwargs(self) -> dict[str, object]:
        """Convert settings to vLLM engine keyword arguments."""

        kwargs: dict[str, object] = {
            "model": self.model_path or self.model_name,
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "dtype": self.dtype,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_num_seqs": self.max_num_seqs,
            "trust_remote_code": self.trust_remote_code,
            "kv_cache_dtype": self.kv_cache_dtype,
        }
        if self.tokenizer:
            kwargs["tokenizer"] = self.tokenizer
        if self.revision:
            kwargs["revision"] = self.revision
        if self.enforce_eager:
            kwargs["enforce_eager"] = True
        if self.cpu_offload_gb > 0:
            kwargs["cpu_offload_gb"] = float(self.cpu_offload_gb)
        if self.enable_prefix_caching is not None:
            kwargs["enable_prefix_caching"] = self.enable_prefix_caching
        if self.enable_chunked_prefill is not None:
            kwargs["enable_chunked_prefill"] = self.enable_chunked_prefill
        if self.max_num_batched_tokens:
            kwargs["max_num_batched_tokens"] = self.max_num_batched_tokens
        if self.max_model_len:
            kwargs["max_model_len"] = self.max_model_len
        if self.quantization not in (
            QuantizationType.AUTO,
            QuantizationType.NONE,
        ):
            if self.quantization in (QuantizationType.INT4, QuantizationType.INT8):
                kwargs["quantization"] = "bitsandbytes"
            else:
                kwargs["quantization"] = self.quantization.value
        return kwargs
