"""Hardware-adaptive backend factory for ForgeAI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forgeai.core.backends.base import BaseBackend
from forgeai.core.config import BackendType, DevToolSettings, reject_gguf

if TYPE_CHECKING:
    from forgeai.utils.hardware import HardwareProfile


def resolve_backend_type(
    settings: DevToolSettings,
    *,
    hardware: HardwareProfile | None = None,
) -> BackendType:
    """Resolve ``BackendType.AUTO`` to a concrete backend using the hardware planner."""
    requested = settings.backend or BackendType.AUTO
    if requested != BackendType.AUTO:
        return requested

    from forgeai.core.planner import AutoRuntimePlanner

    planner = AutoRuntimePlanner(hardware=hardware)
    plan = planner.plan(
        settings.model_path or settings.model_name or "model",
        requested_backend=BackendType.AUTO,
        requested_device=settings.device,
        auto_tune=settings.auto_tune,
    )
    return plan.backend


def create_backend(
    settings: DevToolSettings,
    streaming: bool = False,
    quiet_startup: bool = False,
    *,
    hardware: HardwareProfile | None = None,
) -> BaseBackend:
    """Create and return the optimal inference backend for ``settings`` and host hardware."""
    reject_gguf(settings.model_path or settings.model_name)

    resolved = resolve_backend_type(settings, hardware=hardware)

    if resolved == BackendType.MLX:
        from forgeai.core.backends.mlx_backend import MLXBackend

        return MLXBackend(settings, streaming=streaming, quiet_startup=quiet_startup)

    if resolved == BackendType.TRANSFORMERS:
        from forgeai.core.backends.transformers_backend import TransformersBackend

        return TransformersBackend(settings, streaming=streaming, quiet_startup=quiet_startup)

    from forgeai.core.backends.vllm_backend import VLLMBackend

    return VLLMBackend(settings, streaming=streaming, quiet_startup=quiet_startup)
