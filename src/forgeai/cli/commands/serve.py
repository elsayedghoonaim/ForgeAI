"""forgeai serve - start the hardware-adaptive Ollama & OpenAI compatible daemon server."""

from __future__ import annotations

import ipaddress
from typing import Any

import typer

from forgeai.cli.runtime import handle_cli_error


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` only binds to the loopback interface."""

    value = host.strip().strip("[]").lower()
    if value == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_loopback


# Backwards-compatible private alias (used by the security regression tests).
_is_loopback_host = is_loopback_host


def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Server host"),
    port: int = typer.Option(11434, "--port", help="Server port"),
    workers: int = typer.Option(1, "--workers", help="Number of UV workers"),
    enable_auth: bool = typer.Option(False, "--auth", help="Enable API authentication"),
    insecure_no_auth: bool = typer.Option(
        False,
        "--insecure-no-auth",
        envvar="FORGEAI_INSECURE_NO_AUTH",
        help="Allow serving on a non-loopback host with authentication disabled (UNSAFE)",
    ),
    log_level: str = typer.Option("info", "--log-level", help="Log level"),
    keep_alive: str = typer.Option("5m", "--keep-alive", help="Default engine keep_alive TTL"),
    max_loaded_models: int = typer.Option(1, "--max-loaded-models", help="Max loaded engines in memory"),
    load_concurrency: int = typer.Option(1, "--load-concurrency", help="Model load concurrency limit"),
    request_queue_depth: int = typer.Option(32, "--request-queue-depth", help="Max queued load requests"),
    backend: str = typer.Option("auto", "--backend", help="Inference backend (auto, vllm, mlx, transformers)"),
    device: str = typer.Option("auto", "--device", help="Target compute device (auto, cuda, rocm, mps, cpu)"),
    auto_tune: bool = typer.Option(
        True,
        "--auto-tune/--no-auto-tune",
        help="Automatically adapt backend, memory, parallelism, and OOM fallbacks to host hardware",
    ),
    gpu_utilization: float | None = typer.Option(None, "--gpu-util", help="Target GPU memory utilization"),
    tensor_parallel: int | None = typer.Option(None, "--tp", help="Tensor parallel GPUs (default: auto)"),
    max_model_len: int | None = typer.Option(None, "--max-model-len", help="Maximum context length (default: auto)"),
    max_num_seqs: int | None = typer.Option(None, "--max-num-seqs", help="Max concurrent sequences (default: auto)"),
    kv_cache_dtype: str | None = typer.Option(None, "--kv-cache-dtype", help="KV cache quantization format (default: auto)"),
    cpu_offload_gb: float = typer.Option(0.0, "--cpu-offload-gb", help="GiB of weights to offload to host RAM (vLLM)"),
    enforce_eager: bool = typer.Option(False, "--enforce-eager", help="Force eager execution over CUDA graphs"),
) -> None:
    """Initialize the ForgeAI API server with automatic hardware adaptation, health checks, and metrics."""

    if workers != 1:
        handle_cli_error("workers must be set to 1. The current runtime keeps one in-process engine per API process.")

    if not (1 <= port <= 65535):
        handle_cli_error(f"Port number {port} out of valid range (1-65535).")

    if max_loaded_models < 1:
        handle_cli_error(f"max_loaded_models must be >= 1, got {max_loaded_models}.")

    if load_concurrency < 1:
        handle_cli_error(f"load_concurrency must be >= 1, got {load_concurrency}.")

    if load_concurrency > max_loaded_models:
        handle_cli_error(
            f"load_concurrency ({load_concurrency}) cannot exceed max_loaded_models ({max_loaded_models})."
        )

    if request_queue_depth < 1:
        handle_cli_error(f"request_queue_depth must be >= 1, got {request_queue_depth}.")

    if gpu_utilization is not None and not (0.1 <= gpu_utilization <= 1.0):
        handle_cli_error(f"gpu_utilization must be between 0.1 and 1.0, got {gpu_utilization}.")

    if tensor_parallel is not None and tensor_parallel < 1:
        handle_cli_error(f"tensor_parallel must be >= 1, got {tensor_parallel}.")

    if max_model_len is not None and max_model_len < 1:
        handle_cli_error(f"max_model_len must be >= 1, got {max_model_len}.")

    if max_num_seqs is not None and max_num_seqs < 1:
        handle_cli_error(f"max_num_seqs must be >= 1, got {max_num_seqs}.")

    if cpu_offload_gb < 0:
        handle_cli_error(f"cpu_offload_gb must be >= 0, got {cpu_offload_gb}.")

    from pydantic import ValidationError
    from rich.console import Console

    from forgeai.api.runtime import SharedRuntimeAdapter
    from forgeai.api.server import create_app
    from forgeai.core.config import DevToolSettings
    from forgeai.core.engine import EngineManager, create_live_admission_estimator
    from forgeai.core.telemetry import track_event
    from forgeai.models.loader import CacheManager
    from forgeai.models.registry import ModelRegistry
    from forgeai.monitoring.logging import setup_logging
    from forgeai.security.auth import AuthManager, Role, validate_auth_secret
    from forgeai.security.compliance.audit_logger import AuditLogger
    from forgeai.security.rate_limit import MemoryRateLimiter
    from forgeai.utils.hardware import detect_hardware

    console = Console()

    try:
        bootstrap_settings = DevToolSettings()
        setup_logging(level=log_level, json_output=bootstrap_settings.log_json)

        auth_requested = enable_auth or bootstrap_settings.auth_enabled
        if not auth_requested and not is_loopback_host(host):
            if not insecure_no_auth:
                handle_cli_error(
                    f"refusing to listen on non-loopback host '{host}' with authentication disabled. "
                    "Enable auth (--auth or FORGEAI_AUTH_ENABLED=true with FORGEAI_AUTH_SECRET_KEY and "
                    "FORGEAI_BOOTSTRAP_API_KEY), bind to 127.0.0.1, or pass --insecure-no-auth "
                    "(env FORGEAI_INSECURE_NO_AUTH=true) to accept the risk."
                )
            console.print(
                f"[bold red]WARNING[/bold red] serving on '{host}' with authentication DISABLED "
                "(--insecure-no-auth). Anyone who can reach this port can pull/delete models."
            )

        settings_kwargs: dict[str, Any] = {
            "host": host,
            "port": port,
            "auth_enabled": auth_requested,
            "default_keep_alive": keep_alive,
            "max_loaded_models": max_loaded_models,
            "load_concurrency": load_concurrency,
            "request_queue_depth": request_queue_depth,
            "backend": backend,
            "device": device,
            "auto_tune": auto_tune,
        }
        if gpu_utilization is not None:
            settings_kwargs["gpu_memory_utilization"] = gpu_utilization
        if tensor_parallel is not None:
            settings_kwargs["tensor_parallel_size"] = tensor_parallel
        if max_model_len is not None:
            settings_kwargs["max_model_len"] = max_model_len
        if max_num_seqs is not None:
            settings_kwargs["max_num_seqs"] = max_num_seqs
        if kv_cache_dtype is not None:
            settings_kwargs["kv_cache_dtype"] = kv_cache_dtype
        if cpu_offload_gb > 0:
            settings_kwargs["cpu_offload_gb"] = cpu_offload_gb
        if enforce_eager:
            settings_kwargs["enforce_eager"] = True

        settings = DevToolSettings(**settings_kwargs)

        auth_manager = None
        if auth_requested:
            try:
                validate_auth_secret(settings.auth_secret_key)
            except ValueError as err:
                handle_cli_error(f"auth is enabled but {err}")
            if not settings.bootstrap_api_key:
                handle_cli_error("auth is enabled but no bootstrap API key is configured. Set FORGEAI_BOOTSTRAP_API_KEY before starting the server.")

            auth_manager = AuthManager(
                secret_key=settings.auth_secret_key,
                algorithm=settings.auth_algorithm,
                token_expire_minutes=settings.auth_token_expire_minutes,
            )
            try:
                bootstrap_role = Role(settings.bootstrap_api_key_role)
            except ValueError as err:
                handle_cli_error(err)
            auth_manager.register_api_key(
                raw_key=settings.bootstrap_api_key,
                name=settings.bootstrap_api_key_name,
                role=bootstrap_role,
            )
    except (ValueError, TypeError, ValidationError) as err:
        handle_cli_error(err)

    hw = detect_hardware(refresh=True)
    engines_str = ", ".join(
        hw.installed_backends.available_inference_backends(
            is_apple_silicon=hw.apple_silicon.is_apple_silicon
        )
    ) or "none installed (install forgeai[gpu] or forgeai[portable])"

    console.print("\n[bold cyan]ForgeAI Server[/bold cyan]")
    console.print(f"  Address:   http://{host}:{port}")
    console.print(f"  Auth:      {'enabled' if auth_requested else 'disabled'}")
    docs_on = settings.docs_enabled if settings.docs_enabled is not None else not auth_requested
    console.print(f"  Docs:      {f'http://{host}:{port}/docs' if docs_on else 'disabled'}")
    console.print(
        f"  Hardware:  tier=[bold]{hw.tier.value}[/bold] | accel={hw.accelerator_kind} | "
        f"free={hw.effective_free_memory_mb / 1024:.1f}/{hw.effective_memory_mb / 1024:.1f} GiB"
    )
    console.print(
        f"  Runtime:   backend={settings.backend.value} | auto_tune={'on' if settings.auto_tune else 'off'} | "
        f"available=[{engines_str}]\n"
    )

    track_event("command.serve", {"host": host, "port": port, "tier": hw.tier.value, "backend": settings.backend.value})

    if auth_requested and auth_manager:
        console.print(
            f"[green]OK[/green] registered bootstrap API key "
            f"'{settings.bootstrap_api_key_name}' with role={settings.bootstrap_api_key_role}"
        )

    audit_logger = AuditLogger(settings.audit_log_dir) if settings.audit_logging_enabled else None
    rate_limiter = None
    if settings.rate_limit_enabled:
        rate_limiter = MemoryRateLimiter(
            limit=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )

    model_registry = ModelRegistry()
    cache_manager = CacheManager()
    engine_manager = EngineManager(
        settings=settings,
        admission_estimator=create_live_admission_estimator(),
    )
    runtime_adapter = SharedRuntimeAdapter(
        engine_manager=engine_manager,
        model_registry=model_registry,
        cache_manager=cache_manager,
        settings=settings,
    )
    runtime_adapter._hardware_profile = hw

    import uvicorn

    api = create_app(
        runtime_adapter=runtime_adapter,
        enable_auth=auth_requested,
        auth_manager=auth_manager,
        settings=settings,
        audit_logger=audit_logger,
        rate_limiter=rate_limiter,
    )

    try:
        uvicorn.run(api, host=host, port=port, workers=workers, log_level=log_level)
    except KeyboardInterrupt:
        console.print("\n[yellow]Server shutting down...[/yellow]")
