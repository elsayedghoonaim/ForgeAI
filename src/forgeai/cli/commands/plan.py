"""forgeai plan — Inspect automatic hardware-adaptive execution plans for any model."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forgeai.cli.runtime import exit_if_gguf, handle_cli_error
from forgeai.core.planner import AutoRuntimePlanner
from forgeai.utils.hardware import build_simulated_hardware, detect_hardware

console = Console()


def plan(
    model: str = typer.Argument(..., help="Model name, HuggingFace repo ID, or local safetensors dir"),
    backend: str = typer.Option("auto", "--backend", help="Backend override (auto, vllm, mlx, transformers)"),
    device: str = typer.Option("auto", "--device", help="Device override (auto, cuda, rocm, mps, cpu)"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    # Optional dry-run hardware simulation flags so users can preview plans for weak or strong machines
    sim_gpus: int | None = typer.Option(None, "--gpus", help="Simulate GPU count (dry-run)"),
    sim_vram_gb: float | None = typer.Option(None, "--vram-gb", help="Simulate VRAM GiB per GPU (dry-run)"),
    sim_ram_gb: float | None = typer.Option(None, "--ram-gb", help="Simulate host RAM GiB (dry-run)"),
    sim_apple_silicon: bool = typer.Option(False, "--apple-silicon", help="Simulate Apple Silicon Mac (dry-run)"),
) -> None:
    """Preview how ForgeAI automatically tunes backend, memory, parallelism, and OOM fallbacks."""
    exit_if_gguf(model)

    is_simulated = any(
        x is not None for x in (sim_gpus, sim_vram_gb, sim_ram_gb)
    ) or sim_apple_silicon

    if is_simulated:
        hw = build_simulated_hardware(
            gpus=sim_gpus if sim_gpus is not None else (1 if sim_vram_gb else 0),
            vram_gb_per_gpu=sim_vram_gb if sim_vram_gb is not None else (24.0 if (sim_gpus or 0) > 0 else 0.0),
            ram_gb=sim_ram_gb if sim_ram_gb is not None else 16.0,
            apple_silicon=sim_apple_silicon,
        )
    else:
        hw = detect_hardware(refresh=True)

    try:
        planner = AutoRuntimePlanner(hardware=hw)
        exec_plan = planner.plan(
            model,
            requested_backend=backend,
            requested_device=device,
            auto_tune=True,
        )
    except ValueError as err:
        handle_cli_error(err)

    payload = {
        "model": model,
        "simulated": is_simulated,
        "hardware": hw.to_dict(),
        "plan": exec_plan.to_dict(),
    }

    if json_output:
        console.print_json(json.dumps(payload))
        return

    mode_label = "Simulated Hardware" if is_simulated else "Detected Host Hardware"
    console.print(f"\n[bold cyan]ForgeAI Adaptive Runtime Plan[/bold cyan] ({mode_label})\n")

    hw_summary = (
        f"[bold]Tier:[/bold] {hw.tier.value.upper()}   |   "
        f"[bold]OS:[/bold] {hw.os_name}   |   "
        f"[bold]Accelerator:[/bold] {hw.accelerator_kind}\n"
        f"[bold]Effective Memory:[/bold] {hw.effective_free_memory_mb / 1024:.1f} GiB free / "
        f"{hw.effective_memory_mb / 1024:.1f} GiB total   |   "
        f"[bold]CPU:[/bold] {hw.cpu.physical_cores} physical cores ({hw.cpu.available_ram_mb / 1024:.1f} GiB free RAM)"
    )
    console.print(Panel(hw_summary, title="Hardware Profile", border_style="cyan"))

    table = Table(title=f"Automatic Plan for '{model}'", show_lines=True)
    table.add_column("Setting", style="bold")
    table.add_column("Resolved Value")

    fit_str = "[green]Fits comfortably[/green]" if exec_plan.fits_comfortably else "[yellow]Tight (offload/fallback ready)[/yellow]"
    installed_str = (
        "[green]Installed[/green]"
        if exec_plan.backend_installed
        else f"[yellow]Not installed → {exec_plan.install_hint}[/yellow]"
    )

    table.add_row("Backend", f"[bold cyan]{exec_plan.backend.value}[/bold cyan] ({installed_str})")
    table.add_row("Device", exec_plan.device)
    table.add_row("Tensor Parallelism (TP)", str(exec_plan.tensor_parallel_size))
    table.add_row("Max Context (max_model_len)", f"{exec_plan.max_model_len:,} tokens")
    table.add_row("Max Concurrent Seqs", str(exec_plan.max_num_seqs))
    table.add_row("Precision / Weight Quant", f"{exec_plan.dtype} / {exec_plan.weight_quantization}")
    table.add_row("KV Cache Dtype", exec_plan.kv_cache_dtype)
    table.add_row("CUDA Graphs / Eager", "Eager (low-VRAM)" if exec_plan.enforce_eager else "CUDA Graphs (full speed)")
    if exec_plan.cpu_offload_gb > 0:
        table.add_row("CPU Weight Offload", f"{exec_plan.cpu_offload_gb:.0f} GiB")
    if exec_plan.enable_prefix_caching is not None:
        table.add_row("Prefix Caching", "Enabled" if exec_plan.enable_prefix_caching else "Disabled")
    if exec_plan.enable_chunked_prefill is not None:
        table.add_row("Chunked Prefill", "Enabled" if exec_plan.enable_chunked_prefill else "Disabled")
    table.add_row("CPU Threads", str(exec_plan.cpu_threads))
    table.add_row(
        "Estimated Memory",
        f"{exec_plan.estimated_memory_mb / 1024:.2f} GiB / {exec_plan.available_memory_mb / 1024:.2f} GiB ({fit_str})",
    )
    console.print(table)

    if exec_plan.reasons:
        console.print("\n[bold]Automatic Decisions:[/bold]")
        for reason in exec_plan.reasons:
            console.print(f"  • {reason}")

    if exec_plan.fallback_plans:
        console.print(f"\n[bold]OOM / Pressure Fallback Cascade ({len(exec_plan.fallback_plans)} steps):[/bold]")
        for idx, fb in enumerate(exec_plan.fallback_plans, start=1):
            note = "; ".join(fb.reasons)
            console.print(
                f"  {idx}. [cyan]{fb.backend.value}[/cyan] ({fb.device}) "
                f"ctx={fb.max_model_len} seqs={fb.max_num_seqs} "
                f"offload={fb.cpu_offload_gb:.0f}GiB — {note}"
            )
