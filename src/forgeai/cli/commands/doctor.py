"""forgeai doctor — Automated hardware-adaptive diagnostics and deployment audit reports."""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape

console = Console()
app = typer.Typer(invoke_without_command=True)


def check_python_version(sys_version_info: Sequence[int] | None = None) -> tuple[bool, str]:
    """Check Python version requirement: >= 3.11, < 3.15."""
    if sys_version_info is None:
        sys_version_info = tuple(sys.version_info[:3])
    py_ver = f"{sys_version_info[0]}.{sys_version_info[1]}.{sys_version_info[2]}"
    py_ok = (3, 11) <= (sys_version_info[0], sys_version_info[1]) < (3, 15)
    detail = f"Installed: {py_ver}" if py_ok else f"Installed: {py_ver} → Use Python 3.11-3.14"
    return py_ok, detail


def check_vllm_diagnostic(vllm_module: Any = None) -> tuple[bool, str]:
    """Check the pinned vLLM version required by the ForgeAI high-throughput GPU contract."""
    from forgeai.core.security import REQUIRED_VLLM_VERSION, vllm_version_matches

    remediation = f"pip install 'vllm=={REQUIRED_VLLM_VERSION}'"

    if vllm_module is None:
        try:
            import vllm

            vllm_module = vllm
        except ImportError:
            return False, f"Not installed → {remediation}"

    if vllm_module is False:
        return False, f"Not installed → {remediation}"

    ver = getattr(vllm_module, "__version__", None)
    if ver is None:
        return False, f"Installed: unknown → {remediation}"

    if not vllm_version_matches(ver):
        return False, escape(f"Installed: {ver} → {remediation}")

    return True, escape(f"Installed: {ver}")


def check_platform_diagnostic(
    system_name: str | None = None,
    release_str: str | None = None,
    is_wsl: bool | None = None,
    machine_arch: str | None = None,
) -> tuple[bool, str]:
    """
    Check runtime OS platform support across the adaptive backend matrix.

    - Linux / WSL2: Full power vLLM (CUDA/ROCm) + portable Transformers (GPU/CPU)
    - macOS (Apple Silicon): Native Metal MLX + Transformers (MPS/CPU)
    - macOS (Intel) / Windows: Adaptive Transformers (CUDA/CPU)
    """
    sys_name = system_name if system_name is not None else platform.system()
    rel_str = release_str if release_str is not None else platform.release()
    arch = (machine_arch if machine_arch is not None else platform.machine()).lower()

    if is_wsl is None:
        is_wsl = sys_name == "Linux" and (
            "wsl" in rel_str.lower()
            or "microsoft" in rel_str.lower()
            or os.environ.get("WSL_DISTRO_NAME") is not None
            or os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop")
        )

    if sys_name == "Linux":
        if is_wsl:
            return True, "Linux (WSL2 supported — vLLM CUDA + adaptive Transformers)"
        return True, "Linux (native supported — vLLM CUDA/ROCm + adaptive Transformers)"
    if sys_name == "Darwin":
        if arch in ("arm64", "aarch64"):
            return True, "macOS Apple Silicon (supported — native Metal MLX + Transformers MPS/CPU)"
        return True, "macOS x86_64 (supported — portable Transformers CPU)"
    if sys_name == "Windows":
        return True, "Windows (supported — adaptive Transformers CUDA/CPU; use WSL2 for vLLM)"
    return False, f"{sys_name} unrecognized platform"


def check_gpu_and_turboquant_diagnostic(
    gpu_topology: Any = None,
    is_rocm: bool | None = None,
    environ: dict[str, str] | None = None,
) -> list[tuple[str, bool, str]]:
    """Check GPU availability and TurboQuant readiness."""
    env = environ if environ is not None else os.environ

    if is_rocm is None:
        is_rocm = bool(
            env.get("ROCM_HOME")
            or env.get("HIP_VISIBLE_DEVICES")
            or env.get("FORGEAI_IS_ROCM") == "1"
        )

    results: list[tuple[str, bool, str]] = []

    if gpu_topology is None and not is_rocm:
        try:
            from forgeai.utils.gpu import detect_gpus

            gpu_topology = detect_gpus()
        except Exception:
            gpu_topology = None

    gpu_count = getattr(gpu_topology, "gpu_count", 0) if gpu_topology else 0
    gpus = getattr(gpu_topology, "gpus", []) if gpu_topology else []

    if is_rocm:
        gpu_ok = gpu_count > 0
        gpu_detail = f"{gpu_count} AMD ROCm GPU(s)" if gpu_ok else "0 AMD ROCm GPUs detected"
        results.append(("GPU available", gpu_ok, gpu_detail))
        results.append((
            "TurboQuant readiness",
            False,
            "Explicitly unavailable/deferred on AMD ROCm (requires NVIDIA CUDA CC >= 7.5)",
        ))
        return results

    gpu_ok = gpu_count > 0
    if not gpu_ok:
        results.append(("GPU available", False, "0 discrete NVIDIA GPUs detected (portable/Metal/CPU mode active)"))
        results.append(("TurboQuant readiness", False, "Unsupported (requires NVIDIA CUDA CC >= 7.5)"))
        return results

    first_gpu_name = getattr(gpus[0], "name", "GPU") if gpus else "GPU"
    results.append(("GPU available", True, f"{gpu_count} GPU(s) — {first_gpu_name}"))

    has_real_evidence = False
    cc_ok = False
    cc_detail = "Missing CC evidence → unknown/fail"

    if gpus and hasattr(gpus[0], "compute_capability"):
        cc = gpus[0].compute_capability
        if isinstance(cc, tuple) and len(cc) == 2 and cc != (0, 0):
            has_real_evidence = True
            major, minor = cc
            if (major, minor) >= (7, 5):
                cc_ok = True
                cc_detail = f"NVIDIA CC {major}.{minor} >= 7.5"
            else:
                cc_detail = f"NVIDIA CC {major}.{minor} < 7.5 (requires >= 7.5)"

    if not has_real_evidence:
        cc_ok = False
        cc_detail = "GPU Compute Capability missing/unknown (real evidence required >= 7.5)"

    results.append(("TurboQuant readiness", cc_ok, cc_detail))
    return results


@app.callback(invoke_without_command=True)
def doctor(
    full: bool = typer.Option(False, "--full", help="Run full audit report"),
) -> None:
    """System diagnostics with adaptive hardware profile, remediation, and deployment audit report."""
    from rich.table import Table

    console.print("\n[bold cyan]ForgeAI Doctor[/bold cyan]\n")
    from forgeai.core.security import REQUIRED_VLLM_VERSION
    from forgeai.core.telemetry import track_event
    from forgeai.utils.hardware import detect_hardware

    track_event("command.doctor")

    hw = detect_hardware(refresh=True)
    checks: list[tuple[str, bool, str]] = []

    py_ok, py_detail = check_python_version()
    checks.append(("Python >= 3.11, < 3.15", py_ok, py_detail))

    plat_ok, plat_detail = check_platform_diagnostic()
    checks.append(("Platform", plat_ok, plat_detail))

    avail_engines = hw.installed_backends.available_inference_backends(
        is_apple_silicon=hw.apple_silicon.is_apple_silicon
    )
    if avail_engines:
        checks.append((
            "Adaptive inference engines",
            True,
            f"Ready: {', '.join(avail_engines)} (tier={hw.tier.value}, accel={hw.accelerator_kind})",
        ))
    else:
        hint = "pip install 'forgeai[gpu]'" if (hw.os_name == "Linux" and hw.has_discrete_gpu) else "pip install 'forgeai[portable]'"
        checks.append((
            "Adaptive inference engines",
            False,
            f"None installed → {hint}",
        ))

    checks.append((
        "Host memory & CPU",
        hw.cpu.available_ram_mb >= 2048.0,
        f"{hw.cpu.physical_cores} physical cores | "
        f"{hw.cpu.available_ram_mb / 1024:.1f}/{hw.cpu.total_ram_mb / 1024:.1f} GiB RAM free",
    ))

    if hw.apple_silicon.is_apple_silicon:
        checks.append((
            "Apple Silicon Metal",
            True,
            f"{hw.apple_silicon.chip_name} — {hw.apple_silicon.gpu_budget_mb / 1024:.1f} GiB safe Metal budget",
        ))
    else:
        vllm_ok, vllm_detail = check_vllm_diagnostic()
        checks.append((f"vLLM == {REQUIRED_VLLM_VERSION}", vllm_ok, vllm_detail))

        gpu_checks = check_gpu_and_turboquant_diagnostic(gpu_topology=hw.gpu_topology, is_rocm=hw.is_rocm)
        checks.extend(gpu_checks)

        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        checks.append((
            "CUDA configured",
            bool(cuda_home) or not hw.has_cuda,
            f"CUDA_HOME={cuda_home}" if cuda_home else ("Not needed in CPU mode" if not hw.has_cuda else "Not set → Set CUDA_HOME"),
        ))

    dependency_checks = [
        ("typer", "typer"),
        ("fastapi", "fastapi"),
        ("pydantic", "pydantic"),
        ("rich", "rich"),
        ("pyyaml", "yaml"),
        ("httpx", "httpx"),
        ("prometheus_client", "prometheus_client"),
    ]
    for package_name, import_name in dependency_checks:
        try:
            __import__(import_name)
            checks.append((package_name, True, "OK"))
        except ImportError:
            checks.append((package_name, False, escape(f"Missing → pip install {package_name}")))

    try:
        from forgeai.core.security import validate_environment

        sec_results = validate_environment()
        for name, check_passed in sec_results.items():
            checks.append(
                (f"Security: {name}", check_passed, "Passed" if check_passed else "FAILED")
            )
    except Exception:
        checks.append(("Security checks", False, "Could not run security validation"))

    table = Table(title="Diagnostic Results", show_lines=True)
    table.add_column("Check", style="white")
    table.add_column("Status", justify="center")
    table.add_column("Details")

    passed_count = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)

    for name, ok, detail in checks:
        status = "[green]✓[/green]" if ok else "[red]✗[/red]"
        table.add_row(name, status, detail)

    console.print(table)

    score = (passed_count / total * 100) if total > 0 else 0
    color = "green" if score >= 80 else "yellow" if score >= 50 else "red"
    console.print(
        f"\n[{color}]Score: {score:.0f}/100[/{color}] ({passed_count}/{total} checks passed)"
    )

    if full:
        _print_audit_report(checks, score, hw.tier.value)


def _print_audit_report(
    checks: list[tuple[str, bool, str]], score: float, hardware_tier: str = "unknown"
) -> None:
    """Generate full deployment audit report."""
    from rich.panel import Panel

    report = (
        f"[bold]Deployment Audit Report[/bold]\n"
        f"Date:     {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}\n"
        f"Platform: {platform.system()} {platform.release()}\n"
        f"Python:   {sys.version.split()[0]}\n"
        f"Tier:     {hardware_tier}\n"
        f"Score:    {score:.0f}/100\n\n"
        f"[bold]{'Security' if score >= 80 else 'Risk'} Assessment:[/bold]\n"
    )
    failed = [(n, d) for n, ok, d in checks if not ok]
    if failed:
        report += "\n".join(f"  [red]✗[/red] {n}: {d}" for n, d in failed)
    else:
        report += "  [green]All checks passed.[/green]"

    console.print(Panel(report, title="Audit Report", border_style="cyan"))
