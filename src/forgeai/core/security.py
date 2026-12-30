"""
Runtime security enforcement.

- Enforces the current ForgeAI vLLM security baseline
- Sanitizes file paths to prevent traversal attacks
- Validates tensor parallelism settings
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version
from rich.console import Console

console = Console()

# Current security baseline. Older releases have known vulnerabilities that are
# relevant to long-running, multi-user inference services.
MIN_VLLM_VERSION = "0.36.0"

# Exact pinned vLLM version for runtime engine enforcement.
REQUIRED_VLLM_VERSION = "0.36.0"

# Minimum safe Hugging Face Transformers version (fixes CVE-2026-145808).
MIN_TRANSFORMERS_VERSION = "5.25.0"


def _parse_version(version_str: str) -> Version:
    """Parse a version string into a Version object."""
    return Version(version_str)


def vllm_version_matches(installed: object, required: str = REQUIRED_VLLM_VERSION) -> bool:
    """Return True if ``installed`` equals ``required`` ignoring local build metadata."""
    try:
        return _parse_version(str(installed)).public == _parse_version(str(required)).public
    except InvalidVersion:
        return False


def check_required_vllm_version(
    required_version: str = REQUIRED_VLLM_VERSION,
    *,
    vllm_module: Any = None,
    announce_success: bool = True,
) -> bool:
    """
    Check that the installed vLLM version strictly matches the required version.

    Raises RuntimeError if:
    - vLLM is not installed
    - The vLLM version cannot be determined or does not equal required_version

    Returns True if installed vLLM version matches required_version.
    """
    if vllm_module is False:
        raise RuntimeError(
            f"vLLM is not installed. Exact version required: {required_version}.\n"
            f"Install with: pip install 'vllm=={required_version}'"
        )

    if vllm_module is None:
        try:
            import vllm

            vllm_module = vllm
        except ImportError as err:
            raise RuntimeError(
                f"vLLM is not installed. Exact version required: {required_version}.\n"
                f"Install with: pip install 'vllm=={required_version}'"
            ) from err

    installed = getattr(vllm_module, "__version__", None)
    if installed is None:
        raise RuntimeError(
            f"Cannot determine vLLM version. Exact version required: {required_version}."
        )

    try:
        _parse_version(str(installed))
    except InvalidVersion as ev:
        raise RuntimeError(
            f"Invalid vLLM version string format: {installed!r}. Details: {ev}"
        ) from ev

    if not vllm_version_matches(installed, required_version):
        raise RuntimeError(
            f"SECURITY / CONTRACT: ForgeAI requires exact vLLM version {required_version}, "
            f"but found {installed}.\n"
            f"Remediation: pip install 'vllm=={required_version}'"
        )

    if announce_success:
        console.print(
            f"[green]✓[/green] vLLM exact version check passed: {installed} == {required_version}"
        )
    return True


def check_vllm_version(
    min_version: str = MIN_VLLM_VERSION,
    *,
    announce_success: bool = True,
) -> bool:
    """
    Check that the installed vLLM version meets the minimum requirement.

    Raises RuntimeError if:
    - vLLM is installed but the version is below the minimum
    - The version cannot be determined

    Returns True if vLLM is not installed (allows dev mode without GPU).
    """
    try:
        import vllm

        installed = getattr(vllm, "__version__", None)
        if installed is None:
            raise RuntimeError(
                f"Cannot determine vLLM version. Minimum required: {min_version}"
            )

        try:
            installed_ver = _parse_version(installed)
            min_ver = _parse_version(min_version)
        except InvalidVersion as ev:
            raise RuntimeError(
                f"Invalid vLLM version string format: {installed!r}. "
                f"Details: {ev}"
            ) from ev

        if installed_ver < min_ver:
            if min_ver <= Version("0.14.0"):
                reason = "is vulnerable to CVE-2026-22807"
            else:
                reason = "does not meet the ForgeAI security baseline"
            raise RuntimeError(
                f"SECURITY: vLLM {installed} {reason}.\n"
                f"Minimum required version: {min_version}\n"
                f"Upgrade with: pip install 'vllm>={min_version}'"
            )

        if announce_success:
            console.print(
                f"[green]✓[/green] vLLM version check passed: {installed} >= {min_version}"
            )
        return True

    except ImportError:
        # vLLM not installed — allow development or portable backend mode
        return True


def check_transformers_version(
    min_version: str = MIN_TRANSFORMERS_VERSION,
    *,
    transformers_module: Any = None,
    announce_success: bool = True,
) -> bool:
    """
    Check that the installed ``transformers`` package meets the security baseline.

    Raises RuntimeError if ``transformers`` is installed below ``min_version``
    (e.g., vulnerable to CVE-2026-145808) or if its version cannot be parsed.
    Returns True when ``transformers`` is not installed.
    """
    if transformers_module is False:
        return True

    if transformers_module is None:
        try:
            import transformers as _tf

            transformers_module = _tf
        except ImportError:
            return True

    installed = getattr(transformers_module, "__version__", None)
    if installed is None:
        raise RuntimeError(
            f"Cannot determine transformers version. Minimum required: {min_version}"
        )

    try:
        installed_ver = _parse_version(str(installed))
        min_ver = _parse_version(min_version)
    except InvalidVersion as ev:
        raise RuntimeError(
            f"Invalid transformers version string format: {installed!r}. Details: {ev}"
        ) from ev

    if installed_ver < min_ver:
        raise RuntimeError(
            f"SECURITY: transformers {installed} is below the safe minimum {min_version} "
            f"(CVE-2026-145808).\n"
            f"Upgrade with: pip install 'transformers>={min_version}'"
        )

    if announce_success:
        console.print(
            f"[green]✓[/green] transformers version check passed: {installed} >= {min_version}"
        )
    return True


def sanitize_path(path: str | Path, allowed_base: str | Path | None = None) -> Path:
    """
    Sanitize a file path to prevent directory traversal attacks.

    Args:
        path: The path to sanitize.
        allowed_base: Optional base directory to restrict paths to.

    Returns:
        Resolved, safe Path object.

    Raises:
        ValueError: If the path contains traversal patterns or escapes the allowed base.
    """
    resolved = Path(path).resolve()

    # If an allowed base is specified, ensure the resolved path falls within it
    if allowed_base is not None:
        base = Path(allowed_base).resolve()
        try:
            if not resolved.is_relative_to(base):
                raise ValueError(
                    f"Path escapes allowed directory.\n"
                    f"  Path:    {resolved}\n"
                    f"  Allowed: {base}"
                )
        except ValueError as err:
            raise ValueError(
                f"Path escapes allowed directory.\n"
                f"  Path:    {resolved}\n"
                f"  Allowed: {base}"
            ) from err
    else:
        # Enforce relative-only paths and block absolute traversal attempts when allowed_base is None
        if Path(path).is_absolute():
            raise ValueError(f"Absolute paths not permitted when allowed_base is None: {path!r}")
        if ".." in str(path):
            raise ValueError(f"Path traversal detected: {path!r}")

    return resolved


def validate_parallelism(tensor_parallel_size: int, available_gpus: int) -> int:
    """
    Validate tensor parallelism settings against available hardware.

    Args:
        tensor_parallel_size: Requested tensor parallel size.
        available_gpus: Number of available GPUs.

    Returns:
        Validated tensor parallel size.

    Raises:
        ValueError: If the configuration is invalid.
    """
    if tensor_parallel_size < 1:
        raise ValueError(f"tensor_parallel_size must be >= 1, got {tensor_parallel_size}")

    if tensor_parallel_size > available_gpus:
        raise ValueError(
            f"tensor_parallel_size ({tensor_parallel_size}) exceeds "
            f"available GPUs ({available_gpus}). "
            f"Reduce to <= {available_gpus}."
        )

    # Warn about non-power-of-2 parallelism
    if tensor_parallel_size > 1 and (tensor_parallel_size & (tensor_parallel_size - 1)) != 0:
        console.print(
            f"[yellow]⚠[/yellow] tensor_parallel_size={tensor_parallel_size} is not a "
            f"power of 2. This may cause performance degradation."
        )

    return tensor_parallel_size


def validate_environment() -> dict[str, bool]:
    """
    Run a comprehensive environment security check.

    Returns a dict of check_name -> passed status.
    """
    results: dict[str, bool] = {}

    # Check vLLM version
    try:
        results["vllm_version_safe"] = check_vllm_version(announce_success=False)
    except RuntimeError:
        results["vllm_version_safe"] = False

    # Check transformers version
    try:
        results["transformers_version_safe"] = check_transformers_version(announce_success=False)
    except RuntimeError:
        results["transformers_version_safe"] = False

    # Check that cache directories are not world-writable
    cache_dir = os.environ.get(
        "HF_HOME", os.path.expanduser("~/.cache/huggingface")
    )
    if os.path.exists(cache_dir):
        # On Unix, check permissions
        try:
            mode = os.stat(cache_dir).st_mode
            results["cache_dir_secure"] = not (mode & 0o002)  # Not world-writable
        except (OSError, AttributeError):
            results["cache_dir_secure"] = True  # Assume OK on Windows
    else:
        results["cache_dir_secure"] = True

    # Check for suspicious environment variables
    suspicious_vars = ["LD_PRELOAD", "PYTHONSTARTUP"]
    for var in suspicious_vars:
        if os.environ.get(var):
            results[f"no_suspicious_{var.lower()}"] = False
        else:
            results[f"no_suspicious_{var.lower()}"] = True

    return results
