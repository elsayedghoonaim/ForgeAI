# Security Policy

This document describes how security issues are reported, what the current runtime protects against, and which limits you should keep in mind when deploying `forgeai`.

## Supported Versions

The current maintained line is the `2.x` series.

| Version | Supported |
|---------|-----------|
| `2.1.x` | Yes |
| `2.0.x` | Security fixes only (upgrade to `2.1.x`) |
| `<2.0`  | No  |

## Reporting a Vulnerability

If you discover a security issue:

1. Do not open a public issue with exploit details.
2. Email `security@forgeai.dev`.
3. Include:
   - a description of the issue
   - affected version or commit
   - reproduction steps
   - expected impact
   - any mitigations you already identified
4. You should receive an acknowledgment within `48 hours`.
5. The goal is to ship a confirmed fix within `7 business days`, subject to severity and reproduction quality.

## Current Security Model

ForgeAI provides a security and operational wrapper across its safetensors-native adaptive backends (`vllm==0.36.0`, `mlx-lm>=0.32.2`, and `transformers>=5.25.0`).

### Runtime Baseline

- Exact pinned `vllm==0.36.0` dependency requirement for high-throughput GPU inference (bundles patched `transformers>=5.25.0`, fixing `CVE-2026-145808`)
- Minimum `transformers>=5.25.0` runtime gate (`check_transformers_version()`) for portable CPU / MPS / low-VRAM GPU execution
- Safetensors-only model loading (`use_safetensors=True`); pickled `.bin`/`.pt` weights and `.gguf` files are rejected
- Environment validation before startup (`forgeai doctor --full`)
- Path and runtime safety checks in `src/forgeai/core/security.py`
- Fail-closed post-download safety scan (`SecureCacheManager`) for pulled models

### API Protection

- Dual API surface: Ollama-compatible `/api/*` and OpenAI-compatible `/v1/*` endpoints on local default `127.0.0.1:11434` (container images bind `0.0.0.0:11434`)
- Optional API key authentication and JWT-based auth flows
- Fail-closed route capability checks and RBAC (including `/api/hardware` and `/api/plan`)
- Protected `/metrics` endpoint when auth is enabled
- Structured JSON error responses and request ID propagation
- Append-only hash-chained audit logging hooks
- In-memory IP + actor rate limiting
- Streaming support via Newline-Delimited JSON (NDJSON) for Ollama `/api/*` endpoints and Server-Sent Events (SSE) for OpenAI `/v1/*` endpoints

### Operational Controls

- Dependency vulnerability scanning in CI (`pip-audit --strict`)
- Trivy filesystem/config/secret scanning and CodeQL analysis on every push, PR, and daily schedule
- Environment diagnostics through `forgeai doctor --full`
- Bootstrap API key registration during authenticated server startup

## Known Security Constraints & System Boundaries

- **Safetensors-Only Admission**: All backends load Hugging Face safetensors repositories or verified local safetensors directories. Attempting to load `.gguf`, `.bin`, or `.pt` files or Ollama Modelfile DSL returns an explicit admission rejection error.
- **vLLM Hardware Scope**: Full-power vLLM execution requires `vllm==0.36.0` on Linux/WSL2 with NVIDIA CUDA (or ROCm). TurboQuant KV-cache quantization requires NVIDIA CUDA Compute Capability `>= 7.5` and remains unavailable/deferred on ROCm.
- **Portable Execution Scope**: On weaker devices, Apple Silicon Macs, Windows, or CPU-only hosts, ForgeAI automatically adapts using `mlx` (Apple Metal) or `transformers` (PyTorch CPU/MPS/CUDA) while enforcing the exact same safetensors-only, RBAC, rate-limiting, and version-gate controls.
- **Single Process Daemon**: The server runs as a single process daemon with warm-engine reuse, bounded model count, `keep_alive` idle eviction, and live memory admission control.
- **Post-Download Scan**: The safety scan is a lightweight sanity check, not a comprehensive malware or poisoned-weight guarantee.

## Dependency & CVE Mitigation Policy

- `vllm==0.36.0` is pinned for GPU inference (resolving `CVE-2026-145808` via `transformers>=5.25.0`).
- `transformers>=5.25.0` and `accelerate>=1.16.0` (resolving `CVE-2026-69112`) are enforced for portable inference.
- GPU monitoring uses `nvidia-ml-py>=12.0.0`.
- Python `>=3.11,<3.15` supported across Linux, macOS, and Windows.
- Continuous vulnerability auditing via `pip-audit --strict`, Trivy, and CodeQL in CI workflows.

## Security Architecture

| Layer | Component | Purpose |
|-------|-----------|---------|
| Policy | `SECURITY.md` | Disclosure process and supported security stance |
| Runtime | `src/forgeai/core/security.py` | vLLM/Transformers version gating, environment validation, path sanitization |
| CLI diagnostics | `src/forgeai/cli/commands/doctor.py` | Deployment audit, hardware tier check, and remediation hints |
| Model handling | `src/forgeai/models/safety_scanner.py` | Fail-closed post-download scan |
| API auth | `src/forgeai/security/auth.py` | API key, JWT, role handling |
| API middleware | `src/forgeai/security/middleware.py` | Request enforcement and fail-closed capability checks |
| Rate limiting | `src/forgeai/security/rate_limit.py` | In-memory IP + actor throttling |
| Audit logging | `src/forgeai/security/compliance/audit_logger.py` | Append-only hash-chained audit events |
| CI/CD | `.github/workflows/security.yml` | Automated dependency, Trivy, and CodeQL scanning |

## Deployment Recommendations

For production-like use:

- Set a strong `FORGEAI_AUTH_SECRET_KEY` (at least 32 bytes, e.g. `openssl rand -hex 32`; placeholders such as `change-me` are rejected) and `FORGEAI_BOOTSTRAP_API_KEY`. Only HS256/HS384/HS512 are accepted for `FORGEAI_AUTH_ALGORITHM`.
- Provide an immutable base image reference by RepoDigest (e.g. `vllm/vllm-openai@sha256:...`).
- Enable authentication for network-exposed endpoints.
- Restrict network access in front of default port `11434`.
- Run `forgeai doctor --full` as part of environment validation.
- Review audit and request logs regularly.

## Authentication and Network Exposure

- `forgeai serve` refuses to start on a non-loopback host (anything other than `127.0.0.0/8`, `::1`, `localhost`) when auth is disabled. Override only with `--insecure-no-auth` or `FORGEAI_INSECURE_NO_AUTH=true`.
- The Docker image, `docker-compose.yml` and `k8s/deployment.yaml` set `FORGEAI_AUTH_ENABLED=true`. Compose reads the secret and bootstrap key from your environment; Kubernetes reads them from the `forgeai-auth` Secret (`secret-key`, `bootstrap-api-key`) via `secretKeyRef`:
  `kubectl create secret generic forgeai-auth --from-literal=secret-key="$(openssl rand -hex 32)" --from-literal=bootstrap-api-key="$(openssl rand -hex 24)"`
- `/docs`, `/redoc` and `/openapi.json` are disabled when auth is enabled unless `FORGEAI_DOCS_ENABLED=true`.
- JWT permissions are always derived from the role; tokens for revoked or unknown keys are rejected.
- Rate limiting is per client IP (before auth, including failed attempts) and per actor (after auth). Behind a reverse proxy, apply limits at the proxy as well; `X-Forwarded-For` is not trusted.
- CORS is off by default; set `FORGEAI_CORS_ALLOW_ORIGINS='["https://app.example"]'` to allow origins.
- The container runs as uid 10001 with a read-only root filesystem in Kubernetes; all state lives under `/data`.
- Audit events are written by a background thread; denied-auth events are limited to 10 per minute per client IP. The hash chain continues across daily files.

## Vulnerability Scan Ignores

CI (`.github/workflows/security.yml`) runs `pip-audit --strict` and fails on findings. Current documented upstream-unfixed exceptions:

| Tool | ID | Package | Reason |
|------|----|---------|--------|
| pip-audit | `PYSEC-2026-3447` (`GHSA-h35f-9h28-mq5c`) | `setuptools<81` | Required upstream by `vllm==0.36.0`; affects macOS sdist `MANIFEST.in` matching only (unused at runtime; isolated build backend pinned to `setuptools>=84.1.0`) |
| pip-audit | `GHSA-xmj3-9gf7-h52w` | `setuptools<81` | Required upstream by `vllm==0.36.0`; affects Windows legacy `Wheel.install_as_egg()` only (unused at runtime; isolated build backend pinned to `setuptools>=84.1.0`) |
| pip-audit | `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`) | `pillow==13.0.0` | Latest upstream Pillow has no patched release yet (pulled transitively by `vllm==0.36.0`); affects `PIL.ImageMath` integer divide/modulo only, which ForgeAI never imports or calls |

A Trivy filesystem/config scan and CodeQL analysis also run on every push, pull request, and daily schedule.

## Related Documentation

- [README.md](README.md)
- [docs/WSL.md](docs/WSL.md)
- [src/forgeai/security/compliance/soc2_requirements.md](src/forgeai/security/compliance/soc2_requirements.md)
