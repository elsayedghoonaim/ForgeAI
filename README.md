# ForgeAI

`forgeai` (v2.1.0) is a **hardware-adaptive local model runtime and daemon** providing **Ollama CLI and API compatibility** alongside **OpenAI-compatible endpoints** — automatically scaling from weak CPU-only laptops and Apple Silicon Macs all the way up to multi-GPU CUDA/ROCm servers with zero manual tuning.

- **Automatic Hardware Adaptation (`--auto-tune`, on by default)**: Profiles live CPU cores, host RAM, Apple Silicon Metal unified memory, and NVIDIA/AMD GPU VRAM + NVLink + NUMA topology to pick the fastest compatible backend and tune context length, concurrency, quantization, eager vs CUDA graphs, CPU offloading, and tensor parallelism automatically.
- **Full Power on Strong Hardware (`vllm==0.36.0`)**: Automatically unleashes multi-GPU tensor parallelism, CUDA graphs, continuous batching (up to 64 concurrent sequences), prefix caching, chunked prefill, FP8 KV-cache auto-upgrade on Ada/Hopper/Blackwell, and TurboQuant KV-cache support.
- **Runs Smoothly on Weaker Devices (`mlx` & `transformers` + vLLM low-VRAM mode)**:
  - **Constrained GPUs (4–10 GiB VRAM)**: Automatically enables `enforce_eager=True`, conservative live `gpu_memory_utilization`, chunked prefill, and safe `cpu_offload_gb` (or 4-bit `bitsandbytes` / hybrid GPU+CPU offload).
  - **Apple Silicon Macs (M1–M5)**: Automatically runs native Metal unified-memory inference via `mlx-lm` (or PyTorch MPS fallback).
  - **CPU-Only / Edge Laptops (Linux, Windows, macOS)**: Automatically runs portable PyTorch `transformers` with optimal physical CPU thread budgeting, `low_cpu_mem_usage=True`, and RAM-fitted context windows.
- **Automatic OOM Recovery Cascade**: If a model load hits OOM or tight live VRAM, `EngineManager` cleans up and automatically cascades down (eager mode + reduced context → host RAM CPU offload → cross-backend hybrid/CPU fallback) instead of crashing.
- **Single Process Daemon & Dual API Surface**: `forgeai serve` binds `127.0.0.1:11434` by default, exposing Ollama `/api/*` (NDJSON streaming), OpenAI `/v1/*` (SSE streaming), `/api/hardware`, `/api/plan`, `/healthz`, `/readyz`, and `/metrics`.
- **Safetensors-Only Security Baseline**: Enforces `vllm==0.36.0` and `transformers>=5.25.0` (`CVE-2026-145808` remediated), loads safetensors weights only (rejecting `.gguf` and `.bin`/`.pt` pickles), with fail-closed RBAC, rate limiting, and hash-chained audit logs.

---

## Quick Start Workflow

`pull`, `run`, and daemon-backed management commands communicate with a running `forgeai serve` daemon.

### 1. Preview the Automatic Plan for Your Machine (Zero Download)

```bash
forgeai plan Qwen/Qwen2.5-7B-Instruct
```

You can also simulate weaker or stronger hardware without owning it:

```bash
# Weak 8 GB RAM CPU-only laptop
forgeai plan Qwen/Qwen2.5-1.5B-Instruct --ram-gb 8

# Apple Silicon Mac (16 GB unified memory)
forgeai plan Qwen/Qwen2.5-3B-Instruct --apple-silicon --ram-gb 16

# 4x 80 GB H100 multi-GPU server
forgeai plan meta-llama/Llama-3.1-70B-Instruct --gpus 4 --vram-gb 80
```

### 2. Start the ForgeAI Daemon

```bash
forgeai serve
```

### 3. Pull and Run a Model

```bash
forgeai pull Qwen/Qwen2.5-7B-Instruct
forgeai run Qwen/Qwen2.5-7B-Instruct "Explain quantum computing in 3 sentences."
```

---

## Automatic Hardware Scaling Matrix

| Device Tier | Typical Hardware | Auto Backend | Automatic Tuning Behavior |
|-------------|------------------|--------------|---------------------------|
| **ULTRA** | Multi-GPU (2–8x) or `>= 60 GiB` free VRAM | `vllm` | Auto multi-GPU TP (NVLink/NUMA-aware), CUDA graphs ON, `max_num_seqs=64`, `max_model_len` up to `32k`, prefix caching + chunked prefill ON, `gpu_util` up to `0.92` |
| **HIGH** | `20–60 GiB` free VRAM (RTX 4090/5090, A100, L40S) | `vllm` | CUDA graphs ON, `max_num_seqs=32`, `max_model_len` up to `16k`, prefix caching + chunked prefill ON, `gpu_util` up to `0.90` |
| **MEDIUM** | `10–22 GiB` VRAM (RTX 3060/4070/4080, T4) or `>= 24 GiB` Apple Silicon | `vllm` / `mlx` | Balanced batching (`max_num_seqs=8`), `max_model_len` `4k–8k`, auto `fp8` KV cache on CC `>= 8.9` when VRAM is tight, safe `cpu_offload_gb` if weights exceed VRAM |
| **CONSTRAINED** | `4–10 GiB` VRAM (RTX 3050/4060/GTX 1660) or `16 GiB` Apple Silicon or `>= 12 GiB` CPU RAM | `vllm` / `mlx` / `transformers` | Low-VRAM mode (`enforce_eager=True`, `max_num_seqs=1..2`, chunked prefill, `cpu_offload_gb` or 4-bit `bitsandbytes`), or native Apple Metal MLX, or tuned CPU |
| **EDGE** | Weak CPU-only laptop (`< 12 GiB` free RAM), `8 GiB` Mac, or `< 3.5 GiB` GPU | `transformers` / `mlx` | `max_num_seqs=1`, RAM-fitted context (`512–2048`), optimal physical CPU threads (`cores - 1`), `low_cpu_mem_usage=True`, `bfloat16`/`float32` auto-selection |

Explicit CLI flags (`--backend`, `--tp`, `--max-model-len`, `--max-num-seqs`, `--gpu-util`, `--kv-cache-dtype`, `--cpu-offload-gb`, `--no-auto-tune`) and explicit manifest fields always override automatic choices.

---

## Installation

ForgeAI 2.1.0 supports **Python `>=3.11,<3.15`**. Choose the install extra that matches your device (all install from prebuilt wheels with zero C++ compilation):

### High-Throughput NVIDIA / ROCm GPU (Linux / WSL2)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[gpu]"
```

### Apple Silicon Mac (M1–M5) or Portable Laptop / Windows / CPU

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[portable]"
```

- `.[portable]` installs `torch`, `transformers>=5.25.0`, `accelerate>=1.16.0`, plus native `mlx-lm>=0.32.2` automatically on Apple Silicon macOS.
- Use `.[cpu]` for PyTorch + Transformers only, `.[mlx]` for Apple Silicon MLX only, or `.[portable,quant]` to add `bitsandbytes` 4-bit/8-bit quantization for low-VRAM GPUs.
- Use `.[all]` on Linux GPU hosts to enable both full-power vLLM and automatic cross-backend OOM fallback to Transformers.

### Development / Unit Testing Only

```bash
python -m pip install -e ".[dev]"
```

### WSL2 Bootstrap

```bash
chmod +x scripts/bootstrap_wsl.sh
./scripts/bootstrap_wsl.sh
source .venv/bin/activate
```

Pass `INSTALL_GPU=0 ./scripts/bootstrap_wsl.sh` for a portable CPU/Transformers WSL2 setup.

---

## Supported Models & YAML Manifests

### Supported Model Sources
- Hugging Face model IDs (e.g., `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `mlx-community/Qwen2.5-3B-Instruct-4bit`)
- Local directories containing valid Hugging Face `.safetensors` weights and `config.json`

### Unsupported Formats
- GGUF files (`.gguf`) and legacy `llama.cpp` options (`--n-gpu-layers`, `--n-ctx`) — rejected at admission
- Raw pickled PyTorch weights (`.bin`, `.pt`) — rejected for safety
- Ollama Modelfile DSL syntax — replaced by declarative YAML manifests (`ForgeAIManifest`)

### ForgeAI YAML Manifests (`src/forgeai/models/manifest.py`)

```yaml
schema_version: "2.0"
source_kind: "huggingface"
name: "qwen-custom"
model: "Qwen/Qwen2.5-7B-Instruct"
revision: "main"
tokenizer_override: null
system_prompt: "You are a helpful, expert AI pair programming assistant."
chat_template: "jinja"
parameters:
  temperature: 0.7
  top_p: 0.95
  top_k: 40
  max_tokens: 2048
  stop: []
engine_settings:
  backend: "auto"                     # auto, vllm, mlx, transformers
  auto_tune: true                     # Automatically adapt unset parameters to hardware
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
  gpu_memory_utilization: 0.85
  enforce_eager: false
  cpu_offload_gb: 0.0
  weight_quantization: "none"         # none, awq, gptq, fp8, bitsandbytes, int4, int8
  trust_remote_code: false
kv_cache:
  dtype: "auto"                       # auto, fp8, turboquant_k8v4, turboquant_4bit_nc
```

---

## Quantization: Model-Weight vs KV-Cache

1. **Model-Weight Quantization** (`engine_settings.weight_quantization`): `none`, `awq`, `gptq`, `fp8`, `bitsandbytes`, `int4`, `int8`. Pre-quantized checkpoints (detected from `config.json` or repo ID) are picked up automatically.
2. **KV-Cache Quantization** (`kv_cache.dtype`, vLLM):
   - `auto`: Preserves native model precision (BF16/FP16), auto-upgrading to `fp8` on Ada/Hopper/Blackwell (CC `>= 8.9`) under tight VRAM when `--auto-tune` is enabled.
   - `fp8`: 8-bit floating-point KV cache (~2x capacity).
   - `turboquant_4bit_nc` & `turboquant_k8v4`: Native TurboQuant presets exposed by pinned `vllm==0.36.0` (experimental/POC-gated; requires NVIDIA CUDA CC `>= 7.5`).

---

## CLI Commands

- `forgeai serve [--host 127.0.0.1] [--port 11434] [--backend auto] [--auto-tune/--no-auto-tune] [--auth]` — Start the hardware-adaptive daemon server
- `forgeai plan <model> [--json] [--gpus N --vram-gb X --ram-gb Y --apple-silicon]` — Preview automatic hardware profiling, tuning decisions, and OOM fallback cascade
- `forgeai doctor [--full]` — Cross-platform hardware, backend, Python, and security diagnostics
- `forgeai pull <model>` — Download and safety-scan model weights into local cache
- `forgeai run <model> [prompt]` — One-shot inference or interactive terminal REPL
- `forgeai create <tag> -f manifest.yaml` — Register a model tag from a YAML manifest
- `forgeai ls` / `forgeai ps` / `forgeai show <model>` / `forgeai stop <model>` / `forgeai rm <model>` — Manage local models and warm engines
- `forgeai benchmark <model> --mode plan|evaluate|execute` — TurboQuant KV-cache benchmark harness

---

## API Reference

Default server address: `http://127.0.0.1:11434`

### Ollama-Compatible & Adaptive Runtime Endpoints (`/api/*`)
1. `POST /api/generate` — Text generation completion (NDJSON streaming)
2. `POST /api/chat` — Chat completion (NDJSON streaming)
3. `POST /api/embed` — Compute text embeddings (supported on vLLM and Transformers)
4. `GET /api/tags` — List registered model tags
5. `GET /api/ps` — List running warm model engines (with active backend & device)
6. `POST /api/show` — Show model manifest details
7. `POST /api/pull` — Pull & safety-scan model weights
8. `DELETE /api/delete` — Delete model registration
9. `POST /api/unload` — Unload a warm engine
10. `GET /api/version` — Server version string
11. `GET /api/hardware` — Live detected hardware profile, tier, and available backends
12. `POST /api/plan` — Compute automatic adaptive execution plan for a model

### OpenAI-Compatible Endpoints (`/v1/*`)
- `GET /v1/models` — List served models
- `GET /v1/models/{model_id}` — Inspect specific model
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (SSE streaming)

### Service Probes & Diagnostics
- `GET /healthz` — Liveness probe
- `GET /readyz` — Readiness probe
- `GET /metrics` — Prometheus metrics

---

## Docker & Container Deployment

ForgeAI 2.1.0 uses the official NVIDIA vLLM base image (`vllm/vllm-openai:v0.36.0`).

> **Security:** the image runs as uid 10001 with auth enabled (`FORGEAI_AUTH_ENABLED=true`), so `FORGEAI_AUTH_SECRET_KEY` (>= 32 bytes) and `FORGEAI_BOOTSTRAP_API_KEY` are required. `forgeai serve` refuses a non-loopback host without auth unless `--insecure-no-auth` is given. See [SECURITY.md](SECURITY.md).

```bash
docker build -t forgeai:2.1.0 .
docker run --gpus all -p 11434:11434 \
  -e FORGEAI_AUTH_SECRET_KEY="$(openssl rand -hex 32)" \
  -e FORGEAI_BOOTSTRAP_API_KEY="$(openssl rand -hex 24)" \
  -v forgeai-data:/data --shm-size=16g forgeai:2.1.0
```

```bash
docker compose up -d
kubectl apply -f k8s/deployment.yaml
```

---

## License

Apache License 2.0
