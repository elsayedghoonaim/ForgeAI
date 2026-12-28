"""
Portable adaptive PyTorch + Hugging Face Transformers inference backend.

Enables ForgeAI to run smoothly on weaker or non-vLLM devices:
- CPU-only laptops, mini-PCs, Windows/Linux/macOS workstations (with auto thread sizing)
- Apple Silicon Macs via Metal Performance Shaders (MPS) when MLX is unavailable
- Low-VRAM NVIDIA/AMD GPUs with optional bitsandbytes 4-bit/8-bit quantization
  and accelerate hybrid GPU+CPU offloading

Preserves ForgeAI's security model: enforces transformers>=5.25.0 (CVE-2026-145808)
and loads safetensors weights only (use_safetensors=True).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

from rich.console import Console

from forgeai.core.backends.base import BaseBackend, GenerationResult, StreamStats
from forgeai.core.config import BackendType, DevToolSettings, QuantizationType
from forgeai.core.security import check_transformers_version
from forgeai.utils.hardware import detect_hardware

console = Console()


class _AbortStoppingCriteria:
    """Stop generation promptly when an abort event is triggered or stop sequences appear."""

    def __init__(self, abort_event: threading.Event) -> None:
        self._abort_event = abort_event

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        return self._abort_event.is_set()


def _truncate_at_stop(text: str, stop: list[str] | None) -> tuple[str, bool]:
    """Truncate ``text`` at the earliest occurrence of any sequence in ``stop``."""
    if not stop:
        return text, False
    earliest: int | None = None
    for seq in stop:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


class TransformersBackend(BaseBackend):
    """Adaptive PyTorch + Transformers backend for CPU, Apple MPS, and CUDA/hybrid GPUs."""

    def __init__(
        self,
        settings: DevToolSettings,
        *,
        streaming: bool = True,
        quiet_startup: bool = False,
    ) -> None:
        super().__init__(settings)
        self._streaming_enabled = streaming
        self._quiet_startup = quiet_startup
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cpu"
        self._abort_events: dict[str, threading.Event] = {}
        self._abort_lock = threading.Lock()
        self._gen_lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        return BackendType.TRANSFORMERS.value

    @property
    def active_device(self) -> str:
        return self._device

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def supports_concurrency(self) -> bool:
        # PyTorch eager generate is serialized per model instance to bound RAM/VRAM spikes.
        return False

    async def abort(self, request_id: str) -> None:
        """Signal an in-flight generation thread to stop at the next token boundary."""
        with self._abort_lock:
            ev = self._abort_events.get(request_id)
            if ev is not None:
                ev.set()

    def _resolve_device(self, torch_mod: Any) -> str:
        requested = (self.settings.device or "auto").lower().strip()
        if requested == "cpu":
            return "cpu"
        if requested in ("cuda", "rocm"):
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                return "cuda"
            return "cpu"
        if requested == "mps":
            mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
            return "cpu"

        # Auto selection: CUDA/ROCm > Apple MPS > CPU
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_torch_dtype(self, torch_mod: Any, device: str) -> Any:
        dtype_str = (self.settings.dtype or "auto").lower().strip()
        mapping = {
            "float32": torch_mod.float32,
            "fp32": torch_mod.float32,
            "float16": torch_mod.float16,
            "fp16": torch_mod.float16,
            "bfloat16": torch_mod.bfloat16,
            "bf16": torch_mod.bfloat16,
        }
        if dtype_str in mapping:
            return mapping[dtype_str]

        if device == "cuda":
            if hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported():
                return torch_mod.bfloat16
            return torch_mod.float16
        if device == "mps":
            return torch_mod.float16
        # CPU: use bfloat16 on ARM64 / modern hosts when requested, float32 for broadest compatibility
        hw = detect_hardware()
        return torch_mod.bfloat16 if hw.cpu.supports_bf16 else torch_mod.float32

    def _build_quantization_config(self, device: str, torch_mod: Any) -> Any:
        """Build a BitsAndBytesConfig when 4-bit/8-bit quantization is requested on CUDA."""
        quant = self.settings.quantization
        if device != "cuda" or quant not in (
            QuantizationType.INT4,
            QuantizationType.INT8,
            QuantizationType.BITSANDBYTES,
        ):
            return None
        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            return None
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            return None

        if quant == QuantizationType.INT8:
            return BitsAndBytesConfig(load_in_8bit=True)
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_mod.float16,
        )

    def initialize(self) -> None:
        """Load tokenizer and model onto the optimal available device."""
        model_id = self.settings.model_path or self.settings.model_name
        if not model_id:
            raise ValueError("A model_name or model_path is required to start the engine.")

        if self.settings.enforce_version_check:
            check_transformers_version(announce_success=not self._quiet_startup)

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as err:
            raise RuntimeError(
                "Portable Transformers backend requires PyTorch and transformers>=5.25.0. "
                "Install with: pip install 'forgeai[cpu]' (or 'forgeai[portable]')"
            ) from err

        self._device = self._resolve_device(torch)
        if self._device == "cpu":
            threads = self.settings.cpu_threads or detect_hardware().cpu.recommended_threads
            with contextlib.suppress(Exception):
                torch.set_num_threads(max(1, int(threads)))

        torch_dtype = self._resolve_torch_dtype(torch, self._device)
        tok_id = self.settings.tokenizer or model_id
        tok_kwargs: dict[str, Any] = {
            "trust_remote_code": self.settings.trust_remote_code,
        }
        if self.settings.revision:
            tok_kwargs["revision"] = self.settings.revision

        self._tokenizer = AutoTokenizer.from_pretrained(tok_id, **tok_kwargs)
        if getattr(self._tokenizer, "pad_token_id", None) is None and getattr(
            self._tokenizer, "eos_token_id", None
        ) is not None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "low_cpu_mem_usage": True,
            "use_safetensors": True,
            "trust_remote_code": self.settings.trust_remote_code,
        }
        if self.settings.revision:
            load_kwargs["revision"] = self.settings.revision

        bnb_cfg = self._build_quantization_config(self._device, torch)
        use_device_map = False
        if bnb_cfg is not None:
            load_kwargs["quantization_config"] = bnb_cfg
            load_kwargs["device_map"] = "auto"
            use_device_map = True
        elif self._device == "cuda":
            try:
                import accelerate  # noqa: F401

                load_kwargs["device_map"] = "auto"
                use_device_map = True
            except ImportError:
                pass

        try:
            self._model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            # Compatibility if a mock/older wrapper expects torch_dtype instead of dtype
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self._model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

        if not use_device_map and hasattr(self._model, "to"):
            self._model = self._model.to(self._device)
        if hasattr(self._model, "eval"):
            self._model.eval()

        self._is_running = True
        if not self._quiet_startup:
            console.print(
                f"[green]OK[/green] Engine initialized: "
                f"[bold]{model_id}[/bold] "
                f"(backend={self.backend_name}, device={self._device}, dtype={torch_dtype})"
            )

    def build_prompt(self, messages: list[dict[str, str]]) -> str:
        """Render chat messages using the model's Jinja chat template or a safe fallback."""
        if self._tokenizer is not None and hasattr(self._tokenizer, "apply_chat_template"):
            try:
                rendered = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str):
                    return rendered
            except Exception:
                pass

        parts: list[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
            else:
                parts.append(f"User: {content}")
        parts.append("Assistant:")
        return "\n\n".join(parts)

    def _prepare_inputs(self, prompt: str) -> tuple[dict[str, Any], int]:
        max_len = self.settings.max_model_len
        tok_kwargs: dict[str, Any] = {"return_tensors": "pt"}
        if max_len is not None and max_len > 0:
            tok_kwargs["truncation"] = True
            tok_kwargs["max_length"] = max_len
        encoded = self._tokenizer(prompt, **tok_kwargs)
        input_ids = encoded["input_ids"]
        prompt_tokens = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids[0])

        target_device = getattr(self._model, "device", self._device)
        moved: dict[str, Any] = {}
        for k, v in encoded.items():
            moved[k] = v.to(target_device) if hasattr(v, "to") else v
        return moved, prompt_tokens

    def _build_gen_kwargs(
        self,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int | None,
    ) -> dict[str, Any]:
        do_sample = temperature > 0.0
        kwargs: dict[str, Any] = {
            "max_new_tokens": max(1, int(max_tokens)),
            "do_sample": do_sample,
        }
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        eos_id = getattr(self._tokenizer, "eos_token_id", None)
        if pad_id is not None:
            kwargs["pad_token_id"] = pad_id
        elif eos_id is not None:
            kwargs["pad_token_id"] = eos_id
        if eos_id is not None:
            kwargs["eos_token_id"] = eos_id

        if do_sample:
            kwargs["temperature"] = max(1e-5, float(temperature))
            kwargs["top_p"] = float(top_p)
            if top_k is not None and top_k > 0:
                kwargs["top_k"] = int(top_k)
        return kwargs

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        top_k: int | None = None,
    ) -> GenerationResult:
        """Run non-streaming generation off the asyncio event loop."""
        if not self._is_running or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine is not initialized. Call initialize() first.")

        effective_max = max_tokens if max_tokens is not None else 512
        return await asyncio.to_thread(
            self._generate_sync,
            prompt,
            effective_max,
            temperature,
            top_p,
            stop,
            top_k,
        )

    def _generate_sync(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: list[str] | None,
        top_k: int | None,
    ) -> GenerationResult:
        import torch

        start = time.perf_counter()
        with self._gen_lock, torch.inference_mode():
            inputs, prompt_tokens = self._prepare_inputs(prompt)
            gen_kwargs = self._build_gen_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            output_ids = self._model.generate(**inputs, **gen_kwargs)
            seq = output_ids[0]
            new_tokens = seq[prompt_tokens:]
            completion_tokens = len(new_tokens)
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

        text, hit_stop = _truncate_at_stop(text, stop)
        finish_reason = "stop" if hit_stop or completion_tokens < max_tokens else "length"
        elapsed = time.perf_counter() - start
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=finish_reason,
            elapsed_seconds=elapsed,
        )

    async def generate_stream(
        self,
        prompt: str,
        max_tokens: int | None = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[str]:
        async for chunk in self.stream_with_stats(
            prompt,
            stats=StreamStats(),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            top_k=top_k,
        ):
            yield chunk

    async def stream_with_stats(
        self,
        prompt: str,
        *,
        stats: StreamStats,
        max_tokens: int | None = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream token deltas via TextIteratorStreamer with abort & stop-sequence support."""
        if not self._is_running or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine is not initialized. Call initialize() first.")

        import torch
        from transformers import StoppingCriteriaList, TextIteratorStreamer

        effective_max = max_tokens if max_tokens is not None else 512
        abort_event = threading.Event()
        with self._abort_lock:
            self._abort_events[stats.request_id] = abort_event

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _worker() -> None:
            try:
                with self._gen_lock, torch.inference_mode():
                    inputs, prompt_tokens = self._prepare_inputs(prompt)
                    stats.prompt_tokens = prompt_tokens
                    gen_kwargs = self._build_gen_kwargs(
                        max_tokens=effective_max,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                    )
                    gen_kwargs["streamer"] = streamer
                    gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [_AbortStoppingCriteria(abort_event)]  # type: ignore[list-item]
                    )
                    output_ids = self._model.generate(**inputs, **gen_kwargs)
                    seq = output_ids[0]
                    gen_len = max(0, len(seq) - prompt_tokens)
                    stats.completion_tokens = gen_len
                    stats.finish_reason = "length" if gen_len >= effective_max else "stop"
            except Exception as err:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", err))
                with contextlib.suppress(Exception):
                    streamer.end()
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        def _reader() -> None:
            try:
                for text_chunk in streamer:
                    if abort_event.is_set():
                        break
                    if text_chunk:
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", text_chunk))
            except Exception as err:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", err))

        gen_thread = threading.Thread(target=_worker, daemon=True)
        read_thread = threading.Thread(target=_reader, daemon=True)
        gen_thread.start()
        read_thread.start()

        accumulated = ""
        emitted_len = 0
        stop_seqs = [s for s in (stop or []) if s]
        max_stop_len = max((len(s) for s in stop_seqs), default=0)

        try:
            while True:
                kind, payload = await queue.get()
                if kind == "error":
                    raise payload
                if kind == "done":
                    # Flush any buffered tail once generation finishes
                    if len(accumulated) > emitted_len:
                        tail = accumulated[emitted_len:]
                        tail, hit_stop = _truncate_at_stop(tail, stop_seqs)
                        if hit_stop:
                            stats.finish_reason = "stop"
                        if tail:
                            yield tail
                    break
                if kind == "chunk":
                    accumulated += str(payload)
                    if stop_seqs:
                        truncated, hit_stop = _truncate_at_stop(accumulated, stop_seqs)
                        if hit_stop:
                            stats.finish_reason = "stop"
                            abort_event.set()
                            delta = truncated[emitted_len:]
                            if delta:
                                yield delta
                            emitted_len = len(truncated)
                            break
                        safe_end = max(emitted_len, len(accumulated) - max_stop_len + 1)
                        if safe_end > emitted_len:
                            yield accumulated[emitted_len:safe_end]
                            emitted_len = safe_end
                    else:
                        delta = accumulated[emitted_len:]
                        if delta:
                            yield delta
                        emitted_len = len(accumulated)
        finally:
            abort_event.set()
            with self._abort_lock:
                self._abort_events.pop(stats.request_id, None)

    async def embed(self, input_texts: list[str]) -> list[list[float]]:
        """Compute attention-masked mean-pooled embeddings from last hidden states."""
        if not self._is_running or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine is not initialized.")
        return await asyncio.to_thread(self._embed_sync, input_texts)

    def _embed_sync(self, input_texts: list[str]) -> list[list[float]]:
        import torch

        with self._gen_lock, torch.inference_mode():
            tok_kwargs: dict[str, Any] = {
                "return_tensors": "pt",
                "padding": True,
                "truncation": True,
            }
            if self.settings.max_model_len:
                tok_kwargs["max_length"] = self.settings.max_model_len
            encoded = self._tokenizer(input_texts, **tok_kwargs)
            target_device = getattr(self._model, "device", self._device)
            encoded = {k: (v.to(target_device) if hasattr(v, "to") else v) for k, v in encoded.items()}

            base = getattr(self._model, "base_model", self._model)
            outputs = base(**encoded, output_hidden_states=True)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None and getattr(outputs, "hidden_states", None):
                hidden = outputs.hidden_states[-1]
            if hidden is None:
                raise NotImplementedError("Active model did not return hidden states for embeddings.")

            mask = encoded.get("attention_mask")
            if mask is not None:
                mask_exp = mask.unsqueeze(-1).to(hidden.dtype)
                summed = (hidden * mask_exp).sum(dim=1)
                denom = mask_exp.sum(dim=1).clamp(min=1e-9)
                pooled = summed / denom
            else:
                pooled = hidden.mean(dim=1)

            return [[float(x) for x in row] for row in pooled.float().cpu().tolist()]

    def shutdown(self) -> None:
        """Release model and free host/GPU/MPS caches."""
        self._model = None
        self._tokenizer = None
        with contextlib.suppress(Exception):
            gc.collect()
        with contextlib.suppress(Exception):
            import torch

            if hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                mps.empty_cache()
        self._is_running = False
        console.print(f"[yellow]Transformers Engine ({self._device}) shut down.[/yellow]")
