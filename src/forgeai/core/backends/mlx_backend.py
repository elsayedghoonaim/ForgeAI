"""
Native Apple Silicon Metal inference backend powered by MLX (`mlx-lm`).

Delivers zero-copy unified-memory LLM inference on M1/M2/M3/M4/M5 Macs using
standard Hugging Face safetensors checkpoints and MLX quantized repositories.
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
from forgeai.core.backends.transformers_backend import _truncate_at_stop
from forgeai.core.config import BackendType, DevToolSettings

console = Console()


class MLXBackend(BaseBackend):
    """Apple Silicon native Metal backend backed by `mlx-lm`."""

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
        self._abort_events: dict[str, threading.Event] = {}
        self._abort_lock = threading.Lock()
        self._gen_lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        return BackendType.MLX.value

    @property
    def active_device(self) -> str:
        return "mps"

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def supports_concurrency(self) -> bool:
        return False

    async def abort(self, request_id: str) -> None:
        with self._abort_lock:
            ev = self._abort_events.get(request_id)
            if ev is not None:
                ev.set()

    def initialize(self) -> None:
        """Load model and tokenizer into Apple Silicon unified Metal memory."""
        model_id = self.settings.model_path or self.settings.model_name
        if not model_id:
            raise ValueError("A model_name or model_path is required to start the engine.")

        try:
            import mlx_lm
        except ImportError as err:
            raise RuntimeError(
                "MLX backend requires `mlx-lm` on Apple Silicon macOS. "
                "Install with: pip install 'forgeai[mlx]' (or 'forgeai[portable]')"
            ) from err

        tok_cfg: dict[str, Any] = {
            "trust_remote_code": self.settings.trust_remote_code,
        }
        if self.settings.revision:
            tok_cfg["revision"] = self.settings.revision

        self._model, self._tokenizer = mlx_lm.load(model_id, tokenizer_config=tok_cfg)
        self._is_running = True
        if not self._quiet_startup:
            console.print(
                f"[green]OK[/green] Engine initialized: "
                f"[bold]{model_id}[/bold] (backend={self.backend_name}, device=Apple Metal)"
            )

    def build_prompt(self, messages: list[dict[str, str]]) -> str:
        """Render chat messages using the MLX/HF tokenizer's chat template."""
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

    def _make_sampler(self, temperature: float, top_p: float, top_k: int | None) -> Any:
        try:
            from mlx_lm.sample_utils import make_sampler

            kwargs: dict[str, Any] = {
                "temp": max(0.0, float(temperature)),
                "top_p": float(top_p),
            }
            if top_k is not None and top_k > 0:
                kwargs["top_k"] = int(top_k)
            return make_sampler(**kwargs)
        except Exception:
            return None

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        top_k: int | None = None,
    ) -> GenerationResult:
        """Run full text generation using MLX."""
        if not self._is_running or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine is not initialized. Call initialize() first.")

        stats = StreamStats()
        chunks: list[str] = []
        start = time.perf_counter()
        async for delta in self.stream_with_stats(
            prompt,
            stats=stats,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            top_k=top_k,
        ):
            chunks.append(delta)
        elapsed = time.perf_counter() - start
        return GenerationResult(
            text="".join(chunks),
            prompt_tokens=stats.prompt_tokens,
            completion_tokens=stats.completion_tokens,
            total_tokens=stats.total_tokens,
            finish_reason=stats.finish_reason,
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
        """Stream token deltas from `mlx_lm.stream_generate` off-loop with abort support."""
        if not self._is_running or self._model is None or self._tokenizer is None:
            raise RuntimeError("Engine is not initialized. Call initialize() first.")

        import mlx_lm

        effective_max = max_tokens if max_tokens is not None else 512
        abort_event = threading.Event()
        with self._abort_lock:
            self._abort_events[stats.request_id] = abort_event

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        sampler = self._make_sampler(temperature, top_p, top_k)

        def _worker() -> None:
            try:
                with self._gen_lock:
                    gen_kwargs: dict[str, Any] = {"max_tokens": max(1, int(effective_max))}
                    if sampler is not None:
                        gen_kwargs["sampler"] = sampler
                    if hasattr(mlx_lm, "stream_generate"):
                        for response in mlx_lm.stream_generate(
                            self._model,
                            self._tokenizer,
                            prompt=prompt,
                            **gen_kwargs,
                        ):
                            if abort_event.is_set():
                                break
                            p_tok = getattr(response, "prompt_tokens", None)
                            if isinstance(p_tok, int) and p_tok > 0:
                                stats.prompt_tokens = p_tok
                            g_tok = getattr(response, "generation_tokens", None)
                            if isinstance(g_tok, int):
                                stats.completion_tokens = g_tok
                            else:
                                stats.completion_tokens += 1
                            reason = getattr(response, "finish_reason", None)
                            if reason:
                                stats.finish_reason = str(reason)
                            text = getattr(response, "text", None)
                            if text is None and isinstance(response, str):
                                text = response
                            if text:
                                loop.call_soon_threadsafe(queue.put_nowait, ("chunk", str(text)))
                    else:
                        out = mlx_lm.generate(
                            self._model,
                            self._tokenizer,
                            prompt=prompt,
                            max_tokens=max(1, int(effective_max)),
                        )
                        if out:
                            stats.completion_tokens = max(1, len(str(out).split()))
                            loop.call_soon_threadsafe(queue.put_nowait, ("chunk", str(out)))
            except Exception as err:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", err))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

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
                    if len(accumulated) > emitted_len:
                        tail, hit_stop = _truncate_at_stop(accumulated[emitted_len:], stop_seqs)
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

    def shutdown(self) -> None:
        """Release model and clear Apple Silicon Metal memory cache."""
        self._model = None
        self._tokenizer = None
        with contextlib.suppress(Exception):
            gc.collect()
        with contextlib.suppress(Exception):
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        self._is_running = False
        console.print("[yellow]MLX Engine shut down.[/yellow]")
