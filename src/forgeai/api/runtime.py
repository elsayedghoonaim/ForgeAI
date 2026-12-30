"""Shared runtime adapter connecting ModelRegistry, CacheManager, AutoRuntimePlanner, and EngineManager."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from forgeai.core.config import BackendType, DevToolSettings
from forgeai.core.engine import EngineKey, EngineLease, EngineManager
from forgeai.core.planner import AutoRuntimePlanner, ExecutionPlan
from forgeai.models.loader import CacheManager, SecureCacheManager
from forgeai.models.manifest import ForgeAIManifest
from forgeai.models.registry import ModelRecord, ModelRegistry, parse_tag
from forgeai.utils.hardware import HardwareProfile, detect_hardware


class SharedRuntimeAdapter:
    """
    Shared runtime adapter binding ModelRegistry, CacheManager, AutoRuntimePlanner,
    and EngineManager. Resolves tags, builds deterministic hardware-adapted EngineKeys,
    and manages lease lifecycle.
    """

    def __init__(
        self,
        engine_manager: EngineManager | None = None,
        model_registry: ModelRegistry | None = None,
        cache_manager: CacheManager | None = None,
        settings: DevToolSettings | None = None,
        hardware_profile: HardwareProfile | None = None,
    ) -> None:
        self.settings = settings or DevToolSettings()
        self.engine_manager = engine_manager or EngineManager(settings=self.settings)
        self.model_registry = model_registry or ModelRegistry()
        self._hardware_profile = hardware_profile
        self._pinned_hardware_profile = hardware_profile is not None

        # API/runtime model acquisition must never use the raw cache primitive.
        # Preserve explicit test/double implementations, while upgrading real
        # CacheManager instances to the fail-closed secure variant.
        self.cache_manager: CacheManager
        if cache_manager is None:
            self.cache_manager = SecureCacheManager()
        elif type(cache_manager) is CacheManager:
            self.cache_manager = SecureCacheManager(
                forgeai_home=cache_manager.forgeai_home,
                hf_home=cache_manager.hf_home,
            )
        else:
            self.cache_manager = cache_manager

        self._key_to_tag: dict[EngineKey, str] = {}
        self._key_to_plan: dict[EngineKey, ExecutionPlan] = {}
        # Maps (repo_id, revision, snapshot_identity) -> active EngineKey so warm requests
        # and unload/stop calls always resolve to the exact loaded key even while the
        # loaded model itself is occupying VRAM/RAM.
        self._identity_to_key: dict[tuple[str, str, str], EngineKey] = {}
        # Keep key metadata maps bounded: drop entries when the engine is unloaded.
        add_listener = getattr(self.engine_manager, "add_unload_listener", None)
        if add_listener is not None:
            add_listener(self._on_engine_unloaded)

    def _on_engine_unloaded(self, key: EngineKey) -> None:
        self._key_to_tag.pop(key, None)
        self._key_to_plan.pop(key, None)
        identity = (key.repo_id, key.revision, key.snapshot_hash)
        if self._identity_to_key.get(identity) == key:
            self._identity_to_key.pop(identity, None)

    def get_hardware_profile(self, *, refresh: bool = False) -> HardwareProfile:
        """Return the baseline/live hardware profile (or pinned profile when injected)."""
        if self._pinned_hardware_profile and self._hardware_profile is not None:
            return self._hardware_profile
        if self._hardware_profile is not None and not refresh:
            return self._hardware_profile
        profile = detect_hardware(refresh=refresh)
        if self._hardware_profile is None:
            self._hardware_profile = profile
        return profile

    def resolve_tag(self, tag: str | None) -> str:
        """Resolve requested model tag to full tag format (name:tag_version)."""
        if not tag or not tag.strip():
            raise ValueError("Model tag cannot be empty.")
        name, version = parse_tag(tag.strip())
        return f"{name}:{version}"

    def get_manifest_and_record(self, tag: str) -> tuple[ForgeAIManifest, ModelRecord]:
        """Resolve tag to manifest and ModelRecord. Raises KeyError if not found.

        The record carries the (cached) parsed manifest, so the manifest file is not re-read.
        """
        resolved_tag = self.resolve_tag(tag)
        try:
            record = self.model_registry.get_record(resolved_tag, cache_manager=self.cache_manager)
        except KeyError:
            if ":" not in tag:
                record = self.model_registry.get_record(
                    f"{tag}:latest", cache_manager=self.cache_manager
                )
            else:
                raise
        manifest = record.manifest
        if manifest is None:  # registries that predate record.manifest
            manifest = self.model_registry.get_manifest(record.ref.full_tag)
        return manifest, record

    def plan_for_manifest(
        self,
        manifest: ForgeAIManifest,
        *,
        hardware: HardwareProfile | None = None,
    ) -> ExecutionPlan:
        """Compute the hardware-adapted ExecutionPlan for ``manifest`` honoring explicit overrides."""
        hw = hardware if hardware is not None else self.get_hardware_profile()
        es = manifest.engine_settings
        es_set: set[str] = set(getattr(es, "model_fields_set", set()) or set())
        settings_set: set[str] = set(getattr(self.settings, "model_fields_set", set()) or set())
        kv_set: set[str] = set(getattr(manifest.kv_cache, "model_fields_set", set()) or set())

        auto_tune = bool(getattr(es, "auto_tune", True) and self.settings.auto_tune)

        # Resolve backend preference: explicit manifest > explicit daemon setting > auto
        manifest_backend = getattr(es, "backend", "auto")
        if "backend" in es_set and manifest_backend != "auto":
            req_backend: BackendType | str = manifest_backend
        elif self.settings.backend != BackendType.AUTO:
            req_backend = self.settings.backend
        else:
            req_backend = BackendType.AUTO

        req_tp: int | None = None
        if "tensor_parallel_size" in es_set:
            req_tp = es.tensor_parallel_size
        elif "tensor_parallel_size" in settings_set and self.settings.tensor_parallel_size > 1:
            req_tp = self.settings.tensor_parallel_size

        req_gpu_util: float | None = None
        if "gpu_memory_utilization" in es_set:
            req_gpu_util = es.gpu_memory_utilization
        elif "gpu_memory_utilization" in settings_set:
            req_gpu_util = self.settings.gpu_memory_utilization

        req_max_len: int | None = self.settings.max_model_len
        req_max_seqs: int | None = (
            self.settings.max_num_seqs if "max_num_seqs" in settings_set else None
        )

        req_kv: str | None = None
        if "dtype" in kv_set:
            req_kv = manifest.kv_cache.dtype
        elif "kv_cache_dtype" in settings_set:
            req_kv = self.settings.kv_cache_dtype

        req_eager: bool | None = None
        if "enforce_eager" in es_set:
            req_eager = es.enforce_eager
        elif "enforce_eager" in settings_set:
            req_eager = self.settings.enforce_eager

        req_quant: str | None = (
            es.weight_quantization
            if ("weight_quantization" in es_set or es.weight_quantization != "none")
            else None
        )
        req_offload: float | None = None
        manifest_offload = float(getattr(es, "cpu_offload_gb", 0.0) or 0.0)
        if "cpu_offload_gb" in es_set and manifest_offload > 0:
            req_offload = manifest_offload
        elif self.settings.cpu_offload_gb > 0:
            req_offload = self.settings.cpu_offload_gb

        repo_id = (
            str(Path(manifest.model).expanduser().resolve())
            if getattr(manifest, "source_kind", "huggingface") == "local_dir"
            else manifest.model
        )

        planner = AutoRuntimePlanner(hardware=hw)
        return planner.plan(
            repo_id,
            requested_backend=req_backend,
            requested_device=self.settings.device,
            requested_tp=req_tp,
            requested_pp=es.pipeline_parallel_size,
            requested_gpu_util=req_gpu_util,
            requested_max_model_len=req_max_len,
            requested_max_num_seqs=req_max_seqs,
            requested_kv_cache_dtype=req_kv,
            requested_weight_quantization=req_quant,
            requested_enforce_eager=req_eager,
            requested_dtype=self.settings.dtype if self.settings.dtype != "auto" else None,
            requested_cpu_offload_gb=req_offload,
            requested_cpu_threads=self.settings.cpu_threads,
            auto_tune=auto_tune,
        )

    def build_engine_key(self, manifest: ForgeAIManifest, record: ModelRecord) -> EngineKey:
        """Construct deterministic EngineKey from manifest, record, and live hardware plan."""
        # The key must not depend on download state (the snapshot path/size changes once the
        # model is pulled), otherwise the same model would be loaded twice. Identity comes
        # from the model id, revision, manifest digest, and hardware-adapted execution plan.
        repo_id = (
            str(Path(manifest.model).expanduser().resolve())
            if getattr(manifest, "source_kind", "huggingface") == "local_dir"
            else manifest.model
        )

        chat_template_digest = (
            hashlib.sha256(manifest.chat_template.encode("utf-8")).hexdigest()
            if manifest.chat_template
            else ""
        )

        snapshot_identity = hashlib.sha256(
            f"{manifest.model}:{manifest.revision}:{record.ref.digest}".encode()
        ).hexdigest()

        identity = (repo_id, manifest.revision, snapshot_identity)
        existing_key = self._identity_to_key.get(identity)
        if existing_key is not None:
            return existing_key

        auto_tune = bool(
            getattr(manifest.engine_settings, "auto_tune", True) and self.settings.auto_tune
        )

        if auto_tune:
            plan = self.plan_for_manifest(manifest)
            device_id = (
                f"{plan.device}:0" if plan.device in ("cuda", "rocm") else plan.device
            )
            key = EngineKey(
                repo_id=repo_id,
                snapshot_hash=snapshot_identity,
                revision=manifest.revision,
                tokenizer=manifest.tokenizer_override or "",
                tokenizer_revision="",
                chat_template_digest=chat_template_digest,
                tensor_parallel_size=plan.tensor_parallel_size,
                pipeline_parallel_size=plan.pipeline_parallel_size,
                max_model_len=plan.max_model_len,
                max_num_seqs=plan.max_num_seqs,
                dtype=plan.dtype,
                weight_quantization=plan.weight_quantization,
                kv_cache_dtype=plan.kv_cache_dtype,
                gpu_memory_utilization=plan.gpu_memory_utilization,
                enforce_eager=plan.enforce_eager,
                trust_remote_code=manifest.engine_settings.trust_remote_code,
                device_runtime_id=device_id,
                backend=plan.backend.value,
                cpu_offload_gb=plan.cpu_offload_gb,
                enable_prefix_caching=plan.enable_prefix_caching,
                enable_chunked_prefill=plan.enable_chunked_prefill,
                cpu_threads=plan.cpu_threads,
                auto_tune=True,
            )
            self._key_to_plan[key] = plan
            return key

        manifest_backend = getattr(manifest.engine_settings, "backend", "auto")
        effective_backend = (
            manifest_backend
            if manifest_backend != "auto"
            else self.settings.backend.value
        )
        return EngineKey(
            repo_id=repo_id,
            snapshot_hash=snapshot_identity,
            revision=manifest.revision,
            tokenizer=manifest.tokenizer_override or "",
            tokenizer_revision="",
            chat_template_digest=chat_template_digest,
            tensor_parallel_size=manifest.engine_settings.tensor_parallel_size,
            pipeline_parallel_size=manifest.engine_settings.pipeline_parallel_size,
            max_model_len=self.settings.max_model_len or 8192,
            max_num_seqs=self.settings.max_num_seqs,
            dtype=self.settings.dtype,
            weight_quantization=manifest.engine_settings.weight_quantization,
            kv_cache_dtype=manifest.kv_cache.dtype,
            gpu_memory_utilization=manifest.engine_settings.gpu_memory_utilization,
            enforce_eager=manifest.engine_settings.enforce_eager,
            trust_remote_code=manifest.engine_settings.trust_remote_code,
            device_runtime_id="cuda:0",
            backend=effective_backend,
            cpu_offload_gb=float(getattr(manifest.engine_settings, "cpu_offload_gb", 0.0) or 0.0),
            enable_prefix_caching=self.settings.enable_prefix_caching,
            enable_chunked_prefill=self.settings.enable_chunked_prefill,
            cpu_threads=self.settings.cpu_threads,
            auto_tune=False,
        )

    def get_engine_key_for_tag(
        self, tag: str
    ) -> tuple[EngineKey, ForgeAIManifest, ModelRecord]:
        """Resolve public tag and build its exact EngineKey."""
        manifest, record = self.get_manifest_and_record(tag)
        key = self.build_engine_key(manifest, record)
        return key, manifest, record

    def get_public_tag_for_key(self, key: EngineKey) -> str:
        """Return public tag registered for key, or key.repo_id if unmapped."""
        return self._key_to_tag.get(key, key.repo_id)

    def get_plan_for_key(self, key: EngineKey) -> ExecutionPlan | None:
        """Return the cached ExecutionPlan associated with ``key``, if any."""
        return self._key_to_plan.get(key)

    async def acquire_lease(
        self, tag: str, keep_alive: Any = None
    ) -> tuple[EngineLease, ForgeAIManifest, ModelRecord, EngineKey]:
        """Pre-acquire an engine lease before returning HTTP responses."""
        key, manifest, record = await asyncio.to_thread(self.get_engine_key_for_tag, tag)
        lease = await self.engine_manager.acquire(key, keep_alive=keep_alive)
        self._key_to_tag[key] = record.ref.full_tag
        self._identity_to_key[(key.repo_id, key.revision, key.snapshot_hash)] = key
        return lease, manifest, record, key

    async def release_lease(self, key: EngineKey, keep_alive: Any = None) -> None:
        """Release engine lease reference."""
        await self.engine_manager.release(key, keep_alive=keep_alive)

    @asynccontextmanager
    async def acquire(
        self, tag: str, keep_alive: Any = None
    ) -> AsyncIterator[tuple[EngineLease, ForgeAIManifest, ModelRecord, EngineKey]]:
        """Async context manager acquiring and releasing an engine lease."""
        lease, manifest, record, key = await self.acquire_lease(tag, keep_alive=keep_alive)
        try:
            yield lease, manifest, record, key
        finally:
            await self.release_lease(key, keep_alive=keep_alive)
