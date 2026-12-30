"""
Comprehensive deterministic unit tests for ForgeAI's automatic hardware-adaptive runtime:
- Unified hardware profiler & tier classification (EDGE -> CONSTRAINED -> MEDIUM -> HIGH -> ULTRA)
- AutoRuntimePlanner across weak CPU laptops, Apple Silicon Macs, low-VRAM GPUs, and multi-GPU servers
- Automatic OOM fallback cascade in EngineManager
- Warm EngineKey stability under live memory pressure
- TransformersBackend & MLXBackend lifecycle, security gate, streaming, stop sequences, abort, embeddings
- /api/hardware, /api/plan endpoints (including RBAC) and `forgeai plan` CLI
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
from typer.testing import CliRunner

from forgeai.api.runtime import SharedRuntimeAdapter
from forgeai.api.server import create_app
from forgeai.cli.main import app as cli_app
from forgeai.core.backends.factory import create_backend, resolve_backend_type
from forgeai.core.backends.mlx_backend import MLXBackend
from forgeai.core.backends.transformers_backend import TransformersBackend
from forgeai.core.config import BackendType, DevToolSettings
from forgeai.core.engine import (
    EngineKey,
    EngineManager,
    create_live_admission_estimator,
)
from forgeai.core.planner import AutoRuntimePlanner, inspect_model_spec
from forgeai.core.security import check_transformers_version
from forgeai.models.manifest import ForgeAIManifest
from forgeai.security.auth import AuthManager, Role
from forgeai.utils.hardware import (
    HardwareTier,
    InstalledBackends,
    build_simulated_hardware,
)


class HardwareTierAndPlannerTests(unittest.TestCase):
    """Verify automatic scaling from weak edge devices up to multi-GPU powerhouses."""

    def test_weak_cpu_laptop_auto_selects_lightweight_transformers_cpu(self) -> None:
        hw = build_simulated_hardware(
            os_name="Windows",
            gpus=0,
            ram_gb=8.0,
            free_ram_ratio=0.70,
            cpu_cores=4,
        )
        self.assertEqual(hw.tier, HardwareTier.EDGE)
        self.assertEqual(hw.accelerator_kind, "cpu")

        plan = AutoRuntimePlanner(hardware=hw).plan("Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(plan.backend, BackendType.TRANSFORMERS)
        self.assertEqual(plan.device, "cpu")
        self.assertEqual(plan.tensor_parallel_size, 1)
        self.assertEqual(plan.max_num_seqs, 1)
        self.assertLessEqual(plan.max_model_len, 2048)
        self.assertEqual(plan.cpu_threads, 3)  # 4 physical cores - 1 for event loop
        self.assertTrue(plan.low_cpu_mem_usage)
        self.assertTrue(plan.enforce_eager)

    def test_apple_silicon_auto_selects_mlx_when_installed_and_mps_otherwise(self) -> None:
        hw_mlx = build_simulated_hardware(
            apple_silicon=True,
            ram_gb=16.0,
            cpu_cores=10,
            installed_backends=InstalledBackends(mlx_lm=True, mlx=True, transformers=True, torch=True),
        )
        self.assertEqual(hw_mlx.tier, HardwareTier.CONSTRAINED)
        self.assertEqual(hw_mlx.accelerator_kind, "mps")

        plan_mlx = AutoRuntimePlanner(hardware=hw_mlx).plan("Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(plan_mlx.backend, BackendType.MLX)
        self.assertEqual(plan_mlx.device, "mps")
        self.assertGreaterEqual(len(plan_mlx.fallback_plans), 1)
        self.assertEqual(plan_mlx.fallback_plans[-1].backend, BackendType.TRANSFORMERS)

        # Without mlx-lm installed, automatically falls back to Transformers MPS
        hw_mps = build_simulated_hardware(
            apple_silicon=True,
            ram_gb=32.0,
            cpu_cores=12,
            installed_backends=InstalledBackends(mlx_lm=False, transformers=True, torch=True),
        )
        self.assertEqual(hw_mps.tier, HardwareTier.MEDIUM)
        plan_mps = AutoRuntimePlanner(hardware=hw_mps).plan("Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(plan_mps.backend, BackendType.TRANSFORMERS)
        self.assertEqual(plan_mps.device, "mps")
        self.assertEqual(plan_mps.dtype, "float16")

    def test_constrained_6gb_gpu_uses_low_vram_vllm_with_cpu_offload_and_fallbacks(self) -> None:
        hw = build_simulated_hardware(
            os_name="Linux",
            gpus=1,
            vram_gb_per_gpu=6.0,
            free_vram_ratio=0.90,
            compute_capability=(7, 5),
            ram_gb=16.0,
            free_ram_ratio=0.80,
            installed_backends=InstalledBackends(
                vllm=True, transformers=True, torch=True, accelerate=True, bitsandbytes=True
            ),
        )
        self.assertEqual(hw.tier, HardwareTier.CONSTRAINED)

        # 7B FP16 model (~14 GiB) on a 6 GiB GPU should trigger eager mode, cpu_offload_gb, and fallbacks
        plan = AutoRuntimePlanner(hardware=hw).plan("Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(plan.backend, BackendType.VLLM)
        self.assertTrue(plan.enforce_eager)
        self.assertLessEqual(plan.max_num_seqs, 2)
        self.assertGreater(plan.cpu_offload_gb, 0.0)
        self.assertTrue(plan.enable_chunked_prefill)
        self.assertFalse(plan.enable_prefix_caching)
        self.assertGreaterEqual(len(plan.fallback_plans), 2)
        self.assertEqual(plan.fallback_plans[-1].backend, BackendType.TRANSFORMERS)

    def test_powerhouse_multi_gpu_unleashes_full_vllm_power_automatically(self) -> None:
        hw = build_simulated_hardware(
            os_name="Linux",
            gpus=4,
            vram_gb_per_gpu=80.0,
            free_vram_ratio=0.95,
            compute_capability=(9, 0),
            has_nvlink=True,
            ram_gb=256.0,
            cpu_cores=64,
        )
        self.assertEqual(hw.tier, HardwareTier.ULTRA)

        # Large 70B model -> auto-shards across all 4 GPUs, CUDA graphs ON, max concurrency, long context!
        plan_70b = AutoRuntimePlanner(hardware=hw).plan("meta-llama/Llama-3.1-70B-Instruct")
        self.assertEqual(plan_70b.backend, BackendType.VLLM)
        self.assertEqual(plan_70b.tensor_parallel_size, 4)
        self.assertFalse(plan_70b.enforce_eager)
        self.assertTrue(plan_70b.enable_prefix_caching)
        self.assertTrue(plan_70b.enable_chunked_prefill)
        self.assertEqual(plan_70b.max_num_seqs, 64)
        self.assertGreaterEqual(plan_70b.max_model_len, 16384)
        self.assertGreaterEqual(plan_70b.gpu_memory_utilization, 0.85)
        self.assertEqual(plan_70b.cpu_offload_gb, 0.0)

        # Small 0.6B model on same 4xH100 -> stays on TP=1 to avoid pointless cross-GPU overhead
        plan_tiny = AutoRuntimePlanner(hardware=hw).plan("Qwen/Qwen3-0.6B")
        self.assertEqual(plan_tiny.backend, BackendType.VLLM)
        self.assertEqual(plan_tiny.tensor_parallel_size, 1)
        self.assertFalse(plan_tiny.enforce_eager)

    def test_ada_hopper_tight_vram_auto_upgrades_kv_cache_to_fp8(self) -> None:
        hw = build_simulated_hardware(
            os_name="Linux",
            gpus=1,
            vram_gb_per_gpu=16.0,
            free_vram_ratio=0.92,
            compute_capability=(8, 9),  # RTX 4080 / L4 Ada Lovelace
            ram_gb=32.0,
        )
        # 7B FP16 (~14.5 GiB) leaves tight KV room on 16 GiB GPU -> planner upgrades KV cache to fp8!
        plan = AutoRuntimePlanner(hardware=hw).plan("meta-llama/Meta-Llama-3-8B-Instruct")
        self.assertEqual(plan.backend, BackendType.VLLM)
        self.assertEqual(plan.kv_cache_dtype, "fp8")

    def test_local_config_and_safetensors_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 24,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "hidden_size": 2048,
                        "max_position_embeddings": 16384,
                        "quantization_config": {"quant_method": "awq", "bits": 4},
                    }
                ),
                encoding="utf-8",
            )
            # Create a dummy safetensors file (~2 MB)
            (model_dir / "model.safetensors").write_bytes(b"\x00" * (2 * 1024 * 1024))

            spec = inspect_model_spec(str(model_dir))
            self.assertTrue(spec.from_local_config)
            self.assertEqual(spec.num_layers, 24)
            self.assertEqual(spec.num_kv_heads, 4)
            self.assertEqual(spec.head_dim, 128)
            self.assertEqual(spec.native_max_model_len, 16384)
            self.assertEqual(spec.pre_quantized, "awq")
            self.assertIsNotNone(spec.disk_weights_mb)

    def test_factory_resolves_auto_backend_per_hardware(self) -> None:
        weak_hw = build_simulated_hardware(os_name="Linux", gpus=0, ram_gb=8.0)
        mac_hw = build_simulated_hardware(apple_silicon=True, ram_gb=16.0)
        gpu_hw = build_simulated_hardware(os_name="Linux", gpus=1, vram_gb_per_gpu=24.0)

        s = DevToolSettings(model_name="Qwen/Qwen2.5-3B-Instruct", backend=BackendType.AUTO)
        self.assertEqual(resolve_backend_type(s, hardware=weak_hw), BackendType.TRANSFORMERS)
        self.assertEqual(resolve_backend_type(s, hardware=mac_hw), BackendType.MLX)
        self.assertEqual(resolve_backend_type(s, hardware=gpu_hw), BackendType.VLLM)

        self.assertIsInstance(create_backend(s, hardware=weak_hw), TransformersBackend)
        self.assertIsInstance(create_backend(s, hardware=mac_hw), MLXBackend)


class EngineManagerOOMCascadeTests(unittest.IsolatedAsyncioTestCase):
    """Verify EngineManager automatically downshifts & recovers when a cold load hits OOM."""

    async def test_automatic_oom_fallback_cascade_recovers_seamlessly(self) -> None:
        hw = build_simulated_hardware(
            os_name="Linux",
            gpus=1,
            vram_gb_per_gpu=8.0,
            free_vram_ratio=0.90,
            ram_gb=32.0,
            installed_backends=InstalledBackends(
                vllm=True, transformers=True, torch=True, accelerate=True, bitsandbytes=True
            ),
        )

        attempts: list[tuple[str, bool, int, float]] = []

        class FakeAdaptiveBackend:
            def __init__(self, settings: DevToolSettings, fail_until: int, counter: list[int]) -> None:
                self.settings = settings
                self.backend_name = settings.backend.value
                self.active_device = settings.device
                self._fail_until = fail_until
                self._counter = counter
                self.is_running = False
                self.shutdown_called = False

            def initialize(self) -> None:
                self._counter[0] += 1
                attempts.append(
                    (
                        self.settings.backend.value,
                        self.settings.enforce_eager,
                        self.settings.max_model_len or 0,
                        self.settings.cpu_offload_gb,
                    )
                )
                if self._counter[0] <= self._fail_until:
                    raise RuntimeError("CUDA error: out of memory while allocating KV cache")
                self.is_running = True

            def shutdown(self) -> None:
                self.shutdown_called = True

        counter = [0]

        def fake_create(settings: DevToolSettings, streaming: bool = True, quiet_startup: bool = True) -> Any:
            return FakeAdaptiveBackend(settings, fail_until=2, counter=counter)

        mgr = EngineManager()
        key = EngineKey(
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            backend="vllm",
            max_model_len=4096,
            max_num_seqs=4,
            gpu_memory_utilization=0.85,
            enforce_eager=False,
            auto_tune=True,
        )

        with (
            patch("forgeai.core.planner.detect_hardware", return_value=hw),
            patch("forgeai.core.backends.factory.create_backend", side_effect=fake_create),
        ):
            lease = await mgr.acquire(key)
            self.assertTrue(lease.engine.is_running)
            # First two attempts hit OOM; third attempt in cascade succeeded!
            self.assertEqual(len(attempts), 3)
            # Fallback #1 tightened eager mode & context
            self.assertTrue(attempts[1][1])
            self.assertLessEqual(attempts[1][2], attempts[0][2])
            await mgr.release(key, keep_alive=0)
            await mgr.shutdown()

    async def test_shared_runtime_adapter_keeps_warm_key_stable_while_loaded(self) -> None:
        hw_idle = build_simulated_hardware(os_name="Linux", gpus=1, vram_gb_per_gpu=16.0, free_vram_ratio=0.92)
        hw_busy = build_simulated_hardware(os_name="Linux", gpus=1, vram_gb_per_gpu=16.0, free_vram_ratio=0.10)

        mgr = EngineManager(engine_factory=lambda k: SimpleNamespace(shutdown=lambda: None))
        adapter = SharedRuntimeAdapter(
            engine_manager=mgr,
            model_registry=MagicMock(),
            cache_manager=MagicMock(),
            hardware_profile=hw_idle,
        )
        manifest = ForgeAIManifest(name="qwen:latest", model="Qwen/Qwen2.5-7B-Instruct")
        record = SimpleNamespace(
            ref=SimpleNamespace(full_tag="qwen:latest", digest="sha256:abc"),
            manifest=manifest,
            snapshot_path="",
            size_bytes=0,
        )
        adapter.get_manifest_and_record = lambda tag: (manifest, record)  # type: ignore[method-assign]

        lease, _, _, key_before = await adapter.acquire_lease("qwen:latest")

        # Simulate VRAM now heavily occupied by the loaded model itself
        adapter._hardware_profile = hw_busy
        key_while_loaded = adapter.build_engine_key(manifest, record)
        self.assertEqual(key_before, key_while_loaded)

        await adapter.release_lease(key_before, keep_alive=0)
        await mgr.shutdown()

    def test_live_admission_estimator_checks_memory_fit(self) -> None:
        tiny_hw = build_simulated_hardware(os_name="Linux", gpus=0, ram_gb=4.0, free_ram_ratio=0.50)
        huge_hw = build_simulated_hardware(os_name="Linux", gpus=1, vram_gb_per_gpu=80.0)

        est_tiny = create_live_admission_estimator(hardware_detector=lambda: tiny_hw)
        est_huge = create_live_admission_estimator(hardware_detector=lambda: huge_hw)

        key_70b = EngineKey(repo_id="meta-llama/Llama-3.1-70B-Instruct", auto_tune=False)
        key_1b = EngineKey(repo_id="Qwen/Qwen2.5-0.5B-Instruct", max_model_len=1024, max_num_seqs=1)

        self.assertFalse(est_tiny(key_70b))
        self.assertTrue(est_tiny(key_1b))
        self.assertTrue(est_huge(key_1b))


class TransformersAndMLXBackendTests(unittest.IsolatedAsyncioTestCase):
    """Verify Transformers & MLX backends (security gate, safetensors-only, generate, stream, abort, embed)."""

    def test_transformers_security_gate_blocks_cve_2026_145808(self) -> None:
        old_tf = ModuleType("transformers")
        old_tf.__version__ = "5.19.0"
        with self.assertRaises(RuntimeError) as ctx:
            check_transformers_version(transformers_module=old_tf, announce_success=False)
        self.assertIn("CVE-2026-145808", str(ctx.exception))

        new_tf = ModuleType("transformers")
        new_tf.__version__ = "5.25.0"
        self.assertTrue(check_transformers_version(transformers_module=new_tf, announce_success=False))

    async def test_transformers_backend_lifecycle_generate_and_embed(self) -> None:
        fake_torch = ModuleType("torch")
        fake_torch.float16 = "fp16"
        fake_torch.bfloat16 = "bf16"
        fake_torch.float32 = "fp32"
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
        fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        fake_torch.set_num_threads = MagicMock()

        class _NoOpCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: Any) -> None:
                return None

        fake_torch.inference_mode = lambda: _NoOpCtx()

        captured_load_kwargs: dict[str, Any] = {}

        class FakeTensor:
            def __init__(self, data: list[Any]) -> None:
                self.data = data
                self.shape = (1, len(data[0])) if data and isinstance(data[0], list) else (len(data),)

            def to(self, device: Any) -> FakeTensor:
                return self

            def __getitem__(self, idx: Any) -> Any:
                return self.data[idx]

        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 2

            def __call__(self, prompt: Any, **kwargs: Any) -> dict[str, Any]:
                return {"input_ids": FakeTensor([[10, 11, 12]])}

            def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
                return "Hello world! STOP ignored"

            def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
                return "templated"

        class FakeModel:
            device = "cpu"

            def to(self, device: str) -> FakeModel:
                self.device = device
                return self

            def eval(self) -> FakeModel:
                return self

            def generate(self, **kwargs: Any) -> list[list[int]]:
                return [[10, 11, 12, 20, 21, 22]]

        fake_tf = ModuleType("transformers")
        fake_tf.__version__ = "5.27.1"
        fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTokenizer())

        def fake_from_pretrained(model_id: str, **kwargs: Any) -> FakeModel:
            captured_load_kwargs.update(kwargs)
            return FakeModel()

        fake_tf.AutoModelForCausalLM = SimpleNamespace(from_pretrained=fake_from_pretrained)

        settings = DevToolSettings(
            model_name="Qwen/Qwen2.5-0.5B-Instruct",
            backend=BackendType.TRANSFORMERS,
            device="cpu",
            cpu_threads=4,
        )
        backend = TransformersBackend(settings, quiet_startup=True)

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}):
            backend.initialize()
            self.assertTrue(backend.is_running)
            self.assertEqual(backend.active_device, "cpu")
            # Security & memory invariants
            self.assertTrue(captured_load_kwargs["use_safetensors"])
            self.assertTrue(captured_load_kwargs["low_cpu_mem_usage"])
            fake_torch.set_num_threads.assert_called_once_with(4)

            res = await backend.generate("hi", max_tokens=16, stop=["STOP"])
            self.assertEqual(res.text, "Hello world! ")
            self.assertEqual(res.prompt_tokens, 3)
            self.assertEqual(res.completion_tokens, 3)
            self.assertEqual(res.finish_reason, "stop")

            backend.shutdown()
            self.assertFalse(backend.is_running)

    async def test_mlx_backend_lifecycle_stream_and_stop(self) -> None:
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.clear_cache = MagicMock()
        fake_mlx = ModuleType("mlx")
        fake_mlx.core = fake_mlx_core

        fake_mlx_lm = ModuleType("mlx_lm")

        class FakeTok:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
                return "mlx-prompt"

        fake_mlx_lm.load = lambda model_id, **kw: ("fake-mlx-model", FakeTok())

        def fake_stream_generate(model: Any, tok: Any, prompt: str, **kw: Any) -> Any:
            yield SimpleNamespace(text="Hello ", prompt_tokens=5, generation_tokens=1, finish_reason=None)
            yield SimpleNamespace(text="Apple ", prompt_tokens=5, generation_tokens=2, finish_reason=None)
            yield SimpleNamespace(text="END trailing", prompt_tokens=5, generation_tokens=3, finish_reason="stop")

        fake_mlx_lm.stream_generate = fake_stream_generate

        settings = DevToolSettings(model_name="mlx-community/Qwen2.5-3B-4bit", backend=BackendType.MLX)
        backend = MLXBackend(settings, quiet_startup=True)

        with patch.dict(
            sys.modules,
            {"mlx": fake_mlx, "mlx.core": fake_mlx_core, "mlx_lm": fake_mlx_lm},
        ):
            backend.initialize()
            self.assertTrue(backend.is_running)
            self.assertEqual(backend.backend_name, "mlx")
            self.assertEqual(backend.active_device, "mps")

            res = await backend.generate("hello", max_tokens=32, stop=["END"])
            self.assertEqual(res.text, "Hello Apple ")
            self.assertEqual(res.prompt_tokens, 5)
            self.assertEqual(res.finish_reason, "stop")

            backend.shutdown()
            self.assertFalse(backend.is_running)
            fake_mlx_core.clear_cache.assert_called_once()


class AdaptiveAPIAmdCLITests(unittest.IsolatedAsyncioTestCase):
    """Verify /api/hardware, /api/plan endpoints (with RBAC) and `forgeai plan` CLI."""

    async def test_hardware_and_plan_endpoints_and_rbac(self) -> None:
        hw = build_simulated_hardware(os_name="Linux", gpus=2, vram_gb_per_gpu=24.0, has_nvlink=True)
        mgr = EngineManager(engine_factory=lambda k: SimpleNamespace(shutdown=lambda: None))
        adapter = SharedRuntimeAdapter(
            engine_manager=mgr,
            model_registry=MagicMock(),
            cache_manager=MagicMock(),
            hardware_profile=hw,
        )
        auth = AuthManager(secret_key="a" * 40)
        viewer_key, _ = auth.create_api_key("viewer", Role.VIEWER)
        operator_key, _ = auth.create_api_key("operator", Role.OPERATOR)

        app = create_app(runtime_adapter=adapter, enable_auth=True, auth_manager=auth)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Unauthenticated denied
            r_unauth = await client.get("/api/hardware")
            self.assertEqual(r_unauth.status_code, 401)

            # Viewer lacks 'models' permission -> 403
            r_viewer = await client.get("/api/hardware", headers={"X-API-Key": viewer_key})
            self.assertEqual(r_viewer.status_code, 403)

            # Operator has 'models' permission -> 200
            r_hw = await client.get("/api/hardware", headers={"X-API-Key": operator_key})
            self.assertEqual(r_hw.status_code, 200)
            hw_data = r_hw.json()
            self.assertEqual(hw_data["tier"], "ultra")
            self.assertEqual(hw_data["gpu_summary"]["count"], 2)

            r_plan = await client.post(
                "/api/plan",
                headers={"X-API-Key": operator_key},
                json={"model": "Qwen/Qwen2.5-14B-Instruct"},
            )
            self.assertEqual(r_plan.status_code, 200)
            plan_data = r_plan.json()["plan"]
            self.assertEqual(plan_data["backend"], "vllm")
            self.assertEqual(plan_data["tensor_parallel_size"], 2)

            # GGUF rejected on /api/plan
            r_gguf = await client.post(
                "/api/plan",
                headers={"X-API-Key": operator_key},
                json={"model": "bad-model.gguf"},
            )
            self.assertEqual(r_gguf.status_code, 400)

    def test_cli_plan_command_weak_and_strong_simulation(self) -> None:
        runner = CliRunner()

        res_weak = runner.invoke(
            cli_app,
            ["plan", "Qwen/Qwen2.5-1.5B-Instruct", "--ram-gb", "8", "--json"],
        )
        self.assertEqual(res_weak.exit_code, 0, res_weak.output)
        weak_json = json.loads(res_weak.output)
        self.assertEqual(weak_json["hardware"]["tier"], "edge")
        self.assertEqual(weak_json["plan"]["backend"], "transformers")
        self.assertEqual(weak_json["plan"]["device"], "cpu")

        res_strong = runner.invoke(
            cli_app,
            ["plan", "meta-llama/Llama-3.1-70B-Instruct", "--gpus", "4", "--vram-gb", "80", "--json"],
        )
        self.assertEqual(res_strong.exit_code, 0, res_strong.output)
        strong_json = json.loads(res_strong.output)
        self.assertEqual(strong_json["hardware"]["tier"], "ultra")
        self.assertEqual(strong_json["plan"]["backend"], "vllm")
        self.assertEqual(strong_json["plan"]["tensor_parallel_size"], 4)
        self.assertEqual(strong_json["plan"]["max_num_seqs"], 64)

        res_gguf = runner.invoke(cli_app, ["plan", "legacy.gguf"])
        self.assertEqual(res_gguf.exit_code, 1)


if __name__ == "__main__":
    unittest.main()
