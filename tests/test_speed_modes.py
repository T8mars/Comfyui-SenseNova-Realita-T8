"""Engine acceleration controls, memory policy and optional kernel parity."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ComfyUI-SenseNova-Realita"), str(ROOT)]

from realita_native.local import LocalPipeline
from realita_native.models.transformer import _rotate, _apply_rotary_emb, _attention
from realita_native.pipeline import SenseNovaRealitaPipeline
from realita_native.speed import validate_speed_mode


class SpeedTests(unittest.TestCase):
    def pipeline(self):
        pipeline = LocalPipeline.__new__(LocalPipeline)
        pipeline.device = torch.device("cuda")
        pipeline.budget = -1
        pipeline.external_usage = 0
        pipeline.precision = "Q4_0"
        pipeline.initial_free = 19 << 30
        pipeline.dtype = torch.bfloat16
        pipeline.vae = SimpleNamespace()
        cfg = SimpleNamespace(num_attention_heads=56, attention_head_dim=128, num_layers=50)
        pipeline.transformer = SimpleNamespace(config=cfg)
        pipeline.config = SimpleNamespace(attention=SimpleNamespace(
            chunk_size=5, latest_chunk_num=2, audio_latest_chunk_num=7))
        pipeline.interrupt = None
        source = SimpleNamespace(packed={}, packed_bytes=0, fast_weights=True, gguf={"x": True})
        pipeline.video_placement = SimpleNamespace(source=source, blocks=[["x"]])
        return pipeline

    def test_switch_does_not_leak_acceleration_state(self):
        model = self.pipeline()
        model.set_speed_mode("turbo")
        model.acceleration.add("early-preview")
        model.vae.tile_batch = 4
        model.prefetched_kv_bytes = 123
        model.video_placement.source.packed["x"] = 23
        model.video_placement.source.packed_bytes = 5
        model.set_speed_mode("off")
        self.assertFalse(model.accelerate)
        self.assertFalse(model.transformer.acceleration)
        self.assertEqual(model.transformer.speed_mode, "off")
        self.assertEqual(model.vae.tile_batch, 1)
        self.assertEqual(model.prefetched_kv_bytes, 0)
        self.assertFalse(model.video_placement.source.packed)
        for mode in ("fast", None, {}, 1):
            with self.assertRaises(ValueError):
                validate_speed_mode(mode)

    def test_cache_allocation_respects_headroom_and_budget(self):
        model = self.pipeline()
        source = model.video_placement.source
        def allocate(entries, device, limit):
            source.packed_bytes = limit
        source.cache_quantized = Mock(side_effect=allocate)
        model.set_speed_mode("auto")
        plan = SimpleNamespace(rows_per_frame=1008, global_position_ids=torch.empty(800, 3),
                               reference_position_ids=torch.empty(1008, 3), num_chunks=29,
                               prompt_token_tags=[torch.ones(128)])
        with (patch("realita_native.local.device_memory", return_value=(9 << 30, 24 << 30)) as memory,
              patch.object(torch.cuda, "memory_stats", return_value={})):
            self.assertEqual(model.kv_gpu_blocks(plan), 0)
            self.assertEqual(source.packed_bytes, 512 << 20)
            self.assertTrue(model.prefetch_kv)
            self.assertEqual(model.vae.tile_batch, 1)
            self.assertIn("vae-packed", model.acceleration)
            model.kv_gpu_blocks(plan)
            source.cache_quantized.assert_called_once()
            memory.return_value = (3 << 30, 24 << 30)
            model.kv_gpu_blocks(plan)
            self.assertFalse(model.prefetch_kv)
            self.assertEqual(source.packed_bytes, 0)
            memory.return_value = (9 << 30, 24 << 30)
            model.set_speed_mode("off")
            for budget in (0, 4):
                model.budget = budget
                model.set_speed_mode("auto")
                model.kv_gpu_blocks(plan)
                self.assertEqual(source.packed_bytes, 0)
                self.assertEqual(model.prefetch_kv, budget != 0)
        model.budget = -1
        source.cache_quantized.side_effect = torch.OutOfMemoryError()
        self.assertEqual(model._cache_decoder(1 << 30), 0)
        self.assertEqual(source.packed_bytes, 0)

    def test_rotary_cpu_fallback(self):
        x = torch.randn(1, 19, 56, 128).bfloat16()
        c, s = torch.randn(2, 19, 96).bfloat16()
        used = set()
        self.assertTrue(torch.equal(_apply_rotary_emb(x, c, s), _rotate(x, c, s, used)))
        self.assertFalse(used)

    def test_small_canvas_kv_requires_unshared_auto(self):
        model = self.pipeline()
        model.initial_free = 23 << 30
        plan = SimpleNamespace(rows_per_frame=144, global_position_ids=torch.empty(300, 3),
                               reference_position_ids=torch.empty(144, 3), num_chunks=7,
                               prompt_token_tags=[torch.ones(128)])
        model.set_speed_mode("auto")
        with patch("realita_native.local.device_memory",return_value=(8 << 30,24 << 30)), \
             patch.object(torch.cuda,"memory_stats",return_value={}), patch.object(model,"_cache_decoder",return_value=0):
            self.assertGreater(model.kv_gpu_blocks(plan),0)
            self.assertIn("small-canvas-kv",model.acceleration)
            model.initial_free = 20 << 30
            self.assertEqual(model.kv_gpu_blocks(plan),0)
            model.initial_free = 23 << 30
            model.budget = 0
            self.assertEqual(model.kv_gpu_blocks(plan),0)

    def test_q4_decoder_uses_spare_vram_only_on_standard_canvas(self):
        model = self.pipeline()
        model.initial_free = 23 << 30
        source = model.video_placement.source
        def allocate(entries, device, limit):
            source.packed_bytes = min(1296 << 20, limit)
        source.cache_quantized = allocate
        plan = SimpleNamespace(rows_per_frame=1008, global_position_ids=torch.empty(800, 3),
                               reference_position_ids=torch.empty(1008, 3), num_chunks=29,
                               prompt_token_tags=[torch.ones(128)])
        with (patch("realita_native.local.device_memory", return_value=(9 << 30, 24 << 30)),
              patch.object(torch.cuda, "memory_stats", return_value={})):
            for precision, rows, expected in (("Q4_0", 1008, 1296), ("Q4_0", 1600, 512), ("Q8_0", 1008, 512)):
                model.set_speed_mode("off")
                model.set_speed_mode("auto")
                model.precision = precision
                plan.rows_per_frame = rows
                self.assertEqual(model.kv_gpu_blocks(plan), 0)
                self.assertEqual(source.packed_bytes, expected << 20)

    def test_cancel_releases_incomplete_decoder_cache(self):
        model = self.pipeline()
        model.set_speed_mode("auto")
        source = model.video_placement.source
        def allocate(*_):
            source.packed["x"] = torch.empty(1)
            source.packed_bytes = 4
            raise InterruptedError()
        source.cache_quantized = allocate
        with self.assertRaises(InterruptedError):
            model._cache_decoder(1024)
        self.assertEqual(source.packed_bytes, 0)
        self.assertFalse(source.packed)

    def test_reuse_depends_on_pixels_and_audio_content(self):
        pipeline = self.pipeline()
        pipeline.device = torch.device("cpu")
        pipeline.set_speed_mode("off")
        pipeline.set_speed_mode("auto")
        image = Image.new("RGB", (32, 32))
        samples = torch.ones(1, 2, 32)
        with (patch.object(SenseNovaRealitaPipeline, "_encode_reference_images",
                           return_value=(torch.ones(1), ["size"])) as encode_image,
              patch.object(SenseNovaRealitaPipeline, "_encode_reference_audio",
                           return_value=torch.ones(1)) as encode_audio):
            def run():
                pipeline._encode_reference_images([image.copy()])
                pipeline._encode_reference_audio({"ref_audio_array": samples.clone()})
            run()
            run()
            self.assertEqual((encode_image.call_count, encode_audio.call_count), (1, 1))
            self.assertEqual(pipeline.acceleration, {"reference-image", "reference-audio"})
            image.putpixel((23, 4), (127, 2, 9))
            samples[0, 1, 12] = 0
            run()
            self.assertEqual((encode_image.call_count, encode_audio.call_count), (2, 2))
            pipeline.set_speed_mode("off")
            run()
            run()
            self.assertEqual((encode_image.call_count, encode_audio.call_count), (4, 4))
            self.assertIsNone(pipeline._reference_audio)
            self.assertIsNone(pipeline._reference_image)

    def test_turbo_attention_cpu_uses_native_sdpa(self):
        q = torch.randn(1, 3, 33, 32)
        k, v = torch.randn(2, 1, 3, 50, 32)
        layout = SimpleNamespace(speed_mode="turbo", chunk_index=0, acceleration=set())
        self.assertTrue(torch.equal(_attention(q, k, v, layout), torch.nn.functional.scaled_dot_product_attention(q, k, v)))
        self.assertFalse(layout.acceleration)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA test")
    @torch.inference_mode()
    def test_turbo_attention_layout_and_native_fallback(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 required")
        def tensor(n):
            return torch.randn(1, n, 56, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        q, k, v = tensor(537), tensor(1141), tensor(1141)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        layout = SimpleNamespace(speed_mode="auto", chunk_index=0, acceleration=set())
        self.assertTrue(torch.equal(ref, _attention(q, k, v, layout)))
        self.assertFalse(layout.acceleration)
        layout.speed_mode = "turbo"
        result = _attention(q, k, v, layout)
        if "cudnn-attention" in layout.acceleration:
            torch.testing.assert_close(result, ref, atol=0.002, rtol=0.02)
        else:
            self.assertTrue(torch.equal(result, ref))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA test")
    def test_rotary_preserves_both_rounded_products(self):
        try:
            import triton
        except ImportError:
            self.skipTest("Triton not installed")
        from realita_native.quant_kernels import h3_rope
        for length in (1, 173, 5096):
            x = torch.randn((1, length, 56, 128), device="cuda", dtype=torch.bfloat16)
            c, s = torch.randn((2, length, 96), device="cuda", dtype=x.dtype)
            self.assertTrue(torch.equal(h3_rope(x, c, s), _apply_rotary_emb(x, c, s)))
