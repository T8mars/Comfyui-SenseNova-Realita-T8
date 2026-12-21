"""Check optional projection packs, CUDA execution, layouts and cache lifecycle."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import torch
from torch import nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ComfyUI-SenseNova-Realita"), str(ROOT)]
from realita_native.tensorpack import FORMATS, PROFILES, PROJECTIONS, folder, overlays, pack_files
from realita_native.tensorcore import PackedLinear, PackedStream, _read
from realita_native.timeline import PRECISIONS
from realita_native.weights import Checkpoint


class QuantizedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "model"

    def test_profiles(self):
        self.assertEqual(overlays("Q4_0"), {})
        self.assertEqual(overlays("Auto"), {})
        self.assertEqual(overlays("Q4_0+INT8_VAE"), {"video_vae": "INT8_ConvRot"})
        self.assertEqual(overlays("NVFP4+INT8_VAE"), {"dit": "NVFP4", "video_vae": "INT8_ConvRot"})
        self.assertTrue(set(PROFILES).issubset(PRECISIONS))

    def test_index_and_truncated_block(self):
        d = folder(self.root, "dit", "NVFP4")
        d.mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            pack_files(self.root, "dit", "NVFP4")
        (d/"index.json").write_text(json.dumps(dict(version=1, component="dit", precision="NVFP4",
                                                  sizes=[1]*50)))
        for i in range(50):
            (d/f"{i:02d}.safetensors").write_bytes(b"1")
        self.assertEqual(len(pack_files(self.root, "dit", "NVFP4")), 50)
        (d/"22.safetensors").write_bytes(b"")
        with self.assertRaises(FileNotFoundError):
            pack_files(self.root, "dit", "NVFP4")

    def test_dtype_and_block_identity(self):
        for mode in FORMATS:
            fp4 = mode == "NVFP4"
            layers = [PackedLinear(nn.Linear(256,128,bias=False), mode, Mock(), set(), False)
                      for _ in PROJECTIONS]
            tensors = {}
            for part in PROJECTIONS:
                tensors[part+".weight"] = torch.zeros((128,128 if fp4 else 256),
                                                      dtype=torch.uint8 if fp4 else torch.int8)
                tensors[part+".scale"] = torch.ones(1 if fp4 else (128,1))
                if fp4:
                    tensors[part+".blocks"] = torch.zeros(128,16,dtype=torch.uint8)
            path = self.root.with_suffix("."+mode)
            save_file(tensors, str(path), metadata={"block":"1","component":"dit","precision":mode})
            rows = _read(path,layers,1)
            self.assertEqual(len(rows),6)
            self.assertEqual(len(rows[0]),3 if fp4 else 2)
            with self.assertRaises(ValueError):
                _read(path,layers,2)

    def test_streamed_weights_released(self):
        transfer = PackedStream(torch.device("cpu"),False)
        transfer.host = [[(torch.ones(1),)]]
        layers = [SimpleNamespace(values=None)]
        transfer.begin(0,layers)
        self.assertEqual(layers[0].values[0].item(),1)
        transfer.end(layers)
        self.assertIsNone(layers[0].values)
        transfer.host[0] = lambda: [(torch.zeros(1),)]
        transfer.begin(0,layers)
        self.assertEqual(layers[0].values[0].item(),0)
        transfer.end(layers)
        transfer.close()
        self.assertFalse(transfer.host)

    def test_nvfp4_padded_rows(self):
        kernels = Mock()
        kernels.quantize_nvfp4.return_value = (torch.zeros(16,128),torch.ones(16,16))
        kernels.scaled_mm_nvfp4.return_value = torch.ones(16,128)
        module = PackedLinear(nn.Linear(256,128,bias=False),"NVFP4",kernels,set(),False)
        module.values = (torch.zeros(128,128),torch.ones(1),torch.ones(128,16))
        y = module(torch.zeros((1,7,256)))
        self.assertEqual(y.shape,(1,7,128))
        self.assertTrue(kernels.quantize_nvfp4.call_args.kwargs["pad_16x"])
        self.assertGreater(kernels.quantize_nvfp4.call_args.args[1].item(),0)

    def test_host_cache_limit_and_bypass(self):
        source = Checkpoint(self.root)
        source.files = dict.fromkeys(["a","b","x.adaln_proj.linear.weight"], "path")
        source.host_limit = 5
        with patch("realita_native.weights.host_cache_limit",return_value=5), patch.object(source,"_open") as load:
            load.return_value.get_tensor.return_value = torch.zeros(4,dtype=torch.uint8)
            for k in ("a","a","b","x.adaln_proj.linear.weight"):
                source._read(k)
            self.assertEqual(load.call_count,3)
            self.assertEqual(source.host_bytes,4)
            self.assertEqual(list(source.host),["a"])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_double_buffer_reuse_on_cuda(self):
        device = torch.device("cuda")
        stream = PackedStream(device, True)
        self.addCleanup(stream.close)
        stream.host = [[(torch.full((512, 256), float(i), pin_memory=True),)] for i in range(5)]
        layers = [SimpleNamespace(values=None)]
        results = []
        for repeat in range(3):
            for i in range(len(stream.host)):
                stream.begin(i, layers)
                results.append(layers[0].values[0].clone())
                stream.end(layers)
        self.assertEqual(len(stream.buffers), 2)
        for i, result in enumerate(results):
            self.assertTrue(torch.all(result == i % 5).item())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_real_cuda_projection_kernels(self):
        if torch.cuda.get_device_capability()[0] < 10:
            self.skipTest("Blackwell required for the combined comparison")
        try:
            from comfy_kitchen.backends import cuda
        except ImportError:
            self.skipTest("optional comfy-kitchen missing")
        if not getattr(cuda, "_EXT_AVAILABLE", False):
            self.skipTest("optional CUDA extension missing")
        gen = torch.Generator(device="cuda").manual_seed(42)
        weight = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
        x = torch.randn((1, 35, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
        reference = torch.nn.functional.linear(x.float(), weight.float())
        for mode, bound in (("INT8_ConvRot", .04), ("NVFP4", .25)):
            layer = PackedLinear(nn.Linear(512, 512, bias=False), mode, cuda, set(), False)
            if mode == "NVFP4":
                scale = (weight.abs().amax().float() / 2688).reshape(1)
                q, blocks = cuda.quantize_nvfp4(weight, scale)
                layer.values = (q, scale, blocks)
            else:
                layer.values = cuda.quantize_int8_convrot_weight(weight, 256)
            actual = layer(x)
            self.assertEqual(actual.shape, reference.shape)
            self.assertIn("DiT " + mode.replace("_", " "), layer.backends)
            self.assertLess(((actual.float()-reference).norm()/reference.norm()).item(), bound)


if __name__ == "__main__":
    unittest.main()
