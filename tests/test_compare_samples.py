"""Check the comparison tool on real H.264/AAC files, including AAC padding."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "ComfyUI-SenseNova-Realita"), str(ROOT)]
from compare_samples import compare
from realita_native.media import MP4


class CompareSamplesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.reference = Path(tmp.name) / "reference"
        self.candidate = Path(tmp.name) / "candidate"
        self.make(self.reference)

    def make(self, path, *, changed=False, seed=42):
        path.mkdir()
        filename = path / "example.mp4"
        n = 22
        image = np.zeros((n, 64, 64, 3), dtype=np.uint8)
        audio = np.zeros((2, round(32000 * n / 24)), dtype=np.float32)
        if changed:
            image[-1] = 255
            audio[:, 2048:4096] = 0.25
        writer = MP4(filename, 64, 64)
        writer.append(image, audio)
        writer.close()
        with av.open(str(filename)) as f:
            decoded = sum(frame.samples for frame in f.decode(audio=0))
        receipt = dict(seed=seed, sample=dict(height=64, width=64), input_sha256={}, precision="Q4_0",
                       frames=n, decoded_frames=n, decoded_audio_samples=decoded, noise_layout="reference",
                       elapsed=12, peak_cuda_bytes=0, first_playable=[])
        (path / "example.json").write_text(json.dumps(receipt), encoding="utf8")

    def test_matching(self):
        self.make(self.candidate)
        report = compare(self.reference, self.candidate, "example")
        self.assertEqual(report["changed_frames"], 0)
        self.assertTrue(report["pcm_equal"])
        self.assertEqual(report["speedup"], 1)
        self.assertIsNone(report["candidate_preview_s"])

    def test_mismatch(self):
        self.make(self.candidate, changed=True)
        report = compare(self.reference, self.candidate, "example")
        self.assertGreater(report["changed_frames"], 0)
        self.assertFalse(report["pcm_equal"])

    def test_different_seed(self):
        self.make(self.candidate, seed=7)
        with self.assertRaisesRegex(ValueError, "inconsistent seed"):
            compare(self.reference, self.candidate, "example")
        with self.assertRaisesRegex(ValueError, "inconsistent seed"):
            compare(self.reference, self.candidate, "example", allow_precision_change=True)

    def test_mixed_precision_requires_explicit_opt_in(self):
        self.make(self.candidate, changed=True)
        path = self.candidate / "example.json"
        data = json.loads(path.read_text("utf8"))
        data["precision"] = "NVFP4+INT8_VAE"
        path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "inconsistent precision"):
            compare(self.reference, self.candidate, "example")
        result = compare(self.reference, self.candidate, "example", allow_precision_change=True)
        self.assertEqual(result["candidate_precision"], data["precision"])
        self.assertGreater(result["changed_frames"], 0)
