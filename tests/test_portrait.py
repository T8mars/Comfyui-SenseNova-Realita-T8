"""Portrait color correction, legacy output and preview coverage."""
import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"ComfyUI-SenseNova-Realita"), str(ROOT), str(ROOT/"tools")]
from realita_native.media import AVSink
from realita_native.portrait import PortraitStabilizer, adjust, validate_skin_settings
from stabilize_portrait import stabilize


def scene():
    rgb = np.full((73, 96, 128, 3), [16, 50, 66], dtype=np.uint8)
    rgb[:, 10:94, 40:90] = (195, 198, 205)
    rgb[34:, 10:94, 40:90] = (185, 196, 219)
    return rgb


def inspect(path):
    with av.open(str(path)) as f:
        pictures = np.stack([frm.to_ndarray(format="rgb24") for frm in f.decode(video=0)])
    with av.open(str(path)) as f:
        audio = np.concatenate([frm.to_ndarray() for frm in f.decode(audio=0)], axis=-1)
    cheek = pictures[:, 20:50, 54:75].astype(float)
    return (cheek[..., 2] - cheek[..., 0]).mean((1, 2)), audio


class PortraitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bounds(self):
        for toggle, value in [(1, 1.), (False, True), (True, -1), (True, 1.5),
                              (True, float("nan")), (True, float("inf")), (True, "1")]:
            with self.assertRaises(ValueError):
                validate_skin_settings(toggle, value)
        validate_skin_settings(True, 0)
        validate_skin_settings(False, 1.25)

    def test_no_anchor_short_and_missing_data(self):
        bad = np.zeros((34, 96, 128, 3), np.uint8)
        portrait = PortraitStabilizer(1.)
        self.assertIs(portrait.process(bad), bad)
        self.assertTrue(portrait.report()["skin_warning"])
        short = PortraitStabilizer(1.)
        short.process(scene()[:17])
        self.assertTrue(short.report()["skin_warning"])
        value = PortraitStabilizer(1.)
        value.process(scene()[:34])
        self.assertIs(value.process(bad), bad)
        self.assertEqual(value.skipped, 34)
        self.assertEqual(len(value.anchor), 24)
        self.assertLessEqual(len(value.history), 6)

    def test_luma_and_dark_background_are_preserved(self):
        frame = av.VideoFrame.from_ndarray(scene()[-1], format="rgb24").reformat(format="yuv420p")
        raw = frame.to_ndarray()
        result = adjust(frame, np.array([[-22., 2.], [-18., 1.]]))
        np.testing.assert_array_equal(raw[:96], result[:96])
        np.testing.assert_array_equal(raw[96:].reshape(2,48,64)[:,:,:12],
                                      result[96:].reshape(2,48,64)[:,:,:12])
        self.assertTrue(np.any(raw[96:] != result[96:]))

    def render(self, name, strength):
        path = self.root/name
        rgb = scene()
        profile = PortraitStabilizer(strength) if strength is not None else None
        previews = []
        sink = AVSink(path, 128, 96, len(rgb), lambda p, n: previews.append((p, n)), portrait=profile)
        samples = torch.sin(torch.arange(round(len(rgb)*32000/24))*.05).repeat(1,2,1)*.15
        for start in range(0, len(rgb), 17):
            frames = torch.tensor(rgb[start:start+17]).permute(3,0,1,2).float().unsqueeze(0)/255
            a, b = [round(t*32000/24) for t in (start, start+frames.shape[2])]
            sink.push([frames], [(a, samples[:,:,a:b])])
        self.assertTrue(sink.complete)
        sink.close(True)
        self.assertEqual([n for _, n in previews], [17, 34, 51, 68, 73])
        self.assertEqual(sum(len(inspect(p)[0]) for p,_ in previews), 73)
        return path, previews

    def test_streaming_and_original_audio(self):
        normal, _ = self.render("before.mp4", None)
        disabled, _ = self.render("disabled.mp4", 0)
        fixed, previews = self.render("enabled.mp4", 1.)
        a, pcm = inspect(normal)
        b, sound = inspect(fixed)
        c, zero = inspect(disabled)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(pcm, zero)
        np.testing.assert_array_equal(pcm, sound)
        np.testing.assert_allclose(a[:24], b[:24], atol=2)
        self.assertGreater(a[-1]-a[0], 18)
        self.assertLess(abs(b[-1]-b[0]), 5)
        self.assertLess(abs(inspect(previews[-1][0])[0][-1]-b[-1]), 3)

    def test_existing_clip_and_no_overwrite(self):
        source, _ = self.render("source.mp4", None)
        target = self.root/"copy.mp4"
        stabilize(source, target)
        a, pcm = inspect(source)
        b, corrected = inspect(target)
        np.testing.assert_array_equal(pcm, corrected)
        self.assertEqual(len(a), len(b))
        self.assertLess(abs(b[-1]-b[0]), 5)
        for existing in (source, target):
            with self.assertRaises(FileExistsError):
                stabilize(source, existing)
