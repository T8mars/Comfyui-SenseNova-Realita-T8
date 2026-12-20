"""CPU checks against Diffusers' own H3 spatial split, decode and blend."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from diffusers import AutoencoderKLMiniMaxH3

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ComfyUI-SenseNova-Realita"), str(ROOT)]
from realita_native.tiles import decode_tiles


class TileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(42)
            cls.vae = AutoencoderKLMiniMaxH3(
                latent_channels=4, block_out_channels=(4,), layers_per_block=1, norm_num_groups=1,
                spatial_downsample_factors=(2,), temporal_downsample_factors=(2,),
                decoder_num_layers=1, decoder_num_attention_heads=2, decoder_attention_head_dim=8,
                decoder_ffn_mult=2,
            ).eval()
            # The untrained decoder initializes both residual branches to zero.
            block = cls.vae.decoder.transformer_blocks[0]
            block.scale1.fill_(0.25)
            block.scale2.fill_(0.25)
            cls.vae.enable_tiling(8, 12, 2, 4)
            cls.latents = torch.randn(2, 4, 3, 10, 15)

    @torch.inference_mode()
    def test_real_decoder_batches_and_edges(self):
        for latents in (self.latents, self.latents.transpose(-1, -2), self.latents[..., :3, :]):
            with self.subTest(shape=latents.shape):
                expected = self.vae._decode_clip(latents)
                acceleration = set()
                with patch.object(self.vae.decoder, "forward", wraps=self.vae.decoder.forward) as calls:
                    actual = decode_tiles(self.vae, latents, batch_size=5, acceleration=acceleration)
                self.assertEqual(acceleration, {"vae-batch"})
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                if latents is self.latents:
                    # Twelve tiles, two clips per tile. No extra padding of the last batch.
                    self.assertEqual([call.args[0].shape[0] for call in calls.call_args_list], [10, 10, 4])

    @torch.inference_mode()
    def test_smaller_bottom_and_right_tiles(self):
        def split(length, *_):
            return {20: ([0, 6, 12], [10, 10, 8], [4, 4]),
                    30: ([0, 10, 20], [14, 14, 10], [4, 4])}[length]

        with patch.object(self.vae, "_split_tiles", split):
            expected = self.vae._decode_clip(self.latents)
            actual = decode_tiles(self.vae, self.latents)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    @torch.inference_mode()
    def test_native_path_when_batching_unavailable(self):
        fallback = SimpleNamespace(_decode_clip=Mock(return_value=self.latents), use_tiling=True)
        self.assertIs(decode_tiles(fallback, self.latents), self.latents)
        with patch.object(self.vae, "_decode_clip", wraps=self.vae._decode_clip) as native:
            decode_tiles(self.vae, self.latents[..., :4, :6])
            decode_tiles(self.vae, self.latents, batch_size=1)
            with patch.object(self.vae, "use_tiling", False):
                decode_tiles(self.vae, self.latents)
            self.assertEqual(native.call_count, 3)

    @torch.inference_mode()
    def test_late_oom_discards_partial_grid_and_retries_once(self):
        latents = self.latents[:1]
        expected = self.vae._decode_clip(latents)
        original = self.vae.decoder.forward

        def run(batch):
            if calls.call_count == 1:
                return torch.zeros_like(original(batch))
            if calls.call_count == 2:
                raise torch.OutOfMemoryError("second batch")
            return original(batch)

        acceleration = set()
        with patch.object(self.vae.decoder, "forward", side_effect=run) as calls:
            handler = SimpleNamespace(tile_batch=4)
            actual = decode_tiles(self.vae, latents, acceleration=acceleration, handler=handler)
            self.assertEqual(handler.tile_batch, 1)
            self.assertFalse(acceleration)
            self.assertEqual([c.args[0].shape[0] for c in calls.call_args_list], [4, 4] + [1] * 12)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            calls.reset_mock()
            calls.side_effect = original
            decode_tiles(self.vae, latents)
            self.assertEqual(calls.call_count, 3)

    def test_decoder_errors_are_not_hidden(self):
        for error, attempts in ((RuntimeError("cancelled"), 1), (torch.OutOfMemoryError("single tile"), 2)):
            with patch.object(self.vae.decoder, "forward", side_effect=error) as calls:
                with self.assertRaisesRegex(type(error), str(error)):
                    decode_tiles(self.vae, self.latents)
                self.assertEqual(calls.call_count, attempts)


if __name__ == "__main__":
    unittest.main()
