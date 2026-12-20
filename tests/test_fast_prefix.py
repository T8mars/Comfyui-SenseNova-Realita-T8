"""CPU regression tests for the prefix scheduler and the delayed audio tail."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ComfyUI-SenseNova-Realita"), str(ROOT)]

from realita_native import pipeline
from realita_native.config import AttentionConfig
from realita_native.media import AVSink
from realita_native.models.vae import AudioDecoder, AutoencoderKLMiniMaxH3Audio, VAEHandler
from realita_native.packing import ImageReferenceGeometry, audio_latent_num_frames, video_latent_num_frames
from realita_native.scheduler import H3State, RenoiseScheduler


class TinyHandler(VAEHandler):
    """Use H3's real temporal tiling, replacing only expensive neural calls."""

    def __init__(self, audio_vae):
        self.audio_vae = audio_vae
        self.vae = SimpleNamespace(_blend=lambda a, b, *args, **kwargs: b)
        self.windows = 0

    def create_video_decoder(self, geometry, num_frames):
        decoder = super().create_video_decoder(geometry, num_frames)

        def decode(rows):
            self.windows += 1
            return rows.mean().expand(1, 3, 28, 32, 32)

        decoder._decode_window = decode
        return decoder

    def decode_audio_latents(self, latents):
        return latents[:, 0].unsqueeze(0).repeat_interleave(800, dim=-1) * 0.1


class TinyPipeline(pipeline.SenseNovaRealitaPipeline):
    def __init__(self, mode, audio_vae):
        self.accelerate = mode != "off"
        self.prefetch_kv = True  # Simulate sufficient free memory for KV transfer.
        self.speed_mode = mode
        self.acceleration = set()
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(num_inference_steps=4, attention=AttentionConfig())
        self.transformer = SimpleNamespace(transformer_blocks=[None])
        self.vae = TinyHandler(audio_vae)
        self.clean = []
        self.noisy = []
        self.prompts = []

    def _prefill(self, *args, entry_key, **kwargs):
        if entry_key[0] == "prompt":
            self.prompts.append(entry_key[1])

    def _forward_chunk(self, cache, plan, state, sigma, chunk_index, *, clean, empty_prompt):
        if clean:
            self.clean.append(chunk_index)
        else:
            self.noisy.append((chunk_index, state.video.sum().item(), state.audio.sum().item()))
        return H3State(state.video * 0.1, state.audio * 0.1)


class PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            # Same kernels, dilation, filters and strides as the production
            # decoder, with narrower channels to keep the CPU test small.
            cls.audio_vae = AutoencoderKLMiniMaxH3Audio(
                encoder_dim=2, latent_dim=32, decoder_dim=128,
                latents_mean=[0.0] * 32, latents_std=[1.0] * 32,
            ).eval()

    @staticmethod
    def prepared(planned, task=pipeline.H3Task.ref2va, segments=(0,)):
        count = len(segments) + 1
        target = torch.empty(0)
        reference = None
        if task == pipeline.H3Task.refa2v:
            # A non-hop-aligned waveform also exercises the last encoder pad.
            target = torch.linspace(-0.5, 0.5, round(planned * 32000 / 24) - 400).expand(2, 1, -1)
        elif task == pipeline.H3Task.refa2va:
            reference = torch.zeros(1, 16, 32)
        return pipeline.PreparedInput(
            prompt_embeds=torch.zeros(1, count, 8), tag_blocks=tuple(torch.ones(1) for _ in range(count)),
            geometry=torch.tensor([video_latent_num_frames(planned), 2, 2, audio_latent_num_frames(planned)]),
            references=[ImageReferenceGeometry(2, 2)], clean_reference_video=torch.zeros(1, 1, 96),
            reference_audio=reference, segment_starts=segments, num_frames=planned,
            task=task, target_audio=target,
        )

    def test_interrupted_reference_prefill_cleans_up_cache(self):
        model = TinyPipeline("turbo", self.audio_vae)
        model.prefetch_kv = False
        with (patch.object(pipeline, "KVCache") as cache,
              patch.object(model, "_prefill", side_effect=[None, KeyboardInterrupt()])):
            cache.return_value.prefetched_bytes = 59
            cache.return_value.offloaded_bytes = 74
            with self.assertRaises(KeyboardInterrupt):
                model.generate(self.prepared(73), RenoiseScheduler(), 42)
            self.assertNotIn("prefetch", cache.call_args.kwargs)
            cache.return_value.clear.assert_called_once()
            self.assertEqual(model.prefetched_kv_bytes, 59)
            self.assertEqual(model.offloaded_kv_bytes, 74)

    def render(self, mode, limit, planned=175, *, world_size=1, chunk_noise=False, preview=True,
               task=pipeline.H3Task.ref2va, segments=(0,)):
        model = TinyPipeline(mode, self.audio_vae)
        prepared = self.prepared(planned, task, segments)
        previews = []
        model.preview_chunks = []
        chunks = []

        def publish(path, count):
            previews.append(count)
            model.preview_chunks.append(len(model.noisy) // 4)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "prefix.mp4"
            sink = AVSink(output, 32, 32, limit, publish if preview else None)
            try:
                with (patch.object(pipeline.RUNTIME, "world_size", world_size),
                      patch.object(pipeline, "tqdm"),
                      patch.object(pipeline, "KVCache", wraps=pipeline.KVCache) as cache):
                    model.generate(prepared, RenoiseScheduler(), 42, sink=sink, chunk_noise=chunk_noise,
                                   on_chunk=lambda index, total: chunks.append((index, total)))
                sink.close(True)
            finally:
                sink.close(False)
            self.assertEqual(cache.call_args.kwargs.get("prefetch"), True if model.accelerate and world_size == 1 else None)
            self.assertEqual(model.prefetched_kv_bytes, 0)
            self.assertEqual(model.offloaded_kv_bytes, 0)
            model.preview_warning = sink.preview_warning
            self.assertEqual(sink.writer.frames, limit)
            self.assertEqual(sink.writer.samples, round(32000 * limit / 24))
            with av.open(str(output)) as movie:
                video = [frame.to_ndarray().tobytes() for frame in movie.decode(video=0)]
            with av.open(str(output)) as movie:
                audio = [frame.to_ndarray().tobytes() for frame in movie.decode(audio=0)]
        self.assertEqual(len(video), limit)
        self.assertTrue(audio)
        self.assertEqual(chunks[-1], (len(chunks), len(chunks)))
        return model, (previews, video, audio)

    def test_delayed_audio_skips_only_unused_work(self):
        base, media = self.render("off", 96)
        self.assertEqual(media[0], [17, 34, 51, 68, 85, 96])
        self.assertEqual(base.preview_chunks[0], 3)
        self.assertEqual((len(base.noisy), len(base.clean), base.vae.windows), (32, 8, 7))
        for mode, count in (("auto", 7), ("turbo", 7)):
            with self.subTest(mode=mode):
                model, actual = self.render(mode, 96)
                self.assertEqual(actual, media)
                self.assertEqual(model.noisy, base.noisy[:count * 4])
                self.assertEqual(model.clean, list(range(count - 1)))
                self.assertEqual(model.vae.windows, 6)
                self.assertIn("prefix-stop", model.acceleration)
                self.assertIn("audio-tail", model.acceleration)
                self.assertIn("early-preview", model.acceleration)
                self.assertEqual(model.preview_chunks[0], 2)

    def test_full_render_preview_optional(self):
        base, expected = self.render("off", 73, 73)
        for mode in ("auto", "turbo"):
            for preview in (True, False):
                with self.subTest(mode=mode, preview=preview):
                    model, media = self.render(mode, 73, 73, preview=preview)
                    self.assertEqual(model.noisy, base.noisy)
                    self.assertEqual(model.clean, base.clean)
                    self.assertEqual(media[1:], expected[1:])
                    self.assertEqual(media[0], expected[0] if preview else [])
                    self.assertEqual(model.acceleration, {"early-preview"} if preview else set())

    def test_audio_conditioned_segment_changes_and_full_or_trimmed_output(self):
        for task in (pipeline.H3Task.refa2v, pipeline.H3Task.refa2va):
            for planned, limit in ((73, 73), (175, 96)):
                with self.subTest(task=task, planned=planned, limit=limit):
                    options = dict(task=task, segments=(0, 1, 2))
                    base, expected = self.render("off", limit, planned, **options)
                    model, media = self.render("auto", limit, planned, **options)
                    self.assertEqual(model.prompts, [0, 1, 2])
                    self.assertEqual(model.preview_chunks[0], 2)
                    self.assertEqual(model.noisy, base.noisy[:len(model.noisy)])
                    self.assertEqual("audio-tail" in model.acceleration, limit < planned)
                    self.assertEqual(media, expected)

    def test_preview_write_failure_after_first_clip_preserves_recording(self):
        original = AVSink._write_preview

        def fail_later(sink, pictures, samples):
            if sink.writer.frames > 17:
                raise PermissionError("preview unavailable")
            return original(sink, pictures, samples)

        _, expected = self.render("off", 96)
        with patch.object(AVSink, "_write_preview", fail_later):
            model, media = self.render("auto", 96)
        self.assertEqual(media[0], [17])
        self.assertEqual(model.preview_chunks, [2])
        self.assertIn("preview unavailable", model.preview_warning)
        self.assertEqual(media[1:], expected[1:])

    def test_optional_lookahead_falls_back_and_regular_errors_propagate(self):
        _, expected = self.render("off", 96)
        original = TinyHandler.decode_audio_latents
        attempts = []

        def fail_ahead(handler, latents):
            if not latents[..., -28:].count_nonzero():
                attempts.append(latents.shape[-1])
                raise torch.OutOfMemoryError("optional window")
            return original(handler, latents)

        lowpass = self.audio_vae.decoder.activation_post.downsample.lowpass
        for failure in (patch.object(lowpass, "pad_left", None),
                        patch.object(TinyHandler, "decode_audio_latents", fail_ahead)):
            with failure:
                model, media = self.render("auto", 96)
            self.assertEqual(media, expected)
            self.assertEqual(model.preview_chunks[0], 3)
            self.assertNotIn("early-preview", model.acceleration)
            self.assertNotIn("audio-tail", model.acceleration)
        self.assertEqual(attempts, [85])
        with (patch.object(TinyHandler, "decode_audio_latents", side_effect=torch.OutOfMemoryError("regular")),
              self.assertRaisesRegex(torch.OutOfMemoryError, "regular")):
            self.render("auto", 96)

    def test_end_of_plan_audio_flush_overlap_tail_and_distributed(self):
        for planned, limit, ranks in ((22, 1, 1), (22, 22, 1), (39, 17, 1), (107, 105, 1),
                                      (39, 39, 1), (73, 10, 2)):
            base, expected = self.render("off", limit, planned, world_size=ranks, chunk_noise=True)
            for mode in ("auto", "turbo"):
                with self.subTest(planned=planned, limit=limit, ranks=ranks, mode=mode):
                    model, actual = self.render(mode, limit, planned, world_size=ranks, chunk_noise=True)
                    self.assertEqual(actual, expected)
                    self.assertEqual(model.noisy, base.noisy)
                    self.assertEqual(model.clean, base.clean)
                    if ranks > 1 or planned == limit:
                        self.assertFalse(model.acceleration)
                        self.assertEqual(model.vae.windows, base.vae.windows)

    @torch.inference_mode()
    def test_bigvgan_lookahead_matches_next_window_and_rejects_unsafe_ranges(self):
        handler = VAEHandler.__new__(VAEHandler)
        handler.audio_vae = self.audio_vae
        self.assertEqual(AudioDecoder._required_latents(handler.audio_vae, 22667), 57)
        self.assertEqual(AudioDecoder._required_latents(handler.audio_vae, 128000), 189)
        generator = torch.Generator().manual_seed(5)
        # End of chunk 2 (first preview) and chunk 7 (96-frame prefix).
        for left, emitted, received, samples in ((0, 17, 57, 22667), (119, 159, 199, 128000)):
            reference = AudioDecoder(handler, num_audio_latents=800)
            prefix = AudioDecoder(handler, num_audio_latents=800)
            self.assertEqual(prefix.context_latents, 40)
            retained = torch.randn(2, 32, received - left, generator=generator)
            for decoder in (reference, prefix):
                decoder._buffer_start = left
                decoder._emitted = emitted
                decoder._received = received
                decoder._latents = retained
            next_end = received + 28
            for limit, count in (((received - 27) * 800, next_end), (emitted * 800, next_end),
                                 (samples, received), (samples, 801)):
                self.assertIsNone(prefix.decode_ahead(limit, count))
                self.assertIs(prefix._latents, retained)
            rows = torch.randn(1, 56, 32, generator=generator)
            regular_start, regular = reference.push(rows)[0]
            start, audio = prefix.decode_ahead(samples, next_end)
            self.assertIsNone(prefix.decode_ahead(samples, next_end))
            after, rest = prefix.push(rows)[0]
            self.assertEqual((regular_start, start, after), (emitted * 800, emitted * 800, samples))
            self.assertEqual(audio.shape, (1, 2, samples - start))
            self.assertTrue(torch.equal(torch.cat((audio, rest), dim=-1), regular))
            self.assertTrue(torch.equal(reference._latents, prefix._latents))
            self.assertTrue(torch.isfinite(audio).all())
            self.assertGreater(audio.abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
