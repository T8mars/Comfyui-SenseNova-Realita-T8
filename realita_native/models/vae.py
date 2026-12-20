from __future__ import annotations

import math

import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from huggingface_hub.constants import HF_HUB_OFFLINE

from ..packing import (
    PIXEL_MEAN,
    PIXEL_STD,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)


class VAEHandler:
    def __init__(
        self, repo_path: str, device: torch.device, *, revision: str | None = None
    ):
        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(
            repo_path,
            subfolder="vae",
            torch_dtype=torch.float32,
            revision=revision,
            local_files_only=HF_HUB_OFFLINE,
        ).to(device)
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            repo_path,
            subfolder="audio_vae",
            torch_dtype=torch.float32,
            revision=revision,
            local_files_only=HF_HUB_OFFLINE,
        ).to(device)
        if int(self.audio_vae.config.sampling_rate) != 32000:
            raise ValueError("MiniMax-H3 requires a 32 kHz audio VAE")
        self.vae.requires_grad_(False).eval()
        self.audio_vae.requires_grad_(False).eval()

    def video_latents_from_rows(
        self,
        rows: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        latents = unpatchify_video_tokens(
            rows, num_latent_frames, latent_height, latent_width
        )
        mean = torch.tensor(self.vae.config.latents_mean, device=rows.device).view(
            1, -1, 1, 1, 1
        )
        std = torch.tensor(self.vae.config.latents_std, device=rows.device).view(
            1, -1, 1, 1, 1
        )
        return latents * std + mean

    @staticmethod
    def postprocess_video(video: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(PIXEL_MEAN, device=video.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(PIXEL_STD, device=video.device).view(1, -1, 1, 1, 1)
        return (video.float() * std + mean).clamp(0, 1)

    @torch.no_grad()
    def encode_audio_rows(self, stereo_audio: torch.Tensor) -> torch.Tensor:
        latents = self.audio_vae.encode(stereo_audio, return_dict=False)[0].mode()
        latents = latents.float()
        mean = torch.tensor(
            self.audio_vae.config.latents_mean,
            device=latents.device,
            dtype=latents.dtype,
        ).view(1, -1, 1)
        std = torch.tensor(
            self.audio_vae.config.latents_std,
            device=latents.device,
            dtype=latents.dtype,
        ).view(1, -1, 1)
        latents = (latents - mean) / std
        return latents.transpose(1, 2).reshape(1, -1, latents.shape[1])

    def audio_latents_from_rows(
        self, rows: torch.Tensor, num_audio_latents: int
    ) -> torch.Tensor:
        if rows.ndim != 3 or rows.shape[:2] != (1, 2 * num_audio_latents):
            raise ValueError(f"audio rows must be [1,2*T,C], got {tuple(rows.shape)}")
        latents = unpack_audio_tokens(rows[0], num_audio_latents)
        mean = torch.tensor(
            self.audio_vae.config.latents_mean, device=rows.device
        ).view(1, -1, 1)
        std = torch.tensor(self.audio_vae.config.latents_std, device=rows.device).view(
            1, -1, 1
        )
        return latents * std + mean

    def decode_audio_latents(self, latents: torch.Tensor) -> torch.Tensor:
        audio = self.audio_vae.decode(latents, return_dict=False)[0]
        return audio.float().permute(1, 0, 2)

    def create_audio_decoder(self, num_audio_latents: int) -> "AudioDecoder":
        return AudioDecoder(self, num_audio_latents=num_audio_latents)

    def create_video_decoder(
        self, geometry: torch.Tensor, num_frames: int
    ) -> "VideoDecoder":
        return VideoDecoder(self, geometry, num_frames=num_frames)


class CausalAudioEncoder:
    MAX_WINDOW_SECONDS = 15

    def __init__(self, audio_vae, waveform: torch.Tensor):
        if waveform.ndim != 3 or waveform.shape[:2] != (2, 1):
            raise ValueError(
                f"audio waveform must be [2,1,S], got {tuple(waveform.shape)}"
            )
        self.audio_vae = audio_vae
        self.waveform = waveform
        sample_rate = int(audio_vae.config.sampling_rate)
        if sample_rate <= 0 or audio_vae.hop_length <= 0:
            raise ValueError("audio VAE sample rate and hop length must be positive")
        self.max_window_latents = (
            self.MAX_WINDOW_SECONDS * sample_rate // audio_vae.hop_length
        )
        self.committed_latents = 0

    @torch.no_grad()
    def encode_until(self, audio_end: int) -> torch.Tensor:
        if audio_end <= self.committed_latents:
            raise ValueError("audio prefix must advance")
        if audio_end - self.committed_latents > self.max_window_latents:
            raise ValueError("audio increment exceeds the causal encoder window")
        window_start = max(0, audio_end - self.max_window_latents)
        sample_start = window_start * self.audio_vae.hop_length
        sample_end = audio_end * self.audio_vae.hop_length
        window = self.waveform[..., sample_start:sample_end].to(
            device=self.audio_vae.device, dtype=torch.float32).contiguous()
        padding = sample_end - sample_start - window.shape[-1]
        if padding:
            window = torch.nn.functional.pad(window, (0, padding))
        posterior = self.audio_vae.encode(window, return_dict=False)[0]
        latents = posterior.mode().float()
        mean = torch.tensor(
            self.audio_vae.config.latents_mean,
            device=latents.device,
            dtype=latents.dtype,
        ).view(1, -1, 1)
        std = torch.tensor(
            self.audio_vae.config.latents_std,
            device=latents.device,
            dtype=latents.dtype,
        ).view(1, -1, 1)
        latents = (latents - mean) / std
        expected = audio_end - window_start
        if latents.shape[-1] < expected:
            raise RuntimeError("audio VAE returned too few latent frames")
        chunk_start = self.committed_latents - window_start
        chunk = latents[..., chunk_start:expected]
        self.committed_latents = audio_end
        return chunk.transpose(1, 2).reshape(1, -1, chunk.shape[1]).contiguous()


class AudioDecoder:
    def __init__(self, handler: VAEHandler, *, num_audio_latents: int) -> None:
        if num_audio_latents < 1:
            raise ValueError("audio decode length must be positive")
        self.handler = handler
        self.num_audio_latents = num_audio_latents
        self.context_latents = self._context_latents(handler.audio_vae)
        self.hop_length = int(handler.audio_vae.hop_length)
        if self.context_latents < 1 or self.hop_length < 1:
            raise ValueError("audio decoder context and hop length must be positive")
        self._latents: torch.Tensor | None = None
        self._buffer_start = 0
        self._received = 0
        self._emitted = 0
        self._sent_ahead = 0
        self._ahead_disabled = False
        self._finished = False

    @staticmethod
    def _context_latents(audio_vae) -> int:
        decoder = audio_vae.decoder

        def conv_radius(conv, step: float) -> float:
            kernel = int(conv.kernel_size[0])
            dilation = int(getattr(conv, "dilation", (1,))[0])
            return (kernel - 1) * dilation * step / 2

        def activation_radius(activation, step: float) -> float:
            upsample = activation.upsample
            downsample = activation.downsample.lowpass
            ratio = int(upsample.stride)
            return (int(upsample.filter.shape[-1]) - 1) * step / 2 + (
                int(downsample.filter.shape[-1]) - 1
            ) * step / ratio / 2

        radius = conv_radius(decoder.conv_pre, 1.0)
        step = 1.0
        for stage, wrapped in enumerate(decoder.ups):
            upsampler = wrapped[0]
            radius += conv_radius(upsampler, step)
            step /= int(upsampler.stride[0])
            stage_radius = 0.0
            offset = stage * decoder.num_kernels
            for block in decoder.resblocks[offset : offset + decoder.num_kernels]:
                block_radius = 0.0
                for conv1, conv2, act1, act2 in zip(
                    block.convs1,
                    block.convs2,
                    block.activations[::2],
                    block.activations[1::2],
                    strict=True,
                ):
                    block_radius += activation_radius(act1, step)
                    block_radius += conv_radius(conv1, step)
                    block_radius += activation_radius(act2, step)
                    block_radius += conv_radius(conv2, step)
                stage_radius = max(stage_radius, block_radius)
            radius += stage_radius
        radius += activation_radius(decoder.activation_post, step)
        radius += conv_radius(decoder.conv_post, step)
        return math.ceil(radius) + 1

    @staticmethod
    def _required_latents(audio_vae, samples: int) -> int:
        """Back-propagate an exclusive right boundary through H3's BigVGAN.

        A convolution needs its last output's entire kernel. For transposed
        convolutions the last input index is floor((last + padding)/stride).
        SnakeBeta, residual addition and averaging do not mix timesteps.
        """
        def conv(layer, n):
            return (n - 1) * layer.stride[0] - layer.padding[0] + (layer.kernel_size[0] - 1) * layer.dilation[0] + 1

        def activation(layer, n):
            down = layer.downsample.lowpass
            up = layer.upsample
            n = (n - 1) * down.stride - down.pad_left + down.filter.shape[-1]
            # Undo the crop of the transposed output, then its input padding.
            return (n - 1 + up.pad_left) // up.stride + 1 - up.pad

        decoder = audio_vae.decoder
        n = activation(decoder.activation_post, conv(decoder.conv_post, samples))
        for stage in reversed(range(len(decoder.ups))):
            offset = stage * decoder.num_kernels
            needed = n
            for block in decoder.resblocks[offset : offset + decoder.num_kernels]:
                branch = n
                for i in reversed(range(len(block.convs1))):
                    right = activation(block.activations[2*i+1], conv(block.convs2[i], branch))
                    right = activation(block.activations[2*i], conv(block.convs1[i], right))
                    branch = max(branch, right)
                needed = max(needed, branch)
            up = decoder.ups[stage][0]
            n = (needed - 1 + up.padding[0]) // up.stride[0] + 1
        return conv(audio_vae.dec_in_proj, conv(decoder.conv_pre, n))

    def _decode_until(self, end: int) -> tuple[int, torch.Tensor]:
        if self._latents is None or not self._emitted < end <= self._received:
            raise RuntimeError("invalid audio emission range")
        audio = self.handler.decode_audio_latents(self._latents)
        expected = self._latents.shape[-1] * self.hop_length
        if audio.shape[-1] != expected:
            raise RuntimeError("audio VAE decode length mismatch")
        local_start = (self._emitted - self._buffer_start) * self.hop_length
        local_end = (end - self._buffer_start) * self.hop_length
        start_sample = self._emitted * self.hop_length
        output = audio[..., local_start:local_end]
        if self._sent_ahead:
            # Keep every regular window unchanged. Only trim the samples
            # already sent to the muxer when publishing its first clip.
            if self._sent_ahead > output.shape[-1]:
                raise RuntimeError("audio window shorter than its preview")
            output = output[..., self._sent_ahead:]
            start_sample += self._sent_ahead
            self._sent_ahead = 0
        self._emitted = end
        keep_start = max(0, self._emitted - self.context_latents)
        drop = keep_start - self._buffer_start
        if drop:
            self._latents = self._latents[..., drop:]
            self._buffer_start = keep_start
        return start_sample, output

    @torch.no_grad()
    def push(self, rows: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
        if self._finished:
            raise RuntimeError("cannot push after audio decode finished")
        if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[1] % 2:
            raise ValueError("audio rows must be [1,2*T,C]")
        length = rows.shape[1] // 2
        if length < 1 or self._received + length > self.num_audio_latents:
            raise ValueError("invalid audio chunk length")
        latents = self.handler.audio_latents_from_rows(rows, length)
        self._latents = (
            latents
            if self._latents is None
            else torch.cat((self._latents, latents), dim=-1)
        )
        self._received += length
        stable_end = max(0, self._received - self.context_latents)
        return [] if stable_end <= self._emitted else [self._decode_until(stable_end)]

    @torch.no_grad()
    def decode_ahead(self, samples: int, next_received: int) -> tuple[int, torch.Tensor] | None:
        """Publish a prefix only when the requested audio needs no new data.

        Keep the original left context and the next window's exact shape.
        Only latents outside the requested samples' receptive field may be
        replaced with zeros. A failed check leaves regular streaming intact.
        """
        if self._finished or self._latents is None or self._sent_ahead or self._ahead_disabled:
            return None
        end = (samples + self.hop_length - 1) // self.hop_length
        if not (self._emitted < end <= next_received - self.context_latents
                and self._received < next_received <= self.num_audio_latents):
            return None
        audio_vae = self.handler.audio_vae
        if type(audio_vae) is not AutoencoderKLMiniMaxH3Audio:
            return None
        local_end = samples - self._buffer_start * self.hop_length
        try:
            # Only the known H3 graph has the dependency bounds above.
            # Other Diffusers layouts can still use regular streaming.
            from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioBigVGANDecoder
            if type(audio_vae.decoder) is not MiniMaxH3AudioBigVGANDecoder:
                return None
            required = self._required_latents(audio_vae, local_end)
        except (ImportError, AttributeError, IndexError, TypeError, ValueError, ZeroDivisionError):
            self._ahead_disabled = True
            return None
        if required > self._latents.shape[-1]:
            return None
        try:
            padding = self._latents.new_zeros((*self._latents.shape[:-1], next_received - self._received))
            window = torch.cat((self._latents, padding), dim=-1)
            audio = self.handler.decode_audio_latents(window)
        except torch.OutOfMemoryError:
            # No samples or state have been committed. Let the next regular
            # window supply the audio and propagate any error on that path.
            self._ahead_disabled = True
            return None
        if audio.shape[-1] != window.shape[-1] * self.hop_length:
            raise RuntimeError("audio VAE decode length mismatch")
        start = self._emitted * self.hop_length
        self._sent_ahead = samples - start
        return start, audio[..., local_end - self._sent_ahead:local_end]

    @torch.no_grad()
    def finish(self) -> tuple[int, torch.Tensor]:
        if self._finished or self._received != self.num_audio_latents:
            raise RuntimeError("audio decoder did not receive the expected latents")
        self._finished = True
        result = self._decode_until(self.num_audio_latents)
        self._latents = None
        return result


class VideoDecoder:
    def __init__(
        self, handler: VAEHandler, geometry: torch.Tensor, *, num_frames: int
    ) -> None:
        nlf, self.latent_height, self.latent_width, _ = map(int, geometry.tolist())
        if nlf < 7:
            raise ValueError("streaming video decode requires at least 7 latents")
        self.handler = handler
        self.num_latent_frames = nlf
        self.num_frames = num_frames
        self.rows_per_frame = (self.latent_height // 2) * (self.latent_width // 2)
        self.rows: torch.Tensor | None = None
        self.received_latents = 0
        self.pending_overlap: torch.Tensor | None = None
        self.emitted_frames = 0

    def _decode_window(self, rows: torch.Tensor) -> torch.Tensor:
        latents = self.handler.video_latents_from_rows(
            rows, 7, self.latent_height, self.latent_width
        )
        vae = self.handler.vae
        parameter = next(vae.parameters())
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            latents = latents.to(parameter.dtype)
            batch_size = getattr(self.handler, "tile_batch", 1)
            if batch_size > 1:
                from ..tiles import decode_tiles
                decoded = decode_tiles(vae, latents, batch_size, acceleration=self.handler.acceleration,
                                       handler=self.handler)
            else:
                decoded = vae._decode_clip(latents)
        if decoded.shape[2] != 28:
            raise RuntimeError("a 7-latent H3 window must decode to 28 frames")
        return decoded

    @torch.no_grad()
    def push(self, rows: torch.Tensor) -> list[torch.Tensor]:
        if rows.shape[1] % self.rows_per_frame:
            raise ValueError("video rows do not contain complete latent frames")
        self.rows = rows if self.rows is None else torch.cat((self.rows, rows), dim=1)
        self.received_latents += rows.shape[1] // self.rows_per_frame
        if self.received_latents > self.num_latent_frames:
            raise ValueError("received too many video latents")
        outputs = []
        window_rows = 7 * self.rows_per_frame
        stride_rows = 5 * self.rows_per_frame
        while self.rows.shape[1] >= window_rows:
            decoded = self._decode_window(self.rows[:, :window_rows])
            primary = decoded[:, :, 3:20]
            tail = decoded[:, :, 23:28]
            if self.pending_overlap is not None:
                primary = self.handler.vae._blend(
                    self.pending_overlap, primary, 5, dim=-3
                )
            outputs.append(self.handler.postprocess_video(primary))
            # A five-frame view would keep the full 28-frame RGB allocation.
            self.pending_overlap = tail.clone() if getattr(self.handler, "compact_overlap", False) else tail
            self.rows = self.rows[:, stride_rows:]
            self.emitted_frames += primary.shape[2]
        return outputs

    @torch.no_grad()
    def finish(self) -> torch.Tensor:
        if (
            self.rows is None
            or self.received_latents != self.num_latent_frames
            or self.rows.shape[1] != 2 * self.rows_per_frame
            or self.pending_overlap is None
        ):
            raise RuntimeError("video decoder ended in an invalid state")
        tail = self.handler.postprocess_video(self.pending_overlap)
        self.emitted_frames += tail.shape[2]
        if self.emitted_frames != self.num_frames:
            raise RuntimeError(
                f"emitted {self.emitted_frames} frames, expected {self.num_frames}"
            )
        self.pending_overlap = None
        return tail
