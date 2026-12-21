"""Run matched real renders and measure color drift before and after MP4 encoding."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ComfyUI-SenseNova-Realita" if (ROOT / "ComfyUI-SenseNova-Realita").exists() else ROOT))
from realita_native.config import InputConfig
from realita_native.data import build_batch, load_manifests, ManifestItem
from realita_native.engine import Engine
from realita_native.media import MP4
from realita_native.models.vae import VideoDecoder


def measure(raw, path):
    with av.open(str(path)) as f:
        assert f.streams.video[0].average_rate == 24
        frames = np.stack([fr.to_ndarray(format="rgb24")[::8, ::8].copy() for fr in f.decode(video=0)])
    with av.open(str(path)) as f:
        assert f.streams.audio[0].rate == 32000
        audio = np.concatenate([fr.to_ndarray() for fr in f.decode(audio=0)], axis=-1)
    source = np.stack(raw)
    if source.shape != frames.shape or audio.shape[-1] < round(len(raw)*32000/24) or not np.isfinite(audio).all():
        raise ValueError("invalid output")
    luma = source @ np.array([.299, .587, .114], dtype=np.float32)
    stable = (luma.std(0) <= np.median(luma.std(0))) & (luma.mean(0) > 20) & (luma.mean(0) < 236)
    def stats(rgb):
        signal = rgb[:, :, :, 2].astype(np.float32) - rgb[:, :, :, 0]
        regional = signal[:, stable].mean(axis=1) if stable.any() else None
        return dict(rgb=rgb.mean((1, 2)).round(3).tolist(),
                    blue_minus_red=regional.tolist() if regional is not None else None,
                    shift=float(regional[-5:].mean() - regional[:5].mean()) if regional is not None else None)
    return dict(decoded_frames=len(frames), decoded_audio_samples=audio.shape[-1],
                audio_rms=float(np.sqrt(np.mean(audio**2))), coverage=float(stable.mean()),
                raw_color=stats(source), mp4_color=stats(frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"models/SenseNova-Realita-V1.0")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--precision", action="append", required=True)
    parser.add_argument("--mode", default="auto", choices=("off","auto","turbo"))
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--frames", type=int, default=22)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", action="store_true", help="Keep VAE inputs for a separate color comparison")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = InputConfig(manifests=[args.manifest])
    item = next(r for r in load_manifests(config.manifests) if r.value["sample_id"] == args.sample)
    sample = dict(item.value, width=args.width, height=args.height, output_frames=args.frames)
    batch = build_batch(ManifestItem(sample, item.source, item.index), config,
                        literal_text=sample.get("literal_text", False))
    hashes = {}
    for key in ("reference_image", "audio_path", "ref_audio_path"):
        ref = sample.get(key)
        if ref:
            with (item.source.parent / (ref[0] if isinstance(ref, list) else ref)).open("rb") as f:
                hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
    for precision in args.precision:
        engine = Engine()
        try:
            for rep in range(args.repeats):
                folder = args.out / f"{precision}-{rep}"
                folder.mkdir()
                path = folder / (args.sample + ".mp4")
                raw = []
                original = MP4.append
                def capture(writer, frames, audio):
                    if writer is primary[0] or primary[0] is None:
                        primary[0] = writer
                        raw.extend(f[::8, ::8].copy() for f in frames)
                    return original(writer, frames, audio)
                primary = [None]
                push = VideoDecoder.push
                def capture_latents(decoder, rows):
                    if args.capture and rep == 0:
                        from safetensors.torch import save_file
                        data = {"rows": rows.detach().cpu().contiguous()}
                        save_file(data, str(folder / f"latents-{decoder.received_latents:06d}.safetensors"))
                    return push(decoder, rows)
                print(precision, args.mode, rep, flush=True)
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                preview = []
                with patch.object(MP4, "append", capture), patch.object(VideoDecoder, "push", capture_latents):
                    rec = engine.render(args.model, precision, batch, path, seed=42,
                        resident_gib=-1, output_frames=args.frames, speed_mode=args.mode,
                        fp8_gemm=precision=="FP8", status=lambda s: print(s, flush=True),
                        progress=lambda n,t: print(n, t, round(time.monotonic()-start, 2), flush=True),
                        preview=lambda *_: preview.append(time.monotonic()-start))
                torch.cuda.synchronize()
                rec.update(elapsed=time.monotonic()-start, first_playable=preview[:1], sample=sample,
                           input_sha256=hashes, device=torch.cuda.get_device_name(0),
                           peak_cuda_bytes=torch.cuda.max_memory_allocated())
                rec.update(measure(raw, path))
                if rec["decoded_frames"] != args.frames:
                    raise RuntimeError("frame count mismatch")
                with path.with_suffix(".json").open("x", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=2)
                print("DONE", precision, rep, rec["elapsed"], preview[:1], rec["weight_kernels"],
                      rec["peak_cuda_bytes"]/2**30, rec["raw_color"]["shift"], rec["mp4_color"]["shift"], flush=True)
        finally:
            engine.unload()


if __name__ == "__main__":
    main()
