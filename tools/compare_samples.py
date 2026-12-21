"""Compare independently generated Realita receipts and decoded media."""
from __future__ import annotations

import argparse
import json
import math
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np


def _audio(path, receipt):
    with av.open(str(path)) as f:
        stream = f.streams.audio[0]
        if stream.rate != 32000 or stream.channels != 2:
            raise ValueError(f"Unexpected audio format: {path}")
        chunks = []
        offset = 0
        for frame in f.decode(audio=0):
            if frame.pts is None or frame.pts * frame.time_base * stream.rate != offset:
                raise ValueError(f"Audio timestamp gap at sample {offset}: {path}")
            if not frame.format.is_planar or frame.sample_rate != stream.rate:
                raise ValueError(f"Unexpected decoded audio layout: {path}")
            chunks.append(frame.to_ndarray())
            offset += frame.samples
        if not chunks or offset != receipt["decoded_audio_samples"]:
            raise ValueError(f"Audio does not match receipt: {path}")
        pcm = np.concatenate(chunks, axis=-1)
        if not np.isfinite(pcm).all():
            raise ValueError(f"Non-finite audio: {path}")
        return pcm


def compare(reference, candidate, sample_id, *, allow_precision_change=False):
    a, b = [json.loads((folder / f"{sample_id}.json").read_text("utf-8"))
            for folder in (reference, candidate)]
    for key in ("seed", "sample", "input_sha256", "precision", "frames", "noise_layout"):
        if key == "precision" and allow_precision_change:
            continue
        if a[key] != b[key]:
            raise ValueError(f"{sample_id}: inconsistent {key}")
    files = [folder / f"{sample_id}.mp4" for folder in (reference, candidate)]
    pixels = errors = frames = changed = peak = 0
    with av.open(str(files[0])) as src, av.open(str(files[1])) as dst:
        for f in (src, dst):
            stream = f.streams.video[0]
            if (stream.average_rate != 24 or stream.width != a["sample"]["width"]
                    or stream.height != a["sample"]["height"]):
                raise ValueError(f"{sample_id}: unexpected video format")
        for one, two in zip_longest(src.decode(video=0), dst.decode(video=0)):
            if any(frame is None or frame.pts is None or frame.pts * frame.time_base * 24 != frames
                   for frame in (one, two)):
                raise ValueError(f"{sample_id}: frame count or timestamps differ")
            x, y = (frame.to_ndarray(format="rgb24") for frame in (one, two))
            frames += 1
            pixels += x.size
            if not np.array_equal(x, y):
                changed += 1
                delta = np.abs(x.astype(np.int16) - y)
                peak = max(peak, int(delta.max()))
                errors += int(np.square(delta, dtype=np.int32).sum(dtype=np.int64))
    if frames != a["frames"] or any(frames != receipt["decoded_frames"] for receipt in (a, b)):
        raise ValueError(f"{sample_id}: receipt does not match video")
    left, right = map(_audio, files, (a, b))
    if left.shape != right.shape or left.shape[-1] < round(frames * 32000 / 24):
        raise ValueError(f"{sample_id}: audio length mismatch")
    diff = left.astype(np.float64) - right
    preview_a, preview_b = a.get("first_playable"), b.get("first_playable")
    return dict(sample_id=sample_id, frames=frames, changed_frames=changed, max_rgb_error=peak,
                baseline_precision=a["precision"], candidate_precision=b["precision"],
                rgb_psnr_db=round(10 * math.log10(255**2 * pixels / errors), 3) if errors else None,
                pcm_samples=left.shape[-1], pcm_equal=bool(np.array_equal(left, right)),
                pcm_rmse=float(np.sqrt(np.mean(diff ** 2))), pcm_max_error=float(np.abs(diff).max()),
                baseline_s=a["elapsed"], candidate_s=b["elapsed"], speedup=a["elapsed"] / b["elapsed"],
                baseline_preview_s=preview_a[0] if preview_a else None,
                candidate_preview_s=preview_b[0] if preview_b else None,
                peak_cuda_gib=round(b["peak_cuda_bytes"] / 2**30, 3), acceleration=b.get("acceleration", []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--sample", action="append")
    parser.add_argument("--strict", action="store_true", help="Fail on any decoded RGB or PCM difference")
    parser.add_argument("--allow-precision-change", action="store_true",
                        help="Compare quantization modes while still enforcing the same inputs, seed and frame layout")
    args = parser.parse_args()
    samples = args.sample or sorted(path.stem for path in args.candidate.glob("*.mp4"))
    if not samples:
        parser.error("No candidate videos to compare")
    failed = False
    for sample_id in samples:
        report = compare(args.reference, args.candidate, sample_id, allow_precision_change=args.allow_precision_change)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        failed |= bool(report["changed_frames"] or not report["pcm_equal"])
    if failed and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
