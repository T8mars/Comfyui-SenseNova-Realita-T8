"""Stabilize chroma over time for one continuous, centered portrait shot.

Two-pass, local video filter. The first second sets the baseline. The original
audio is stream-copied. A fixed sampling box and brightness mask work best
with a stationary camera, a dark background and consistent studio lighting.
"""
from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"ComfyUI-SenseNova-Realita" if (ROOT/"ComfyUI-SenseNova-Realita").is_dir() else ROOT))
from realita_native.portrait import FACE, SHOULDERS, adjust, region_offsets, sample


def stabilize(source, output, *, strength=1.0, box=FACE, raw=None):
    source, output = Path(source), Path(output)
    if output.exists() or output.resolve() == source.resolve():
        raise FileExistsError(output)
    if not (0 <= strength <= 1.25 and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("Check the strength and normalized sample rectangle")
    with av.open(str(source)) as f:
        v = f.streams.video[0]
        w, h, rate = v.width, v.height, v.average_rate
        if not rate or min(w,h) < 32 or w%2 or h%2 or v.start_time not in (None, 0):
            raise ValueError("Expected an even-sized, constant-rate Realita MP4 starting at zero")
        if raw is not None:
            raw = Path(raw)
            if not v.frames or raw.stat().st_size != v.frames*w*h*3:
                raise ValueError("Raw frame count mismatch")
            decoded = np.memmap(raw, dtype=np.uint8, mode="r", shape=(v.frames,h,w,3))
        face, lower = [], []
        for i, frame in enumerate(f.decode(video=0)):
            if frame.pts is None or abs(frame.pts * frame.time_base - Fraction(i, 1) / rate) > Fraction(1, 2000):
                raise ValueError("Expected constant-frame-rate video")
            rgb = decoded[i] if raw is not None else frame.to_ndarray(format="rgb24")
            face.append(sample(rgb, box))
            lower.append(sample(rgb, SHOULDERS))
    offsets = region_offsets(face, lower, float(rate), strength)
    with av.open(str(source)) as inp, output.open("xb") as dst:
        with av.open(dst, "w", format="mp4", options={"movie_timescale":"96000"}) as out:
            video = inp.streams.video[0]
            dest = out.add_stream("libx264", rate=rate)
            dest.width, dest.height, dest.pix_fmt = w, h, "yuv420p"
            dest.options = {"crf":"15", "preset":"fast", "threads":"4"}
            for name in ("color_primaries", "color_trc", "colorspace", "color_range"):
                setattr(dest.codec_context, name, getattr(video.codec_context, name))
            out.metadata["comment"] = "AI-generated with SenseNova Realita, temporal chroma stabilization"
            audio = inp.streams.audio[0] if inp.streams.audio else None
            copied = out.add_stream_from_template(audio) if audio else None
            count = 0
            for packet in inp.demux([video, audio] if audio else [video]):
                if packet.stream == audio:
                    if packet.size and packet.dts is not None:
                        packet.stream = copied
                        out.mux(packet)
                    continue
                for frame in packet.decode():
                    if raw is not None:
                        frame = av.VideoFrame.from_ndarray(decoded[count], format="rgb24").reformat(format="yuv420p")
                    rgb = av.VideoFrame.from_ndarray(adjust(frame, offsets[count]), format="yuv420p")
                    rgb.pts, rgb.time_base = count, 1/rate
                    out.mux(dest.encode(rgb))
                    count += 1
            out.mux(dest.encode(None))
            if count != len(offsets):
                raise ValueError("Incomplete output")
    return np.array(face), offsets

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strength", type=float, default=1., help="0 to 1.25")
    parser.add_argument("--box", type=float, nargs=4, default=FACE,
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="Normalized portrait sampling region")
    parser.add_argument("--raw", type=Path, help="Optional pre-encode RGB24 frame dump of this same clip")
    args = parser.parse_args()
    readings, offsets = stabilize(args.source, args.output, strength=args.strength, box=args.box, raw=args.raw)
    print("Frames", len(readings), "peak chroma correction", np.abs(offsets).max(axis=(0,1)), args.output)
