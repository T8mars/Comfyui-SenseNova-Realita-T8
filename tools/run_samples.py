"""Run real checkpoint smoke tests or an unmodified upstream manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ComfyUI-SenseNova-Realita" if (ROOT / "ComfyUI-SenseNova-Realita").is_dir() else ROOT))
from realita_native.speed import SPEED_MODES
from realita_native.timeline import PRECISIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT/"models/SenseNova-Realita-V1.0")
    parser.add_argument("--manifest", type=Path, default=ROOT/".research/upstream/examples/examples.json")
    parser.add_argument("--precision", choices=PRECISIONS, default="Q4_0",
                        help="INT8_ConvRot, NVFP4 and +INT8_VAE require local overlays (tools/convert_realita.py)")
    parser.add_argument("--sample", action="append")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--smoke", action="store_true", help="One real 22-frame input per mode at small resolution")
    length.add_argument("--all-short", action="store_true", help="Render a real 22-frame excerpt of each selected input")
    parser.add_argument("--original-canvas",action="store_true",help="Retain the official resolution on short excerpts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resident-gib",type=float,default=None, help="DiT weight budget in GiB. -1 auto, 0 streamed")
    parser.add_argument("--speed-mode", choices=SPEED_MODES, default="auto",
                        help="auto: preserve sampling and quality, off: reference path, turbo: experimental acceleration")
    parser.add_argument("--standard-weights",action="store_true",help="Disable fused GGUF decoding for comparison")
    parser.add_argument("--fp8-gemm",action="store_true",help="Enable experimental FP8 activation quantization")
    parser.add_argument("--skin-stabilization", action="store_true",
                        help="Stabilize chroma for a centered portrait against a dark background")
    parser.add_argument("--skin-strength", type=float, default=1.0,
                        help="Strength for --skin-stabilization, 0 to 1.25 (default 1)")
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if not 0 <= args.skin_strength <= 1.25:
        parser.error("--skin-strength must be between 0 and 1.25")
    if args.resident_gib is None:
        args.resident_gib = 0 if args.speed_mode == "off" else -1
    import av
    import torch
    from realita_native.config import InputConfig
    from realita_native.data import build_batch, load_manifests, ManifestItem
    from realita_native.engine import Engine
    args.out.mkdir(parents=True,exist_ok=True)
    config=InputConfig(manifests=[args.manifest])
    engine=Engine()
    seen=set()
    try:
        for item in load_manifests(config.manifests):
            sample=dict(item.value)
            if args.sample and sample["sample_id"] not in args.sample:
                continue
            if args.smoke or args.all_short:
                if args.smoke and sample["task"] in seen:
                    continue
                seen.add(sample["task"])
                w,h=(320,192) if sample["width"]>=sample["height"] else (192,320)
                if args.original_canvas:
                    w,h=sample["width"],sample["height"]
                sample.update(width=w,height=h,segments=[dict(sample["segments"][0],end_frame=21)],fps=24)
                sample.pop("output_frames",None)
            key=sample["sample_id"]
            print("SAMPLE",key,sample["task"],flush=True)
            begin=time.perf_counter()
            batch=build_batch(ManifestItem(sample,item.source,item.index),config)
            steps=[]; first_playable=[]
            def progress(n,total):
                torch.cuda.synchronize()
                steps.append(time.perf_counter()-begin)
                print(f"{key}: {n}/{total} chunks in {steps[-1]:.2f}s",flush=True)
            def clip(path,n):
                if not first_playable:
                    first_playable.append(time.perf_counter()-begin)
            torch.cuda.reset_peak_memory_stats()
            receipt=engine.render(args.model,args.precision,batch,args.out/(key+".mp4"),
                resident_gib=args.resident_gib,seed=args.seed,output_frames=sample.get("output_frames",0),
                status=lambda s:print(s,flush=True),progress=progress,preview=clip,
                fast_weights=not args.standard_weights, fp8_gemm=args.fp8_gemm, speed_mode=args.speed_mode,
                skin_stabilization=args.skin_stabilization, skin_strength=args.skin_strength)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-begin
            with av.open(receipt["path"]) as f:
                video=f.streams.video[0]
                rate=float(video.average_rate)
                frames=sum(1 for _ in f.decode(video=0))
            with av.open(receipt["path"]) as f:
                audio=f.streams.audio[0]
                sr=audio.rate
                audio_samples=sum(x.samples for x in f.decode(audio=0))
            if frames!=receipt["frames"] or rate!=24 or sr!=32000 or audio_samples<=0:
                raise RuntimeError("Saved AV stream failed structural validation")
            intervals=[b-a for a,b in zip(steps,steps[1:-1])]
            hashes={}
            for field in ("reference_image","audio_path","ref_audio_path"):
                ref=sample.get(field)
                if ref:
                    path=item.source.parent/(ref[0] if isinstance(ref,list) else ref)
                    with path.open("rb") as source:
                        hashes[field]=hashlib.file_digest(source,"sha256").hexdigest()
            receipt.update(elapsed=elapsed,chunk_ends=steps,first_playable=first_playable,
                rtf=elapsed/(frames/24),peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                device=torch.cuda.get_device_name(0),torch=torch.__version__,sample=sample,
                requested_resident_gib=args.resident_gib,input_sha256=hashes,
                steady_fps=17/statistics.mean(intervals) if intervals else None,
                steady_chunk_p50=statistics.median(intervals) if intervals else None,
                steady_chunk_p95=sorted(intervals)[math.ceil(.95*len(intervals))-1] if intervals else None,
                decoded_frames=frames,decoded_audio_samples=audio_samples)
            (args.out/(key+".json")).write_text(json.dumps(receipt,indent=2,ensure_ascii=False),"utf-8")
            print("SAVED",key,receipt["frames"],"frames",flush=True)
            if args.skin_stabilization:
                print("SKIN", receipt["skin_adjusted_frames"], "frames", receipt["skin_warning"] or "", flush=True)
            print("SPEED", receipt["speed_mode"], ", ".join(receipt["acceleration"]) or "-",
                  f"elapsed={elapsed:.2f}s",
                  f"first_playable={first_playable[0]:.2f}s" if first_playable else "first_playable=n/a", flush=True)
    finally:
        engine.unload()
        if torch.cuda.is_available():
            print("Released model; CUDA allocated/reserved bytes",
                  torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),flush=True)


if __name__=="__main__":
    main()
