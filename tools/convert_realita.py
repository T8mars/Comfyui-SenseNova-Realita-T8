"""Prepare independent DiT/decoder overlays from the original unquantized local shards."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ComfyUI-SenseNova-Realita" if (ROOT / "ComfyUI-SenseNova-Realita").exists() else ROOT))
from realita_native.tensorpack import FORMAT_VERSION, FORMATS, PROJECTIONS, folder, layout


def convert(root, component, formats):
    import torch
    from comfy_kitchen.backends import cuda
    from safetensors import safe_open
    from safetensors.torch import save_file

    base = root / ("vae" if component == "video_vae" else "transformer_realita")
    index = json.loads((base / "diffusion_pytorch_model.safetensors.index.json").read_text("utf-8"))["weight_map"]
    prefix, count = layout(component)
    dirs = {p: folder(root, component, p) for p in formats}
    for path in dirs.values():
        if path.exists():
            raise FileExistsError(f"保留已有目录，请选择尚未转换的格式：{path}")
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=False)
    sizes = {p: [] for p in formats}
    handles = {}
    start = time.perf_counter()
    for i in range(count):
        tensors = {p: {} for p in formats}
        for part in PROJECTIONS:
            key = f"{prefix}.{i}.{part}.weight"
            file = base / index[key]
            if file not in handles:
                handles[file] = safe_open(str(file), framework="pt", device="cpu", backend="pread")
            w = handles[file].get_tensor(key)
            if w.ndim != 2 or w.shape[1] % 256 or w.shape[0] % 128 or w.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"Expected unquantized H3 projection: {key} {w.shape} {w.dtype}")
            w = w.to("cuda", dtype=torch.float16 if component == "video_vae" else torch.bfloat16)
            for precision, data in tensors.items():
                if precision == FORMATS[0]:
                    weight, scale = cuda.quantize_int8_convrot_weight(w, 256)
                else:
                    scale = (w.abs().amax().float() / 2688).clamp_min(1e-12).reshape(1)
                    weight, blocks = cuda.quantize_nvfp4(w, scale)
                    data[part + ".blocks"] = blocks.view(torch.uint8).cpu()
                if not torch.isfinite(scale).all():
                    raise ValueError(f"Non-finite scale: {key}")
                data[part + ".weight"] = weight.cpu()
                data[part + ".scale"] = scale.cpu()
            del w
        for precision, data in tensors.items():
            dst = dirs[precision] / f"{i:02d}.safetensors"
            save_file(data, str(dst), metadata={"component": component, "block": str(i), "precision": precision})
            sizes[precision].append(dst.stat().st_size)
        if i == 0 or (i + 1) % 5 == 0 or i + 1 == count:
            print(component, i + 1, "/", count, round(time.perf_counter() - start, 2), "s", flush=True)
    for precision, path in dirs.items():
        with (path / "index.json").open("x", encoding="utf-8") as f:
            json.dump(dict(version=FORMAT_VERSION, component=component, precision=precision,
                           sizes=sizes[precision]), f, indent=2)
        print(path, sum(sizes[precision]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/SenseNova-Realita-V1.0")
    parser.add_argument("--format", choices=(*FORMATS, "VAE_INT8"), action="append", required=True)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available() or ("NVFP4" in args.format and torch.cuda.get_device_capability()[0] < 10):
        raise RuntimeError("需要 NVIDIA CUDA，NVFP4 需 Blackwell 或更新架构")
    modes = [p for p in FORMATS if p in args.format]
    with torch.inference_mode():
        if modes:
            convert(args.model.resolve(), "dit", modes)
        if "VAE_INT8" in args.format:
            convert(args.model.resolve(), "video_vae", [FORMATS[0]])


if __name__ == "__main__":
    main()
