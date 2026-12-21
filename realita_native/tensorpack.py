"""Local Realita linear overlays. The base Q4 bundle remains read-only."""
from __future__ import annotations

import json
from pathlib import Path

FORMATS = ("INT8_ConvRot", "NVFP4")
PROFILES = (*FORMATS, "Q4_0+INT8_VAE", "INT8_ConvRot+INT8_VAE", "NVFP4+INT8_VAE")
PROJECTIONS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
FORMAT_VERSION = 1


def overlays(precision):
    if precision not in PROFILES:
        return {}
    mode, _, decoder = precision.partition("+")
    result = {"dit": mode} if mode in FORMATS else {}
    if decoder:
        result["video_vae"] = FORMATS[0]
    return result


def layout(component):
    if component == "dit":
        return "transformer_blocks", 50
    if component == "video_vae":
        return "decoder.transformer_blocks", 36
    raise ValueError(component)


def folder(root, component, precision):
    if precision not in FORMATS:
        raise ValueError(precision)
    name = "vae_INT8_ConvRot" if component == "video_vae" else "dit_" + precision
    return Path(root).parent / (Path(root).name + "-TensorCore") / name


def pack_files(root, component, precision):
    prefix, count = layout(component)
    directory = folder(root, component, precision)
    index = directory / "index.json"
    if not index.is_file():
        raise FileNotFoundError(f"缺少本地量化包 {index}，请先运行 tools/convert_realita.py")
    info = json.loads(index.read_text(encoding="utf-8"))
    if (info.get("version") != FORMAT_VERSION or info.get("component") != component
            or info.get("precision") != precision or len(info.get("sizes", [])) != count):
        raise ValueError(f"量化包版本、类型或层数不符：{index}")
    paths = {}
    for i, size in enumerate(info["sizes"]):
        file = directory / f"{i:02d}.safetensors"
        if not file.is_file() or file.stat().st_size != size or size < 1:
            raise FileNotFoundError(f"量化包不完整：{file}")
        paths[f"{prefix}.{i}"] = file
    return paths
