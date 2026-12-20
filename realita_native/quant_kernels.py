"""Fused GGML block dequantization on CUDA. Imported only when Triton is available."""
import os

import torch
import triton
import triton.language as tl


if os.name == "nt" and hasattr(triton, "knobs"):
    # Some Windows Triton builds read the narrow CRT environment as UTF-8.
    # Keep the user's cache location using Python's wide-character environment.
    for setting, variable in (("home_dir", "TRITON_HOME"), ("dir", "TRITON_CACHE_DIR")):
        location = os.environ.get(variable)
        if location and not location.isascii():
            try:
                getattr(triton.knobs.cache, setting)
            except UnicodeDecodeError:
                setattr(triton.knobs.cache, setting, location)


@triton.jit
def _h3_rope(x, cosine, sine, out, heads: tl.constexpr, GROUP: tl.constexpr):
    # Each program owns an integral number of heads within a single token.
    # The H3 embedding rotates channels 0..95 and passes 96..127 through.
    row = tl.program_id(0)
    group = tl.program_id(1)
    lane = tl.arange(0, GROUP * 128)
    col = lane % 128
    idx = (row * heads + group * GROUP) * 128 + lane
    original = tl.load(x + idx)
    partner = tl.load(x + idx + tl.where(col < 48, 48, -48))
    c = tl.load(cosine + row * 96 + col, mask=col < 96, other=1)
    s = tl.load(sine + row * 96 + col, mask=col < 96, other=0)
    # Match PyTorch's two separately rounded BF16 products, including when
    # the final sum nearly cancels. A single FP32 FMA changes the trajectory.
    left = (original.to(tl.float32) * c.to(tl.float32)).to(tl.bfloat16)
    right = (partner.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16)
    mixed = left.to(tl.float32) + tl.where(col < 48, -right.to(tl.float32), right.to(tl.float32))
    tl.store(out + idx, tl.where(col < 96, mixed, original.to(tl.float32)))


def h3_rope(x, cosine, sine):
    _, tokens, heads, _ = x.shape
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _h3_rope[(tokens, heads // 8)](x, cosine, sine, result, heads, 8, enable_fp_fusion=False)
    return result


@triton.jit
def _quantize_rows(x, quantized, scales, rows, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    pos = row.to(tl.int64) * width + col
    value = tl.load(x + pos, mask=(row < rows) & (col < width), other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(value), 0), 1e-8) / 448.0
    tl.store(scales + row, scale)
    tl.store(quantized + pos, tl.clamp(value / scale, -448.0, 448.0), mask=col < width)


def quantize_rows(x):
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    count, width = rows.shape
    padded = triton.cdiv(count, 16) * 16
    output = torch.empty((padded, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((padded, 1), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _quantize_rows[(padded,)](rows, output, scales, count, width, triton.next_power_of_2(width))
    return output, scales[:count]


@triton.jit
def _decode(packed, output, count, KIND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    if KIND == 6:
        group = (i // 256).to(tl.int64) * 210
        j = i % 256
        half = j // 128
        lo = tl.load(packed + group + half * 64 + j % 64, mask=valid, other=0)
        hi = tl.load(packed + group + 128 + half * 32 + j % 32, mask=valid, other=0)
        low = (lo >> ((j % 128 // 64) * 4)) & 15
        high = (hi >> ((j % 128 // 32) * 2)) & 3
        code = (low | (high << 4)).to(tl.int32) - 32
        subgroup = tl.load((packed + group + 192 + j // 16).to(tl.pointer_type(tl.int8)), mask=valid, other=0)
        scale = tl.load((packed + group + 208).to(tl.pointer_type(tl.float16)), mask=valid, other=0)
        value = code * (subgroup.to(tl.float32) * scale.to(tl.float32))
    else:
        if KIND == 4:
            group = (i // 32).to(tl.int64) * 18
            byte = tl.load(packed + group + 2 + i % 16, mask=valid, other=0)
            code = ((byte >> ((i % 32 // 16) * 4)) & 15).to(tl.int32) - 8
        else:
            group = (i // 32).to(tl.int64) * 34
            code = tl.load((packed + group + 2 + i % 32).to(tl.pointer_type(tl.int8)), mask=valid, other=0)
        scale = tl.load((packed + group).to(tl.pointer_type(tl.float16)), mask=valid, other=0)
        value = code.to(tl.float32) * scale.to(tl.float32)
    tl.store(output + i, value, mask=valid)


def decode(raw, shape, device, dtype, kind):
    bits = {"Q4_0": 4, "Q6_K": 6, "Q8_0": 8}[kind]
    packed = raw.view(torch.uint8).reshape(-1).to(device)
    result = torch.empty(shape, dtype=dtype, device=device)
    with torch.cuda.device(result.device):
        _decode[(triton.cdiv(result.numel(), 512),)](packed, result, result.numel(), KIND=bits, BLOCK=512)
    return result
