"""Opt-in H3 projections running the installed comfy-kitchen CUDA kernels."""
from __future__ import annotations

from functools import partial
import sys

import torch
from safetensors import safe_open
from torch import nn

from .tensorpack import PROJECTIONS, pack_files
from .memory import host_cache_limit


def backend(device, precision):
    if precision == "NVFP4" and torch.cuda.get_device_capability(device)[0] < 10:
        raise RuntimeError("NVFP4 需要 Blackwell 或更新架构，请改用 Q4_0 或 INT8_ConvRot")
    try:
        from comfy_kitchen.backends import cuda
        if not getattr(cuda, "_EXT_AVAILABLE", False):
            raise ImportError("CUDA backend unavailable")
        return cuda
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError("实验量化需要带 CUDA 的 comfy-kitchen 0.2.43，请检查环境或使用 Q4_0") from exc


class PackedLinear(nn.Module):
    def __init__(self, original, mode, kernels, backends, decoder):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features
        self.bias = original.bias
        self.kernels = kernels
        self.backends = backends
        self.fp4 = mode == "NVFP4"
        self.decoder = decoder
        self.values = None

    def forward(self, x):
        if self.values is None:
            raise RuntimeError("Missing Realita block weights")
        dtype = torch.float16 if self.decoder else torch.bfloat16
        rows = x.reshape(-1, self.in_features).to(dtype).contiguous()
        bias = self.bias.to(dtype) if self.bias is not None else None
        if self.fp4:
            weights, scale, blocks = self.values
            factor = (rows.abs().amax().float() / 2688).clamp_min(1e-12).reshape(1)
            packed, group = self.kernels.quantize_nvfp4(rows, factor, pad_16x=True)
            out = self.kernels.scaled_mm_nvfp4(packed, weights, factor, scale, group,
                                              blocks, bias=bias, out_dtype=dtype)[:len(rows)]
            self.backends.add("DiT NVFP4")
        else:
            weights, scale = self.values
            out = self.kernels.int8_linear(rows, weights, scale, bias=bias, out_dtype=dtype,
                                           convrot=True, convrot_groupsize=256)
            self.backends.add("VAE INT8 ConvRot" if self.decoder else "DiT INT8 ConvRot")
        return out.view(*x.shape[:-1], self.out_features)


def replace_linears(model, checkpoint, root, mode, component, device):
    kernels = backend(device, mode)
    groups = []
    for name, path in pack_files(root, component, mode).items():
        block = model.get_submodule(name)
        layers = []
        for part in PROJECTIONS:
            old = block.get_submodule(part)
            if not isinstance(old, nn.Linear):
                raise ValueError(f"Expected a linear at {name}.{part}")
            layer = PackedLinear(old, mode, kernels, checkpoint.backends, component == "video_vae")
            layers.append(layer)
            block.set_submodule(part, layer)
        groups.append((block, path, layers))
    return groups


def _read(path, layers, index):
    rows = []
    with safe_open(str(path), framework="pt", device="cpu", backend="pread") as handle:
        meta = handle.metadata() or {}
        expected = "NVFP4" if layers[0].fp4 else "INT8_ConvRot"
        component = "video_vae" if layers[0].decoder else "dit"
        if meta != {"component": component, "block": str(index), "precision": expected}:
            raise ValueError(f"Wrong projection set: {path}")
        for part, layer in zip(PROJECTIONS, layers, strict=True):
            n, k = layer.out_features, layer.in_features
            w = handle.get_tensor(part + ".weight")
            s = handle.get_tensor(part + ".scale")
            if s.dtype != torch.float32:
                raise ValueError(f"Bad scale dtype: {path}")
            if layer.fp4:
                b = handle.get_tensor(part + ".blocks")
                if (w.dtype != torch.uint8 or w.shape != (n, k // 2) or s.shape != (1,)
                        or b.dtype != torch.uint8 or b.shape != (n, k // 16)):
                    raise ValueError(f"Bad NVFP4 layout: {part} in {path}")
                values = (w, s, b.view(torch.float8_e4m3fn))
            else:
                if w.dtype != torch.int8 or w.shape != (n, k) or s.shape != (n, 1):
                    raise ValueError(f"Bad INT8 layout: {part} in {path}")
                values = (w, s)
            rows.append(values)
    return rows


class PackedStream:
    """Overlap one upload with compute, with at most two staging blocks in VRAM."""

    def __init__(self, device, async_copy):
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if async_copy else None
        self.host = []
        self.buffers = []
        self.done = [None, None]
        self.pending = None
        self.used_bytes = 0
        self.slot = 0

    def _rows(self, i):
        source = self.host[i]
        return source() if callable(source) else source

    def queue(self, i):
        slot = self.slot
        self.slot ^= 1
        rows = self._rows(i)
        if len(self.buffers) <= slot:
            self.buffers.append(None)
        with torch.cuda.stream(self.stream):
            if self.done[slot] is not None:
                self.stream.wait_event(self.done[slot])
            if self.buffers[slot] is None:
                self.buffers[slot] = [[torch.empty_like(t, device=self.device) for t in row]
                                      for row in rows]
            dst = self.buffers[slot]
            for targets, values in zip(dst, rows):
                for target, value in zip(targets, values):
                    target.copy_(value, non_blocking=True)
            self.pending = (i, slot, self.stream.record_event())

    def begin(self, i, layers):
        if self.stream is None:
            rows = [[t.to(self.device) for t in row] for row in self._rows(i)]
        else:
            if self.pending is None or self.pending[0] != i:
                self.queue(i)
            _, slot, ready = self.pending
            self.pending = None
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(ready)
            rows = self.buffers[slot]
            self.current = slot
            if i:
                self.used_bytes += sum(t.nbytes for row in rows for t in row)
            if i + 1 < len(self.host):
                self.queue(i + 1)
        for module, values in zip(layers, rows):
            module.values = values

    def end(self, layers):
        if self.stream is not None and layers[0].values is not None:
            self.done[self.current] = torch.cuda.current_stream(self.device).record_event()
        for module in layers:
            module.values = None

    def close(self):
        if self.stream is not None:
            self.stream.synchronize()
            for event in self.done:
                if event is not None:
                    event.synchronize()
        self.host.clear()
        self.buffers.clear()
        self.pending = None


def place_packed(placement, groups, budget, external):
    device = placement.device
    free, total = torch.cuda.mem_get_info(device)
    reserve = min(8 << 30, total // 3)
    available = max(0, free - external - reserve)
    keep = available if budget == -1 else min(available, int(budget * 2**30))
    # Reserve both transfer slots if the entire stack cannot stay resident.
    if sum(path.stat().st_size for _, path, _ in groups) > keep:
        keep = max(0, keep - 2 * groups[0][1].stat().st_size)
    pinned = host_cache_limit(8 << 30)
    transfer = None
    for i, (block, path, layers) in enumerate(groups):
        if placement.before_load:
            placement.before_load()
        rows = _read(path, layers, i)
        size = sum(t.nbytes for row in rows for t in row)
        if size <= keep:
            for module, row in zip(layers, rows):
                module.values = tuple(t.to(device) for t in row)
            keep -= size
            placement.resident_bytes += size
            continue
        if transfer is None:
            transfer = PackedStream(device, budget != 0 and available >= 2 * size)
            placement.prefetch = transfer
        j = len(transfer.host)
        # Under RAM pressure keep only the path; a layer is read just in
        # time. In particular resident_gib=0 must not pin the full DiT.
        lazy = budget == 0 or (sys.platform == "win32" and host_cache_limit(size) < size)
        if lazy:
            rows = partial(_read, path, layers, i)
        elif transfer.stream is not None and pinned >= size:
            try:
                rows = [tuple(t.pin_memory() for t in row) for row in rows]
                pinned -= size
            except RuntimeError:
                pinned = 0
        transfer.host.append(rows)
        placement.hooks.append(block.register_forward_pre_hook(
            lambda _m, _a, j=j, ls=layers: transfer.begin(j, ls)))
        placement.hooks.append(block.register_forward_hook(
            lambda _m, _a, _o, ls=layers: transfer.end(ls), always_call=True))
