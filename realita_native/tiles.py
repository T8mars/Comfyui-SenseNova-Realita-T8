"""Decode independent H3 spatial tiles together along the batch dimension."""
from __future__ import annotations

import torch


def decode_tiles(vae, latents: torch.Tensor, batch_size: int = 4, *, acceleration=None, handler=None) -> torch.Tensor:
    """Keep H3's pixel grid and blend order, including the original edge tiles."""
    if (type(batch_size) is not int or batch_size <= 1 or not getattr(vae, "use_tiling", False)
            or latents.ndim != 5 or not latents.shape[0]):
        return vae._decode_clip(latents)
    methods = ("_split_tiles", "_stitch_tiles", "decoder", "post_quant_conv")
    if not all(callable(getattr(vae, name, None)) for name in methods):
        return vae._decode_clip(latents)
    ratio = getattr(vae, "spatial_compression_ratio", None)
    if not ratio or not all(hasattr(vae, "tile_sample_min_" + field)
                            for field in ("height", "width", "overlap_height", "overlap_width")):
        return vae._decode_clip(latents)
    y_grid = vae._split_tiles(
        latents.shape[-2] * ratio, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
    )
    x_grid = vae._split_tiles(
        latents.shape[-1] * ratio, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
    )
    if len(y_grid[0]) * len(x_grid[0]) <= 1:
        return vae._decode_clip(latents)
    try:
        output = _decode_grid(vae, latents, batch_size, y_grid, x_grid)
        if acceleration is not None:
            acceleration.add("vae-batch")
        return output
    except torch.OutOfMemoryError:
        # Leave the exception scope before retrying, so no traceback keeps the
        # partial grid or the failed decoder's activations alive. A single-tile
        # OOM in the native path must still propagate to Engine.
        if handler is not None:
            handler.tile_batch = 1
    return vae._decode_clip(latents)


def _decode_grid(vae, latents, batch_size, y_grid, x_grid):
    ys, heights, y_overlap = y_grid
    xs, widths, x_overlap = x_grid
    ratio = vae.spatial_compression_ratio
    groups = {}
    rows = [[None] * len(xs) for _ in ys]
    for i, (y, h) in enumerate(zip(ys, heights, strict=True)):
        for j, (x, w) in enumerate(zip(xs, widths, strict=True)):
            tile = latents[..., y // ratio:y // ratio + h // ratio, x // ratio:x // ratio + w // ratio]
            groups.setdefault(tile.shape[-2:], []).append((i, j, tile))

    for group in groups.values():
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            inputs = torch.cat([tile for _, _, tile in batch], dim=0) if len(batch) > 1 else batch[0][2]
            decoded = vae.decoder(vae.post_quant_conv(inputs))
            # Each tile may itself contain several clips. Keep them together.
            for (i, j, _), result in zip(batch, decoded.split(latents.shape[0]), strict=True):
                rows[i][j] = result
    return vae._stitch_tiles(rows, y_overlap, x_overlap)
