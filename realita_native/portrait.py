"""Optional per-shot chroma stabilization for centered portraits on dark backdrops."""
from __future__ import annotations

import av
import numpy as np

FACE = (.38, .125, .62, .58)
SHOULDERS = (.245, .73, .755, .94)


def validate_skin_settings(enabled, strength):
    if type(enabled) is not bool:
        raise ValueError("肤色稳定开关须为布尔值")
    if type(strength) not in (float, int) or not 0 <= strength <= 1.25:
        raise ValueError("肤色稳定强度应在 0 到 1.25 之间")


def sample(rgb, box):
    """Median of two independent chroma coordinates on bright midtones."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    step = max(1, w // 480)
    patch = rgb[round(h*y0):round(h*y1):step, round(w*x0):round(w*x1):step].astype(np.float32)
    r, g, b = patch.transpose(2, 0, 1)
    y = .299*r + .587*g + .114*b
    use = (y > 140) & (y < 248) & (np.abs(r-b) < 80)
    if use.sum() < max(64, use.size * .08):
        return np.array([np.nan, np.nan])
    return np.array([np.median((b-r)[use]), np.median((g-.5*(r+b))[use])])


def corrections(values, fps, strength=1.0):
    """Keep luminance fixed, suppress outliers, and bound any color change."""
    data = np.array(values, dtype=np.float64)
    ok = np.isfinite(data).all(axis=1)
    n = max(1, round(fps))
    if len(data) < n or ok[:n].sum() < n/2 or ok.mean() < .8:
        raise ValueError("Too few usable portrait samples. Choose a brighter, tighter box.")
    ref = np.median(data[:n][ok[:n]], axis=0)
    frames = np.arange(len(data))
    for k in range(2):
        data[:, k] = np.interp(frames, frames[ok], data[ok, k])
    padded = np.pad(data, ((2, 2), (0, 0)), mode="edge")
    robust = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0), axis=-1)
    radius = max(2, round(fps * .17))
    weights = np.bartlett(2*radius+3)[1:-1]
    smooth = np.array([np.convolve(np.pad(v, radius, mode="edge"), weights/weights.sum(),
                                   mode="valid") for v in robust.T]).T
    # A small dead zone prevents a stationary shot from following sub-code noise.
    drift = ref - smooth
    drift = np.sign(drift) * np.maximum(0, np.abs(drift) - .4)
    return np.clip(drift, [-34., -9.], [34., 9.]) * strength


def region_offsets(face, lower, rate, strength):
    top = corrections(face, rate, strength)
    try:
        bottom = corrections(lower, rate, strength)
    except ValueError:
        bottom = top
    # Prevent a gesture or a change of clothing from causing a large split.
    return np.stack((top, top + np.clip(bottom-top, -8*strength, 8*strength)), axis=1)


def adjust(frame, delta):
    """Modify only subsampled Cb/Cr. Keep the source 8-bit luma plane."""
    h, w = frame.height, frame.width
    if frame.format.name != "yuv420p" or int(frame.color_range) == 2:
        raise ValueError("Expected a limited-range yuv420p Realita frame")
    yuv = frame.to_ndarray().copy()
    y = yuv[:h]
    y2 = (y[::2,::2].astype(np.uint16) + y[::2,1::2] + y[1::2,::2] + y[1::2,1::2] + 2) >> 2
    # Suppress dark backgrounds and ramp smoothly in midtones.
    level = (np.arange(256, dtype=np.float32) - 16) * (255./219.)
    weight = (1 - (1 - np.clip((level-73.) / 112., 0, 1))**2.25)[y2]
    t = np.clip(((np.arange(h//2)+.5)/(h//2) - .57) / .21, 0, 1)
    t = (t*t*(3.-2.*t))[:, None]
    db, dg = ((1-t)*delta[0]+t*delta[1]).T
    # Invert B-R, G-(R+B)/2 under constant luma, then map to 8-bit video range.
    kr, kb = (.2126, .0722) if int(frame.colorspace) == 1 else (.299, .114)
    kg = 1-kr-kb
    dr = -(.5*kg+kb)*db - kg*dg
    changes = [(dr+db)/(2*(1-kb)), dr/(2*(1-kr))]
    for plane, change in zip(yuv[h:].reshape(2, h//2, w//2), changes):
        shift = np.rint((change * (224./255.)).astype(np.float32)[:, None] * weight)
        plane[:] = (plane + shift).clip(0, 255)
    return yuv


class PortraitStabilizer:
    """Per render. Never queue video or wait for a later audio/preview block.

    Use the first second and up to six prior measurements for the centered
    filters. At a live block's right edge, extend its last sample. Standalone
    conversion has access to both sides of every block boundary.
    """
    def __init__(self, strength, fps=24):
        validate_skin_settings(True, strength)
        self.strength = strength
        self.fps = fps
        self.anchor = []
        self.history = []
        self.changed = self.skipped = self.frames = 0
        self.warning = None

    def process(self, pictures):
        self.frames += len(pictures)
        if not self.strength or self.warning:
            return pictures
        observations = [(sample(x, FACE), sample(x, SHOULDERS)) for x in pictures]
        needed = min(self.fps - len(self.anchor), len(pictures))
        self.anchor.extend(observations[:needed])
        if len(self.anchor) < self.fps:
            return pictures
        if needed and sum(np.isfinite(x).all() for x, _ in self.anchor) < self.fps * .8:
            self.warning = "首秒人像亮区取样不足，已跳过肤色稳定"
            return pictures
        if needed == len(pictures):
            return pictures

        block = observations[needed:]
        window = self.history + block
        self.history = window[-(2 + max(2, round(self.fps*.17))):]
        if sum(np.isfinite(x).all() for x, _ in block) < len(block)*.8:
            self.skipped += len(block)
            return pictures
        upper, lower = zip(*(self.anchor + window))
        try:
            shifts = region_offsets(upper, lower, self.fps, self.strength)[-len(block):]
        except ValueError:
            self.skipped += len(block)
            return pictures
        # Mixed RGB and planar YUV arrays can be shared by the two encoders.
        result = list(pictures)
        for i, ((reading, _), delta) in enumerate(zip(block, shifts, strict=True), needed):
            if not np.isfinite(reading).all():
                self.skipped += 1
                continue
            if not np.any(delta):
                continue
            frame = av.VideoFrame.from_ndarray(pictures[i], format="rgb24").reformat(format="yuv420p")
            result[i] = adjust(frame, delta)
            self.changed += 1
        return result

    def report(self):
        warning = self.warning
        if not self.strength:
            warning = "强度为 0，已跳过肤色稳定"
        elif self.frames <= self.fps:
            warning = "片长未超过一秒，已保留原始画面"
        elif not warning and self.skipped:
            warning = f"亮区取样不足，已跳过 {self.skipped} 帧"
        return {"skin_strength": self.strength, "skin_adjusted_frames": self.changed,
                "skin_warning": warning}
