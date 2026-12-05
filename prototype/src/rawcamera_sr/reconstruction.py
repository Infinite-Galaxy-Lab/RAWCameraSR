from dataclasses import dataclass
from math import sqrt

import cv2
import numpy as np

from .motion import LocalMotion, Shift, inverse_affine


SCALE = 2
HUBER_DELTA = 0.035


@dataclass(frozen=True)
class Samples:
    indices: np.ndarray
    coefficients: np.ndarray
    observed: np.ndarray
    confidence: float

    def project(self, rgb: np.ndarray) -> np.ndarray:
        return np.sum(rgb.ravel()[self.indices] * self.coefficients, axis=0)

    def accumulate(self, target: np.ndarray, values: np.ndarray) -> None:
        for indices, coeff in zip(self.indices, self.coefficients):
            np.add.at(target.ravel(), indices, coeff * values)


def make_samples(
    raw: np.ndarray, cfa: np.ndarray, shift: Shift, *, pixel_area: bool = False, local: LocalMotion | None = None
) -> Samples:
    height, width = raw.shape
    yy, xx = np.indices(raw.shape, dtype=np.int32)
    channel = cfa[yy % 2, xx % 2]
    # 坐标以像素中心为原点，投影时用逆位移找到参考图上的采样点。
    ref_x, ref_y = inverse_affine(xx, yy, raw.shape, shift)
    if local is not None:
        delta = local.at(ref_x, ref_y)
        ref_x += delta[..., 0]
        ref_y += delta[..., 1]
    grid_offset = 0.0 if pixel_area else (SCALE - 1) / 2
    x = ref_x * SCALE + grid_offset
    y = ref_y * SCALE + grid_offset
    margin = int(pixel_area)
    valid = (x >= 0) & (x < width * SCALE - 1 - margin) & (y >= 0) & (y < height * SCALE - 1 - margin)
    valid &= np.isfinite(raw) & (raw < 0.995)
    x, y, channel = x[valid], y[valid], channel[valid]
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = x - ix, y - iy
    stride = width * SCALE * 3
    top_left = iy * stride + ix * 3 + channel
    return Samples(
        np.stack((top_left, top_left + 3, top_left + stride, top_left + stride + 3)),
        np.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)).astype(np.float32),
        raw[valid],
        shift.confidence,
    )


def single_frame(raw: np.ndarray, cfa: np.ndarray) -> np.ndarray:
    pattern = "".join("RGB"[channel] for channel in cfa.ravel())
    conversion = getattr(cv2, f"COLOR_Bayer{pattern}2RGB_EA")
    mosaic = np.rint(np.clip(raw, 0, 1) * 65535).astype(np.uint16)
    rgb = cv2.demosaicing(mosaic, conversion).astype(np.float32) / 65535
    enlarged = cv2.resize(rgb, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    return np.clip(enlarged, 0, 1)


def _add_chroma_gradient(rgb: np.ndarray, gradient: np.ndarray, strength: float) -> None:
    for channel in (0, 2):
        chroma = rgb[..., channel] - rgb[..., 1]
        horizontal = np.diff(chroma, axis=1) * strength
        vertical = np.diff(chroma, axis=0) * strength
        update = np.zeros_like(chroma)
        update[:, :-1] -= horizontal
        update[:, 1:] += horizontal
        update[:-1, :] -= vertical
        update[1:, :] += vertical
        gradient[..., channel] += update
        gradient[..., 1] -= update


def pixel_average(rgb: np.ndarray) -> np.ndarray:
    # 面积平均落在四个高分辨率像素的交点。只使用盒子未越界的位置。
    return cv2.blur(rgb, (2, 2), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)


def _pixel_average_adjoint(gradient: np.ndarray) -> np.ndarray:
    return cv2.blur(gradient, (2, 2), anchor=(1, 1), borderType=cv2.BORDER_CONSTANT)


@dataclass(frozen=True)
class PreparedBurst:
    baseline: np.ndarray
    support: np.ndarray
    samples: list[Samples]
    weights: list[float]
    pixel_area: bool

    def residuals(self, rgb: np.ndarray) -> list[np.ndarray]:
        projected = pixel_average(rgb) if self.pixel_area else rgb
        return [sample.project(projected) - sample.observed for sample in self.samples]

    def gradient(self, rgb: np.ndarray) -> np.ndarray:
        projected = pixel_average(rgb) if self.pixel_area else rgb
        gradient = np.zeros_like(rgb)
        for sample, weight in zip(self.samples, self.weights, strict=True):
            residual = sample.project(projected) - sample.observed
            sample.accumulate(gradient, np.clip(residual, -HUBER_DELTA, HUBER_DELTA) * weight)
        return _pixel_average_adjoint(gradient) if self.pixel_area else gradient

    def solve(self, iterations: int) -> np.ndarray:
        rgb = self.baseline.copy()
        if len(self.samples) == 1:
            return rgb
        anchor, chroma = 0.018, 0.004
        # AᵀW1 给出数据项的对角步长上界，稀疏区域由先验稳定。
        denominator = self.support + anchor + np.array([16, 32, 16], dtype=np.float32) * chroma
        extrapolated = rgb
        momentum = 1.0
        for _ in range(iterations):
            gradient = self.gradient(extrapolated)
            gradient += anchor * (extrapolated - self.baseline)
            _add_chroma_gradient(extrapolated, gradient, chroma)
            updated = np.clip(extrapolated - gradient / denominator, 0, 1)
            next_momentum = (1 + sqrt(1 + 4 * momentum**2)) / 2
            extrapolated = updated + ((momentum - 1) / next_momentum) * (updated - rgb)
            rgb, momentum = updated, next_momentum
        return rgb


def prepare_burst(
    frames: list[np.ndarray], cfa: np.ndarray, shifts: list[Shift | None], *,
    pixel_area: bool = False, local_fields: list[LocalMotion | None] | None = None,
) -> PreparedBurst:
    baseline = single_frame(frames[0], cfa)
    if local_fields is None:
        local_fields = [None] * len(frames)
    samples = [make_samples(raw, cfa, shift, pixel_area=pixel_area, local=local)
               for raw, shift, local in zip(frames, shifts, local_fields, strict=True) if shift is not None]
    support = np.zeros_like(baseline)
    total_confidence = sum(sample.confidence for sample in samples)
    weights = [sample.confidence / total_confidence for sample in samples]
    if len(samples) != 1:
        for sample, weight in zip(samples, weights, strict=True):
            sample.accumulate(support, np.full_like(sample.observed, weight))
        if pixel_area:
            support = _pixel_average_adjoint(support)
    return PreparedBurst(baseline, support, samples, weights, pixel_area)


def reconstruct(
    frames: list[np.ndarray], cfa: np.ndarray, shifts: list[Shift | None], iterations: int, *,
    pixel_area: bool = False, local_fields: list[LocalMotion | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    burst = prepare_burst(frames, cfa, shifts, pixel_area=pixel_area, local_fields=local_fields)
    return burst.solve(iterations), burst.baseline, burst.support
