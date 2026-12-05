import numpy as np

from .motion import Shift
from .reconstruction import SCALE


CFA = np.array([[0, 1], [1, 2]], dtype=np.int32)
FRACTIONAL = [
    (0, 0), (1.28, -0.82), (-1.62, 1.24), (0.74, 1.68), (-0.45, -1.41),
    (2.09, 0.57), (-2.19, -0.32), (0.41, -2.11), (1.52, 2.24), (-0.96, 0.61),
    (-1.23, -1.77), (1.89, -1.63),
]


def _scene(x: np.ndarray, y: np.ndarray, size: int) -> np.ndarray:
    u, v = x / size, y / size
    low = 0.39 + 0.10 * np.sin(21 * u + 9 * v) + 0.08 * np.cos(27 * v - 7 * u)
    disk = 0.12 * np.tanh((0.18 - np.hypot(u - 0.68, v - 0.35)) * size * 1.1)
    region = np.exp(-((u - 0.37)**2 + (v - 0.57)**2) / 0.065)
    texture = region * (0.12 * np.sin(2 * np.pi * (0.54 * x + 0.14 * y))
                        + 0.07 * np.cos(2 * np.pi * (0.12 * x - 0.45 * y)))
    bars = 0.08 * np.tanh(1.7 * np.sin(2 * np.pi * (0.16 * x + 0.08 * y)))
    luma = low + disk + texture + bars
    return np.stack((luma + 0.05 * np.sin(11 * u), luma, luma - 0.05 * np.cos(9 * v)), axis=-1)


def _pixel_integral(x: np.ndarray, y: np.ndarray, size: int, width: float) -> np.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(4)
    offsets = nodes * width / 2
    result = np.zeros((*np.broadcast_shapes(x.shape, y.shape), 3))
    for ox, wx in zip(offsets, weights, strict=True):
        for oy, wy in zip(offsets, weights, strict=True):
            result += _scene(x + ox, y + oy, size) * (wx * wy / 4)
    return result


def make_burst(
    size: int, stationary: bool = False, *, pixel_area: bool = False
) -> tuple[list[np.ndarray], np.ndarray, list[Shift]]:
    high = (np.arange(size * SCALE) + 0.5) / SCALE - 0.5
    if pixel_area:
        target = _pixel_integral(high[None, :], high[:, None], size, 1 / SCALE)
    else:
        target = _scene(high[None, :], high[:, None], size)
    yy, xx = np.indices((size, size))
    channels = CFA[yy % 2, xx % 2]
    rng = np.random.default_rng(31)
    offsets = [(0, 0)] * len(FRACTIONAL) if stationary else FRACTIONAL
    frames = []
    for dx, dy in offsets:
        if pixel_area:
            rgb = _pixel_integral(xx - dx, yy - dy, size, 1)
        else:
            rgb = _scene(xx - dx, yy - dy, size)
        raw = np.take_along_axis(rgb, channels[..., None], axis=2)[..., 0]
        raw += rng.normal(0, 0.003, size=raw.shape)
        frames.append(np.clip(raw, 0, 1).astype(np.float32))
    return frames, target.astype(np.float32), [Shift(dx, dy) for dx, dy in offsets]


def psnr(rgb: np.ndarray, truth: np.ndarray) -> float:
    margin = 12
    residual = rgb[margin:-margin, margin:-margin] - truth[margin:-margin, margin:-margin]
    return float(-10 * np.log10(max(np.mean(residual**2), 1e-12)))
