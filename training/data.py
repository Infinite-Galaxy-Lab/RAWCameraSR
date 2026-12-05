from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from rawcamera_sr.motion import Shift, phase_coverage
from rawcamera_sr.reconstruction import prepare_burst

from model import BASE_ITERATIONS, INPUT_CHANNELS, features


def image_paths(directory: Path) -> list[Path]:
    paths = sorted(path for path in directory.rglob('*')
                   if path.is_file() and path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'})
    if not paths:
        raise ValueError(f'缺少输入图像 {directory}')
    return paths


@lru_cache(maxsize=8)
def read_image(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'无法读取图像 {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def target_patch(rng, side: int, images: list[Path]) -> np.ndarray:
    if images:
        image = read_image(images[rng.integers(len(images))])
        if min(image.shape[:2]) < side:
            raise ValueError(f'训练原图短边必须至少为 {side} 像素')
        y = rng.integers(image.shape[0] - side + 1)
        x = rng.integers(image.shape[1] - side + 1)
        patch = image[y:y + side, x:x + side].astype(np.float32) / 255
        patch = np.rot90(patch, int(rng.integers(4)))
        return np.where(patch <= 0.04045, patch / 12.92, ((patch + 0.055) / 1.055)**2.4)

    # 合成图只检验训练链路，混合斜边、周期纹理和细线。
    y, x = np.indices((side, side), dtype=np.float32)
    patch = np.full((side, side, 3), rng.uniform(0.2, 0.7), dtype=np.float32)
    for _ in range(5):
        angle = rng.uniform(0, 2 * np.pi)
        axis = x * np.cos(angle) + y * np.sin(angle)
        region = np.exp(-((x - rng.uniform(0, side))**2 + (y - rng.uniform(0, side))**2) / (side * 0.38)**2)
        shape = np.tanh(rng.uniform(1, 5) * np.sin(axis * rng.uniform(0.15, 2.7)))
        color = rng.uniform(0.04, 0.18) * rng.uniform(0.65, 1.0, size=3)
        patch += (region * shape)[..., None] * color
    for _ in range(9):
        points = rng.integers(0, side, size=(2, 2))
        color = tuple(np.clip(patch[tuple(points[0][::-1])] + rng.uniform(-0.25, 0.25), 0.02, 0.95).tolist())
        cv2.line(patch, tuple(points[0]), tuple(points[1]), color, int(rng.integers(1, 4)))
    return np.clip(patch, 0, 1)


def simulate(rng, size: int, images: list[Path], profiles: np.ndarray | None = None):
    pad = 8
    target = target_patch(rng, 2 * size + 2 * pad, images)
    # 颜色和曝光是简化的相机线性域近似。
    target = np.clip(target * rng.uniform(0.65, 1.35, size=3), 0, 1).astype(np.float32)
    target = cv2.GaussianBlur(target, (0, 0), rng.uniform(0.2, 0.75))
    area = cv2.blur(target, (2, 2), anchor=(0, 0))
    cfa = np.roll(np.array([[0, 1], [1, 2]], dtype=np.int32), rng.integers(0, 2, size=2), axis=(0, 1))
    yy, xx = np.indices((size, size), dtype=np.int32)
    channel = cfa[yy % 2, xx % 2]
    x, y = (2 * xx + pad).astype(np.float32), (2 * yy + pad).astype(np.float32)
    offsets = rng.uniform(-2.25, 2.25, size=(rng.integers(6, 11), 2))
    offsets[0] = 0
    if rng.random() < 0.15:
        offsets *= rng.uniform(0.03, 0.25)
    shot = 10**rng.uniform(-5.0, -3.4)
    read = 10**rng.uniform(-3.6, -2.4)
    frames, shifts = [], []
    if profiles is not None:
        profile = profiles[rng.integers(len(profiles))] * rng.uniform(0.7, 1.4)
        shot = profile[channel, 0]
        read = np.sqrt(profile[channel, 1])
    for i, (dx, dy) in enumerate(offsets):
        rgb = cv2.remap(area, x - np.float32(2 * dx), y - np.float32(2 * dy), cv2.INTER_CUBIC)
        raw = np.clip(rgb[yy, xx, channel], 0, 1)
        raw += rng.normal(0, np.sqrt(shot * raw + read**2))
        frames.append(np.clip(raw, 0, 1).astype(np.float32))
        error = rng.normal(0, 0.04, size=2) if i else np.zeros(2)
        shifts.append(Shift(dx + error[0], dy + error[1]))
    burst = prepare_burst(frames, cfa, shifts, pixel_area=True)
    coverage = phase_coverage(shifts)['joint_min_eigenvalue']
    return burst, coverage, target[pad:-pad, pad:-pad]


def prepare_examples(seed: int, count: int, size: int, images: list[Path], profiles: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    inputs = np.empty((count, INPUT_CHANNELS, size, size), dtype=np.float32)
    targets = np.empty((count, 3, 2 * size, 2 * size), dtype=np.float32)
    for index in range(count):
        burst, coverage, target = simulate(rng, size, images, profiles)
        base = burst.solve(BASE_ITERATIONS)
        inputs[index] = features(burst, base, coverage)
        targets[index] = target.transpose(2, 0, 1)
    return inputs, targets
