import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rawcamera_sr.reconstruction import HUBER_DELTA, PreparedBurst


BASE_ITERATIONS = 8
INPUT_CHANNELS = 37
WIDTH = 24
BLOCKS = 6
MAX_CORRECTION = 0.10


class ResidualModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(INPUT_CHANNELS, WIDTH, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH), nn.ReLU(), nn.Conv2d(WIDTH, WIDTH, 1))
            for _ in range(BLOCKS)
        )
        self.head = nn.Conv2d(WIDTH, 12, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, packed):
        features = F.relu(self.stem(packed))
        for block in self.blocks:
            features = features + block(features)
        return self.head(features).clamp(-MAX_CORRECTION, MAX_CORRECTION)


def phase_gain(coverage):
    return (coverage - 0.01) / 0.15


def pack(rgb: np.ndarray) -> np.ndarray:
    height, width, channels = rgb.shape
    return rgb.reshape(height // 2, 2, width // 2, 2, channels).transpose(4, 1, 3, 0, 2).reshape(-1, height // 2, width // 2)


def features(burst: PreparedBurst, base: np.ndarray, coverage: float | np.ndarray) -> np.ndarray:
    # 支撑很弱时保留分母下界，避免噪声被反投影放大。
    error = -burst.gradient(base) / (burst.support + 0.02)
    phase = np.broadcast_to(np.asarray(coverage, dtype=np.float32), (1, base.shape[0] // 2, base.shape[1] // 2))
    return np.concatenate((pack(base), pack(error), pack(burst.support * 4), phase))


def accept_correction(burst: PreparedBurst, base: np.ndarray, proposal: np.ndarray) -> tuple[np.ndarray, float]:
    current = burst.residuals(base)
    change = [after - before for after, before in zip(burst.residuals(proposal), current, strict=True)]

    def score(step: float) -> float:
        total = 0.0
        for residual, delta, weight in zip(current, change, burst.weights, strict=True):
            length = np.abs(residual + step * delta)
            quadratic = np.minimum(length, HUBER_DELTA)
            total += weight * np.sum(quadratic * (length - 0.5 * quadratic), dtype=np.float64)
        return total

    initial = score(0.0)
    # 只投影两个端点。线段上的 RAW 残差可直接插值。
    for step in (1.0, 0.5, 0.25, 0.125):
        if score(step) <= initial:
            return base + step * (proposal - base), step
    return base, 0.0


@torch.inference_mode()
def refine(model, burst: PreparedBurst, base: np.ndarray, coverage: float | np.ndarray, device) -> tuple[np.ndarray, float]:
    gain = np.clip(phase_gain(coverage), 0.0, 1.0)
    if len(burst.samples) < 2 or not np.any(gain):
        return base, 0.0
    tensor = torch.from_numpy(features(burst, base, coverage)[None]).to(device)
    residual = F.pixel_shuffle(model(tensor), 2)[0].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(residual).all():
        return base, 0.0
    if gain.ndim:
        gain = gain.repeat(2, axis=0).repeat(2, axis=1)[..., None]
    proposal = np.clip(base + gain * residual, 0, 1)
    return accept_correction(burst, base, proposal)
