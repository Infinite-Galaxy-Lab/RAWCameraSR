from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Shift:
    dx: float
    dy: float
    confidence: float = 1.0
    linear: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class LocalMotion:
    offsets: np.ndarray
    proxy_shape: tuple[int, int]

    def at(self, raw_x: np.ndarray, raw_y: np.ndarray) -> np.ndarray:
        height, width = self.proxy_shape
        rows, cols = self.offsets.shape[:2]
        x = ((raw_x - 0.5) * ((cols - 1) / (2 * (width - 1)))).astype(np.float32)
        y = ((raw_y - 0.5) * ((rows - 1) / (2 * (height - 1)))).astype(np.float32)
        return cv2.remap(self.offsets, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def inverse_affine(
    x: np.ndarray, y: np.ndarray, shape: tuple[int, int], shift: Shift
) -> tuple[np.ndarray, np.ndarray]:
    ref_x, ref_y = x - shift.dx, y - shift.dy
    if shift.linear is None:
        return ref_x, ref_y
    height, width = shape
    center_x, center_y = (width - 1) / 2, (height - 1) / 2
    inverse = np.linalg.inv(np.asarray(shift.linear).reshape(2, 2))
    xx, yy = ref_x - center_x, ref_y - center_y
    return (
        inverse[0, 0] * xx + inverse[0, 1] * yy + center_x,
        inverse[1, 0] * xx + inverse[1, 1] * yy + center_y,
    )


def _green_proxy(raw: np.ndarray, cfa: np.ndarray) -> np.ndarray:
    greens = [raw[row::2, col::2] for row, col in np.argwhere(cfa == 1)]
    mean = (greens[0] + greens[1]) * 0.5
    return cv2.GaussianBlur(mean, (0, 0), 0.8)


def estimate_shifts(frames: list[np.ndarray], cfa: np.ndarray, max_shift: float) -> list[Shift | None]:
    """返回从参考帧坐标到各帧坐标的位移，单位为 Bayer 像素。"""
    reference = _green_proxy(frames[0], cfa)
    window = cv2.createHanningWindow(reference.shape[::-1], cv2.CV_32F)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5)
    shifts = [Shift(0.0, 0.0)]
    for frame in frames[1:]:
        proxy = _green_proxy(frame, cfa)
        dx = dy = 0.0
        phase_quality = 0.0
        if min(reference.std(), proxy.std()) > 1e-5:
            ref_centered = reference - reference.mean()
            proxy_centered = proxy - proxy.mean()
            (dx, dy), phase_quality = cv2.phaseCorrelate(ref_centered, proxy_centered, window)

        if not np.isfinite((dx, dy, phase_quality)).all() or np.hypot(dx, dy) * 2 > max_shift:
            shifts.append(None)
            continue

        warp = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        try:
            ecc_quality, warp = cv2.findTransformECC(
                reference, proxy, warp, cv2.MOTION_TRANSLATION, criteria, None, 3
            )
        except cv2.error:
            ecc_quality = 0.0

        refined_x, refined_y = warp[:, 2]
        if ecc_quality >= 0.65 and np.hypot(refined_x - dx, refined_y - dy) < 2.0:
            dx, dy, confidence = refined_x, refined_y, ecc_quality
        else:
            confidence = phase_quality if phase_quality >= 0.22 else 0.0

        if confidence > 0 and np.isfinite((dx, dy)).all() and np.hypot(dx, dy) * 2 <= max_shift:
            shifts.append(Shift(float(dx * 2), float(dy * 2), float(min(confidence, 1.0))))
        else:
            shifts.append(None)
    return shifts


def refine_affine(
    frames: list[np.ndarray], cfa: np.ndarray, shifts: list[Shift | None], max_shift: float
) -> list[Shift | None]:
    reference = _green_proxy(frames[0], cfa)
    height, width = reference.shape
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    yy, xx = np.indices(reference.shape, dtype=np.float32)
    grid = np.stack((xx, yy, np.ones_like(xx)))
    grid_flat = grid.reshape(3, -1)
    identity = np.eye(2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-6)
    refined = [shifts[0]]
    for frame, shift in zip(frames[1:], shifts[1:], strict=True):
        refined.append(shift)
        if shift is None:
            continue
        proxy = _green_proxy(frame, cfa)
        translation = np.array([[1, 0, shift.dx / 2], [0, 1, shift.dy / 2]], dtype=np.float32)
        try:
            _, affine = cv2.findTransformECC(reference, proxy, translation.copy(), cv2.MOTION_AFFINE, criteria, None, 3)
        except cv2.error:
            continue
        if not np.isfinite(affine).all() or np.linalg.norm(affine[:, :2] - identity, ord=2) > 0.04:
            continue

        flat = (translation @ grid_flat).reshape(2, height, width)
        warped = (affine @ grid_flat).reshape(2, height, width)
        max_displacement = 2 * np.linalg.norm(warped - grid[:2], axis=0).max()
        max_correction = 2 * np.linalg.norm(warped - flat, axis=0).max()
        if max_displacement > max_shift or not 0.15 <= max_correction <= 3:
            continue

        # 两个模型在同一有效区比较，避免边界变化影响误差。
        valid = ((flat[0] >= 2) & (flat[0] < width - 2) & (flat[1] >= 2) & (flat[1] < height - 2)
                 & (warped[0] >= 2) & (warped[0] < width - 2) & (warped[1] >= 2) & (warped[1] < height - 2))
        if valid.mean() < 0.5:
            continue
        before = cv2.remap(proxy, flat[0], flat[1], cv2.INTER_CUBIC)[valid] - reference[valid]
        after = cv2.remap(proxy, warped[0], warped[1], cv2.INTER_CUBIC)[valid] - reference[valid]
        if np.mean(np.abs(after)) < 0.97 * np.mean(np.abs(before)):
            dx, dy = (affine[:, :2] @ center + affine[:, 2] - center) * 2
            refined[-1] = Shift(float(dx), float(dy), shift.confidence, tuple(map(float, affine[:, :2].ravel())))
    return refined


def refine_local(
    frames: list[np.ndarray], cfa: np.ndarray, shifts: list[Shift | None]
) -> list[LocalMotion | None]:
    reference = _green_proxy(frames[0], cfa)
    height, width = reference.shape
    if min(height, width) < 64:
        return [None] * len(shifts)
    low, high = np.percentile(reference, (2, 98))
    if high - low < 0.02:
        return [None] * len(shifts)

    def grayscale(image: np.ndarray) -> np.ndarray:
        scaled = (image - low) * (240 / (high - low)) + 8
        return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8)

    reference_u8 = grayscale(reference)
    yy, xx = np.indices(reference.shape, dtype=np.float32)
    x_knots = np.linspace(0, width - 1, (width - 1) // 16 + 2, dtype=np.float32)
    y_knots = np.linspace(0, height - 1, (height - 1) // 16 + 2, dtype=np.float32)
    points = np.stack(np.meshgrid(x_knots, y_knots), axis=-1).reshape(-1, 1, 2)
    knot_shape = (len(y_knots), len(x_knots))
    center = np.array([(width - 1) / 2, (height - 1) / 2], dtype=np.float32)
    result = [None]
    for frame, shift in zip(frames[1:], shifts[1:], strict=True):
        result.append(None)
        if shift is None:
            continue
        linear = (np.eye(2, dtype=np.float32) if shift.linear is None
                  else np.array(shift.linear, dtype=np.float32).reshape(2, 2))
        translation = center - linear @ center + np.array([shift.dx / 2, shift.dy / 2], dtype=np.float32)
        warp = np.column_stack((linear, translation))
        proxy = _green_proxy(frame, cfa)
        aligned = cv2.warpAffine(proxy, warp, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        aligned_u8 = grayscale(aligned)
        # 直接跟踪反向残差，采样时由当前帧坐标查回参考帧。
        tracked, forward_ok, _ = cv2.calcOpticalFlowPyrLK(
            aligned_u8, reference_u8, points, None, winSize=(25, 25), maxLevel=0
        )
        returned, backward_ok, _ = cv2.calcOpticalFlowPyrLK(
            reference_u8, aligned_u8, tracked, None, winSize=(25, 25), maxLevel=0
        )
        residual = (tracked - points).reshape(-1, 2)
        fb_error = np.linalg.norm((returned - points).reshape(-1, 2), axis=1)
        source_knots = points[:, 0] @ linear.T + translation
        inner = np.array([width, height]) - 14
        valid = ((source_knots >= 13) & (source_knots < inner)).all(axis=1)
        valid &= ((tracked[:, 0] >= 13) & (tracked[:, 0] < inner)).all(axis=1)
        valid &= (forward_ok[:, 0] != 0) & (backward_ok[:, 0] != 0)
        valid &= (fb_error < 0.30) & (np.linalg.norm(residual, axis=1) < 2.5)
        if np.count_nonzero(valid) < 6:
            continue
        weights = np.where(valid, 1 - np.minimum(fb_error, 0.30) / 0.30, 0).astype(np.float32)
        weighted = np.where(valid[:, None], residual, 0) * weights[:, None]
        numerator = cv2.GaussianBlur(weighted.reshape(*knot_shape, 2), (3, 3), 0.65)
        support = cv2.GaussianBlur(weights.reshape(knot_shape), (3, 3), 0.65)
        offsets = numerator * (2 / np.maximum(support, 0.25))[..., None]
        candidate = LocalMotion(offsets, reference.shape)
        delta = candidate.at(2 * xx + 0.5, 2 * yy + 0.5) * 0.5
        source_x = linear[0, 0] * xx + linear[0, 1] * yy + translation[0]
        source_y = linear[1, 0] * xx + linear[1, 1] * yy + translation[1]
        valid = ((source_x >= 4) & (source_x < width - 4) & (source_y >= 4) & (source_y < height - 4)
                 & (xx >= 4) & (xx < width - 4) & (yy >= 4) & (yy < height - 4))
        if valid.mean() < 0.5:
            continue
        predicted = cv2.remap(reference, xx + delta[..., 0], yy + delta[..., 1], cv2.INTER_CUBIC)
        before = np.mean(np.abs(aligned[valid] - reference[valid]))
        after = np.mean(np.abs(aligned[valid] - predicted[valid]))
        if after < 0.98 * before:
            result[-1] = candidate
    return result


_ALIASES = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


def _phase_gram(offsets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    phases = np.exp(2j * np.pi * (offsets @ _ALIASES.T))
    return phases.conj().swapaxes(-1, -2) @ (weights[..., None] * phases)


def phase_coverage(shifts: list[Shift | None]) -> dict[str, float]:
    """用位移相位估计理想 2× 灰度网格的采样覆盖。"""
    accepted = [shift for shift in shifts if shift is not None]
    offsets = np.array([(shift.dx, shift.dy) for shift in accepted])
    weights = np.array([shift.confidence for shift in accepted])
    weights /= weights.sum()
    # 理想 2× 网格有四个混叠分量，最弱的分量决定联合覆盖下界。
    gram = _phase_gram(offsets, weights)
    return {
        "horizontal": float(np.clip(1 - abs(gram[0, 1]), 0, 1)),
        "vertical": float(np.clip(1 - abs(gram[0, 2]), 0, 1)),
        "joint_min_eigenvalue": float(np.clip(np.linalg.eigvalsh(gram)[0], 0, 1)),
    }


def phase_coverage_map(
    shape: tuple[int, int], shifts: list[Shift | None], local_fields: list[LocalMotion | None] | None = None,
) -> np.ndarray:
    height, width = shape
    rows, cols = (height + 31) // 32, (width + 31) // 32
    y, x = np.meshgrid(
        (np.arange(rows) + 0.5) * height / rows - 0.5,
        (np.arange(cols) + 0.5) * width / cols - 0.5,
        indexing="ij",
    )
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    reference = np.stack((x, y), axis=-1)
    offsets, weights = [], []
    fields = local_fields if local_fields is not None else [None] * len(shifts)
    for shift, local in zip(shifts, fields, strict=True):
        if shift is None:
            continue
        linear = np.eye(2) if shift.linear is None else np.asarray(shift.linear).reshape(2, 2)
        # 先反解局部残差，再把参考区域中心映射到本帧采样坐标。
        nominal = reference if local is None else reference - local.at(x, y)
        sensor = (nominal - center) @ linear.T + center + (shift.dx, shift.dy)
        inside = ((sensor >= 0) & (sensor < (width - 1, height - 1))).all(axis=-1)
        offsets.append(sensor - reference)
        weights.append(inside * shift.confidence)
    if not weights:
        return np.zeros(shape, dtype=np.float32)
    weights = np.stack(weights, axis=-1)
    weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-12)
    gram = _phase_gram(np.stack(offsets, axis=-2), weights)
    coverage = np.linalg.eigvalsh(gram)[..., 0].clip(0, 1).astype(np.float32)
    return cv2.resize(coverage, (width, height), interpolation=cv2.INTER_LINEAR)
