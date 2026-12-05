from pathlib import Path

import cv2
import numpy as np


def read_burst(
    paths: list[Path], crop: int, origin_xy: tuple[int, int] | None = None
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, tuple[int, int]]:
    import rawpy

    frames = []
    expected_shape = None
    cfa = white_balance = origin = None
    for path in paths:
        with rawpy.imread(str(path)) as raw:
            visible = raw.raw_image_visible
            if visible.ndim != 2 or raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
                raise ValueError(f"需要 2×2 Bayer RAW DNG: {path}")
            if expected_shape is None:
                expected_shape = visible.shape
            if visible.shape != expected_shape or min(visible.shape) < crop:
                raise ValueError(f"帧尺寸不一致或小于裁块 {crop}: {path}")
            height, width = visible.shape
            if origin_xy is None:
                x, y = (width - crop) // 2, (height - crop) // 2
            else:
                x, y = origin_xy
            if not (0 <= x <= width - crop and 0 <= y <= height - crop):
                raise ValueError(f"裁块 ({x}, {y}, {crop}, {crop}) 超出 RAW 有效区 {width}×{height}: {path}")
            top, left = raw.sizes.top_margin + y, raw.sizes.left_margin + x
            pattern = np.array([[raw.raw_color(top + row, left + col) for col in range(2)] for row in range(2)])
            desc = raw.color_desc.decode("ascii")
            names = [desc[channel] for channel in pattern.ravel()]
            if sorted(names) != ["B", "G", "G", "R"] or names[0] == names[1] or names[0] == names[2]:
                raise ValueError(f"未识别的 Bayer 排列 {names}: {path}")
            channels = np.array(["RGB".index(name) for name in names], dtype=np.int32).reshape(2, 2)
            if cfa is None:
                cfa, origin = channels, (x, y)
                gains = np.asarray(raw.camera_whitebalance, dtype=np.float32)
                white_balance = np.array([gains[desc.index(channel)] for channel in "RGB"])
                if np.isfinite(white_balance).all() and np.all(white_balance > 0):
                    white_balance /= white_balance[1]
                else:
                    white_balance = np.ones(3, dtype=np.float32)
            elif not np.array_equal(channels, cfa):
                raise ValueError(f"CFA 排列不一致: {path}")
            black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
            white = raw.camera_white_level_per_channel
            white = np.asarray(white if white is not None else [raw.white_level] * len(black), dtype=np.float32)
            white = np.where(white > black, white, raw.white_level)
            if np.any(white[pattern] <= black[pattern]):
                raise ValueError(f"无效的传感器黑白电平: {path}")
            values = visible[y:y + crop, x:x + crop].astype(np.float32)
            for row, col in np.ndindex(2, 2):
                channel = pattern[row, col]
                plane = values[row::2, col::2]
                plane -= black[channel]
                plane /= white[channel] - black[channel]
            frames.append(np.clip(values, 0, 1))
    return frames, cfa, white_balance, origin


def write_preview(path: Path, linear: np.ndarray, balance: np.ndarray) -> None:
    rgb = np.clip(linear * balance, 0, 1)
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb**(1 / 2.4) - 0.055)
    pixels = np.rint(srgb[..., ::-1] * 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError(f"PNG 编码失败: {path}")
    path.write_bytes(encoded.tobytes())
