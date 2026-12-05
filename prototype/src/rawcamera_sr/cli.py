import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rawpy import LibRawError

from . import synthetic
from .motion import Shift, estimate_shifts, phase_coverage, refine_affine, refine_local
from .raw_io import read_burst, write_preview
from .reconstruction import reconstruct


def _report_shifts(shifts: list[Shift | None]) -> list[dict | None]:
    return [asdict(shift) if shift is not None else None for shift in shifts]


def _benchmark(args, output: Path) -> dict:
    frames, truth, known = synthetic.make_burst(args.crop, args.stationary, pixel_area=args.pixel_area)
    estimated = estimate_shifts(frames, synthetic.CFA, args.max_shift)
    result, baseline, _ = reconstruct(frames, synthetic.CFA, estimated, args.iterations, pixel_area=args.pixel_area)
    oracle, _, _ = reconstruct(frames, synthetic.CFA, known, args.iterations, pixel_area=args.pixel_area)
    balance = np.ones(3, dtype=np.float32)
    output.mkdir(parents=True, exist_ok=True)
    for name, rgb in (("truth", truth), ("single", baseline), ("burst", result), ("known-shifts", oracle)):
        write_preview(output / f"{name}.png", rgb, balance)
    errors = [math.hypot(found.dx - expected.dx, found.dy - expected.dy)
              for found, expected in zip(estimated[1:], known[1:], strict=True) if found is not None]
    return {
        "frames": len(frames),
        "psnr_db": {"single": synthetic.psnr(baseline, truth), "burst": synthetic.psnr(result, truth),
                    "known_shifts": synthetic.psnr(oracle, truth)},
        "shift_rmse_px": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        "accepted_non_reference": len(errors),
        "known_shifts": _report_shifts(known),
        "estimated_shifts": _report_shifts(estimated),
        "phase_coverage": phase_coverage(estimated),
        "stationary": args.stationary,
        "sampling_model": "pixel_area" if args.pixel_area else "point",
    }


def _dng(args, output: Path, paths: list[Path]) -> dict:
    started = time.perf_counter()
    origin_xy = tuple(args.origin) if args.origin is not None else None
    frames, cfa, balance, origin = read_burst(paths, args.crop, origin_xy)
    decoded = time.perf_counter()
    shifts = estimate_shifts(frames, cfa, args.max_shift)
    shifts = refine_affine(frames, cfa, shifts, args.max_shift)
    local_fields = refine_local(frames, cfa, shifts) if args.local_motion else None
    aligned = time.perf_counter()
    result, baseline, support = reconstruct(frames, cfa, shifts, args.iterations, pixel_area=True, local_fields=local_fields)
    solved = time.perf_counter()
    if not np.isfinite(result).all():
        raise ValueError("重建结果含有非有限像素")
    output.mkdir(parents=True, exist_ok=True)
    write_preview(output / "single.png", baseline, balance)
    write_preview(output / "burst.png", result, balance)
    np.save(output / "burst-linear.npy", result, allow_pickle=False)
    np.save(output / "support.npy", support, allow_pickle=False)
    return {
        "frames": [str(path) for path in paths],
        "crop_origin_xy": origin,
        "sampling_model": "pixel_area",
        "local_motion_frames": sum(field is not None for field in (local_fields or [])),
        "affine_frames": sum(shift is not None and shift.linear is not None for shift in shifts),
        "stage_s": {
            "decode": round(decoded - started, 3),
            "align": round(aligned - decoded, 3),
            "reconstruct": round(solved - aligned, 3),
        },
        "cfa_rgb_indices": cfa.tolist(),
        "shifts": _report_shifts(shifts),
        "phase_coverage": phase_coverage(shifts),
        "accepted_non_reference": sum(shift is not None for shift in shifts[1:]),
        "mean_absolute_change_vs_single": float(np.mean(np.abs(result - baseline))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2× Bayer RAW 连拍超分桌面原型")
    commands = parser.add_subparsers(dest="mode", required=True)
    benchmark = commands.add_parser("benchmark", help="运行合成真值评测")
    benchmark.add_argument("--stationary", action="store_true", help="所有帧使用相同采样位置")
    benchmark.add_argument("--pixel-area", action="store_true", help="模拟传感器像素面积积分")
    dng = commands.add_parser("dng", help="重建目录内按名称排序的原始 DNG，首帧用作参考")
    dng.add_argument("input", type=Path)
    dng.add_argument("--local-motion", action="store_true", help="启用局部残差网格")
    dng.add_argument("--origin", nargs=2, type=int, metavar=("X", "Y"), help="裁块左上角，默认取中心")
    for command in (benchmark, dng):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--crop", type=int, default=256, help="输入裁块边长，64 至 512 的偶数")
        command.add_argument("--iterations", type=int, default=36)
        command.add_argument("--max-shift", type=float, default=12.0, help="最大帧间位移，单位为 Bayer 像素")
    args = parser.parse_args()
    if not 64 <= args.crop <= 512 or args.crop % 2:
        parser.error("--crop 必须是 64–512 的偶数")
    if args.iterations <= 0 or not math.isfinite(args.max_shift) or args.max_shift <= 0:
        parser.error("--iterations 和 --max-shift 必须为正")
    if args.mode == "dng":
        if not args.input.is_dir():
            parser.error("输入必须是含原始 DNG 的目录")
        paths = sorted(path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() == ".dng")
        if len(paths) < 2:
            parser.error("至少需要两张原始 DNG")
    started = time.perf_counter()
    try:
        report = _benchmark(args, args.out) if args.mode == "benchmark" else _dng(args, args.out, paths)
        report.update(crop=args.crop, iterations=args.iterations, elapsed_s=round(time.perf_counter() - started, 3))
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        (args.out / "report.json").write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, LibRawError) as error:
        parser.exit(1, f"{error}\n")
    print(text)


if __name__ == "__main__":
    main()
