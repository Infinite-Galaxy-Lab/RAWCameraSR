import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import BASE_ITERATIONS, ResidualModel, refine
from rawcamera_sr import synthetic
from rawcamera_sr.motion import estimate_shifts, phase_coverage, phase_coverage_map, refine_affine, refine_local
from rawcamera_sr.raw_io import read_burst, write_preview
from rawcamera_sr.reconstruction import prepare_burst


def compare(args) -> dict:
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = ResidualModel().to(device, memory_format=torch.channels_last).eval()
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    truth = None
    if args.input:
        paths = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() == '.dng')
        if len(paths) < 2:
            raise ValueError('输入目录至少需要两张源 DNG')
        frames, cfa, balance, origin = read_burst(paths, args.crop, tuple(args.origin) if args.origin else None)
        shifts = estimate_shifts(frames, cfa, args.max_shift)
        shifts = refine_affine(frames, cfa, shifts, args.max_shift)
    else:
        frames, truth, _ = synthetic.make_burst(args.crop, args.stationary, pixel_area=True)
        cfa, balance, origin = synthetic.CFA, np.ones(3, dtype=np.float32), None
        shifts = estimate_shifts(frames, cfa, args.max_shift)
    fields = refine_local(frames, cfa, shifts) if args.local_motion or args.score_local else None
    local_fields = fields if args.local_motion else None
    holdout = set(args.holdout)
    if holdout and (min(holdout) < 2 or max(holdout) > len(frames)):
        raise ValueError('留出帧从 1 起编号，且不能包含参考帧')
    fitting_shifts = [None if i in holdout else shift for i, shift in enumerate(shifts, 1)]
    coverage = phase_coverage(fitting_shifts)['joint_min_eigenvalue']
    phase = phase_coverage_map(frames[0].shape, fitting_shifts, local_fields) if args.local_phase else coverage
    started = time.perf_counter()
    burst = prepare_burst(frames, cfa, fitting_shifts, pixel_area=True, local_fields=local_fields)
    prepare_s = time.perf_counter() - started
    started = time.perf_counter()
    base = burst.solve(BASE_ITERATIONS)
    short_s = time.perf_counter() - started
    started = time.perf_counter()
    hybrid, step = refine(model, burst, base, phase, device)
    refine_s = time.perf_counter() - started
    started = time.perf_counter()
    long = burst.solve(36)
    long_s = time.perf_counter() - started
    images = {'single': burst.baseline, 'physics_8': base, 'physics_36': long, 'hybrid': hybrid}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rgb in images.items():
        write_preview(args.out / f'{name}.png', rgb, balance)
    report = {
        'input': str(args.input) if args.input else 'synthetic benchmark',
        'weights': str(args.weights),
        'inference_device': str(device),
        'raw_crop': args.crop,
        'origin_xy': origin,
        'fitting_frames': len(burst.samples),
        'holdout_indices': sorted(holdout),
        'scoring_motion': ('local' if args.score_local else 'affine') if holdout else None,
        'phase_coverage': coverage,
        'local_phase_range': [float(phase.min()), float(phase.max())] if args.local_phase else None,
        'local_fit_frames': sum(field is not None and shift is not None
                                for field, shift in zip(local_fields or [None] * len(shifts), fitting_shifts, strict=True)),
        'correction_step': step,
        'seconds': {'prepare': prepare_s, 'physics_8': short_s, 'refinement': refine_s, 'physics_36': long_s},
    }
    if truth is not None:
        report['psnr_db'] = {name: synthetic.psnr(rgb, truth) for name, rgb in images.items()}
    if holdout:
        scoring_shifts = [shift if i in holdout else None for i, shift in enumerate(shifts, 1)]
        scoring = prepare_burst(frames, cfa, scoring_shifts, pixel_area=True,
                                local_fields=fields if args.score_local else None)
        report['scoring_frames'] = len(scoring.samples)
        report['holdout_raw_mae'] = {}
        for name, rgb in images.items():
            residuals = scoring.residuals(rgb)
            samples = sum(error.size for error in residuals)
            if samples:
                report['holdout_raw_mae'][name] = sum(float(np.abs(error).sum(dtype=np.float64)) for error in residuals) / samples
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--crop', type=int, default=192)
    parser.add_argument('--origin', nargs=2, type=int)
    parser.add_argument('--max-shift', type=float, default=48)
    parser.add_argument('--stationary', action='store_true')
    parser.add_argument('--local-phase', action='store_true', help='按局部采样相位限制网络修正')
    parser.add_argument('--local-motion', action='store_true', help='拟合使用局部位移，评分仍用共用仿射')
    parser.add_argument('--score-local', action='store_true', help='用同一组局部位移给所有留出帧结果评分')
    parser.add_argument('--holdout', type=int, nargs='*', default=[])
    args = parser.parse_args()
    if not 64 <= args.crop <= 512 or args.crop % 2:
        parser.error('crop 必须是 64–512 的偶数')
    if args.score_local and not args.holdout:
        parser.error('--score-local 需要 --holdout')
    text = json.dumps(compare(args), ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / 'report.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
