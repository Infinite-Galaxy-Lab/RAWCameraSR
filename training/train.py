import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from calibration import load_profiles
from data import image_paths, prepare_examples, simulate
from model import BASE_ITERATIONS, ResidualModel, phase_gain, refine
from rawcamera_sr.synthetic import psnr


VALIDATION_SEED = 2410


def train(args) -> None:
    torch.manual_seed(41)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    on_cuda = device.type == 'cuda'
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        print(torch.cuda.get_device_name(device), torch.__version__, flush=True)
    train_images = image_paths(args.images / 'train') if args.images else []
    val_images = image_paths(args.images / 'val') if args.images else []
    profiles = load_profiles(args.noise_profiles) if args.noise_profiles else None
    started = time.perf_counter()
    inputs, targets = prepare_examples(41, args.samples, args.patch, train_images, profiles)
    inputs, targets = torch.from_numpy(inputs), torch.from_numpy(targets)
    prepare_seconds = time.perf_counter() - started
    model = ResidualModel().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=on_cuda)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00005)
    started = time.perf_counter()
    for step in range(args.steps):
        indexes = torch.randint(len(inputs), (args.batch,))
        x = inputs[indexes].to(device=device, memory_format=torch.channels_last)
        target = targets[indexes].to(device=device, memory_format=torch.channels_last)
        gain = phase_gain(x[:, -1:]).clamp(0, 1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=on_cuda):
            delta = F.pixel_shuffle(model(x), 2).float()
        pred = (F.pixel_shuffle(x[:, :12], 2) + F.interpolate(gain, scale_factor=2) * delta).clamp(0, 1)
        error = (pred - target)[:, :, 12:-12, 12:-12]
        loss = error.square().mean()
        loss += 0.10 * (error.diff(dim=2).square().mean() + error.diff(dim=3).square().mean())
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            print(f'{step + 1}/{args.steps} loss={loss.item():.6f}', flush=True)
    if on_cuda:
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - started
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict()}, args.out / 'weights.pt')
    model.eval()
    rng = np.random.default_rng(VALIDATION_SEED)
    cases = []
    for _ in range(args.validation):
        burst, coverage, target = simulate(rng, args.patch, val_images, profiles)
        base = burst.solve(BASE_ITERATIONS)
        result, gain = refine(model, burst, base, coverage, device)
        anchor = burst.solve(36)
        cases.append((psnr(burst.baseline, target), psnr(base, target), psnr(anchor, target), psnr(result, target), gain))
    scores = np.asarray(cases)
    report = {
        'source': 'images' if args.images else 'procedural',
        'noise_profiles': str(args.noise_profiles) if args.noise_profiles else None,
        'device': torch.cuda.get_device_name(device) if on_cuda else str(device),
        'pytorch': torch.__version__,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'steps': args.steps,
        'batch': args.batch,
        'raw_patch_size': args.patch,
        'train_patches': args.samples,
        'validation_patches': args.validation,
        'prepare_seconds': prepare_seconds,
        'train_seconds': training_seconds,
        'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if on_cuda else None,
        'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20 if on_cuda else None,
        'mean_psnr_db': dict(zip(('single', 'physics_8', 'physics_36', 'hybrid'), scores[:, :4].mean(axis=0).tolist())),
        'hybrid_wins_vs_physics_36': int(np.count_nonzero(scores[:, 3] > scores[:, 2])),
        'nonzero_line_search_steps': int(np.count_nonzero(scores[:, -1])),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / 'train-report.json').write_text(text + '\n', encoding='utf-8')
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--images', type=Path, help='含 train 和 val 子目录的授权 sRGB 原图')
    parser.add_argument('--noise-profiles', type=Path, help='calibration.py 导出的 RAW 噪声系数')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--patch', type=int, default=64)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--validation', type=int, default=32)
    args = parser.parse_args()
    if args.patch < 24 or min(args.batch, args.samples, args.steps, args.validation) < 1:
        parser.error('patch 至少为 24，其他计数必须为正数')
    train(args)


if __name__ == '__main__':
    main()
