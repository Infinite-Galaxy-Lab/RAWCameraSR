import argparse
import json
from pathlib import Path

import numpy as np
from tifffile import TiffFile


def read_noise_profile(path: Path) -> np.ndarray:
    with TiffFile(path) as image:
        pages = list(image.pages)
        for page in pages:
            if page.subifds:
                pages.extend(page.pages)
            noise = page.tags.get(51041)
            if noise is None:
                continue
            pairs = np.asarray(noise.value, dtype=np.float64).reshape(-1, 2)
            if len(pairs) == 1:
                pairs = np.repeat(pairs, 3, axis=0)
            colors = list(page.tags[50710].value) if 50710 in page.tags else [0, 1, 2]
            if pairs.shape != (3, 2) or sorted(colors) != [0, 1, 2]:
                raise ValueError(f'仅支持 RGB Bayer DNG NoiseProfile: {path}')
            if not np.isfinite(pairs).all() or np.any(pairs < 0):
                raise ValueError(f'无效 NoiseProfile: {path}')
            return pairs[np.argsort(colors)].astype(np.float32)
    raise ValueError(f'DNG 缺少 NoiseProfile: {path}')


def load_profiles(path: Path) -> np.ndarray:
    profiles = np.asarray(json.loads(path.read_text(encoding='utf-8'))['profiles'], dtype=np.float32)
    if profiles.ndim != 3 or profiles.shape[1:] != (3, 2) or not len(profiles):
        raise ValueError('NoiseProfile JSON 必须包含 N×3×2 系数')
    if not np.isfinite(profiles).all() or np.any(profiles < 0):
        raise ValueError('NoiseProfile 系数必须有限且非负')
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description='从逐帧 DNG 提取归一化 RAW 的每色噪声模型')
    parser.add_argument('input', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    paths = sorted({p for folder in args.input for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() == '.dng'})
    if not paths:
        parser.error('输入目录中没有 DNG')
    profiles = np.unique(np.stack([read_noise_profile(p) for p in paths]), axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({'frames': len(paths), 'profiles': profiles.tolist()}, indent=2)
    args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
