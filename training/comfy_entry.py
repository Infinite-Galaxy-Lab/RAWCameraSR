import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    commands = {'train': 'train.py', 'compare': 'compare.py', 'calibration': 'calibration.py'}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit('用法: run-comfy.ps1 {train|compare|calibration} [参数]')
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        raise SystemExit('请通过 run-comfy.ps1 启动，启用 -I -S -B。')

    training = Path(__file__).resolve().parent
    packages = Path(sys.base_prefix) / 'Lib' / 'site-packages'
    dependencies = training / '.comfy-deps'
    if not (packages / 'torch').is_dir() or not (dependencies / 'rawpy').is_dir():
        raise SystemExit('缺少 ComfyUI PyTorch 或项目 rawpy 依赖，请按 README 配置。')

    # 直接读取套件目录，跳过 .pth 和 sitecustomize。
    sys.path.extend(map(str, (training, training.parent / 'prototype' / 'src', dependencies, packages)))
    for variable, cache in (('CUDA_CACHE_PATH', 'cuda'), ('TORCH_HOME', 'torch')):
        path = training / '.runtime-cache' / cache
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)

    script = training / commands[sys.argv[1]]
    sys.argv[1] = str(script)
    del sys.argv[0]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
