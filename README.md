# RAWCameraSR

RAWCameraSR 是面向 Android 的手持 RAW 连拍超分辨率项目。它利用帧间亚像素位移重建 2× 宽高的图像。当前实现是可运行的桌面裁块原型，整图处理、Android 采集和移动端加速仍在规划中。

## 免训练 RAW 超分

`prototype/` 是可独立运行的 CPU 原型。它把连拍帧对齐到参考坐标，再通过 Bayer 采样和像素面积积分预测原始观测，用鲁棒残差反投影估计 2× 线性 RGB。整个流程仅需逐帧 DNG 或内置合成数据。训练模块复用同一套物理算子。

求解器见 [reconstruction.py](prototype/src/rawcamera_sr/reconstruction.py)，桌面入口为 `rawcamera-sr`。

## 运行原型

需要 Python 3.11 或更高版本和 `uv`。在仓库根目录运行：

```powershell
uv sync --locked --project prototype
uv run --locked --project prototype rawcamera-sr benchmark --out out/benchmark --crop 192 --pixel-area
uv run --locked --project prototype rawcamera-sr dng path/to/burst --out out/first-burst --crop 320
```

`benchmark` 生成带真值的合成连拍，输出单帧和多帧 2× 重建的预览及线性 RGB PSNR，无需下载样本。用 `--stationary` 验证同相位回退。

`dng` 读取同一镜头和分辨率的逐帧 Bayer DNG，建议输入 8–12 帧并保持对焦和曝光固定。默认重建中心裁块，可用 `--origin X Y` 选择左上角，用 `--local-motion` 试用局部配准。输出包含预览 PNG、相机线性 RGB、观测权重和 JSON 诊断数据。预览仅做白平衡与显示曲线，用于算法对比。

## 轻量模型

`training/` 复用原型的 RAW 算子，训练一个 6,252 参数的残差网络。下面的 Windows 示例使用本机已有的 ComfyUI Python 和 CUDA PyTorch。将 `RAWCAMERA_COMFY_PYTHON` 设置为相应的解释器路径。附加依赖与缓存位于项目内。

```powershell
$env:RAWCAMERA_COMFY_PYTHON = 'path/to/ComfyUI/python/python.exe'
uv --no-config pip install --python $env:RAWCAMERA_COMFY_PYTHON --target training/.comfy-deps --cache-dir training/.uv-cache --no-deps --only-binary ':all:' 'rawpy==0.28.0'
.\training\run-comfy.ps1 train --out out/hybrid/run
.\training\run-comfy.ps1 compare --weights out/hybrid/run/weights.pt --out out/hybrid/synthetic
```

默认从程序纹理生成训练数据。另有独立的 Python 3.12 / CUDA 12.8 环境定义在 `training/pyproject.toml`。模型权重和实拍样本按本地输入处理。算法结构和验证口径见 [轻量重建](docs/learned-reconstruction.md)。

## 文档与开源依赖

- [技术设计](docs/design.md) 记录 RAW 观测模型、端侧选型和回退策略。
- [开发计划](docs/roadmap.md) 给出从实拍评测到 Android 实机验证的验收顺序。
- 图像算子和 RAW 解码所用开源项目包括 [OpenCV](https://github.com/opencv/opencv)、[rawpy](https://github.com/letmaik/rawpy) 和 [LibRaw](https://github.com/LibRaw/LibRaw)。
