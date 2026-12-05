# RAWCameraSR 技术设计

## 目标与阶段

Android 手机手持连拍同一场景，利用 Bayer RAW 之间不同的亚像素采样位置恢复细节。以天玑 9400+ 为首台实机，随后验证骁龙。桌面先跑通可度量的 2× 裁块重建，再扩展到整图、输出与相机。输出 2× 表示宽高各翻倍。有效解析力用真实纹理和分辨率卡测量。

## 技术选型与模块

| 目录 | 职责 | 技术 |
| --- | --- | --- |
| `prototype/` | DNG 导入、CPU 算法原型、合成真值评测 | Python、NumPy、OpenCV、rawpy/LibRaw |
| `core/`（拟建） | 线性 RAW 数据契约、运动估计、重建、瓦片调度 | C++20/CMake，先标量或 SIMD CPU，再按热点写 Vulkan compute |
| `android/`（拟建） | 相机、拍摄流程、JNI、存储与预览 | Kotlin/Camera2、NDK、Gradle；先覆盖 arm64-v8a |
| `training/` | 轻量残差模型训练与独立画质评测 | Python 3.12、PyTorch CUDA。见[训练方案](learned-reconstruction.md) |
| `docs/` | 算法、设备能力、评测方法与技术决策 | Markdown |

`android/` 通过 JNI 将相机数据和拍摄元数据交给 `core/`。桌面工具和以后其他平台复用同一 C++ 核。Python 原型继续作为行为和离线评测参考。保留每帧的有效区、CFA 相位、黑白电平、曝光、增益、方向、时间戳和相机标定。Camera2 先探测 `RAW`、分辨率、帧时长及输出组合，按 `SENSOR_TIMESTAMP` 匹配同次捕获的 RAW buffer 和 capture result。跨时钟同步须额外核对 `SENSOR_INFO_TIMESTAMP_SOURCE`。固定逻辑镜头、曝光和对焦。用 ImageReader 管理背压，及时释放帧。单帧落盘可用 `DngCreator`；成片输出需要单独处理色彩、方向和元数据，先做 JPEG，再验 Linear DNG 互操作性。

## 端侧推理和回退

- **模型运行时选 LiteRT CompiledModel。** Android 15 弃用 NNAPI。ONNX 可用于模型交换，ONNX Runtime QNN EP 可作骁龙上的备选对照。LiteRT 官方文档给出 MediaTek NeuroPilot 和 Qualcomm AI Engine Direct 的 AOT/JIT 路径。MediaTek 列表里有 Dimensity 9400（MT6991）。9400+ 的具体 ROM、运行库装载和实际 NPU 委派由真机验收。首轮用固定形状小模型和官方示例验证设备端编译。分别记录运行库装载、算子委派、编译与纯推理耗时。产品部署单独验证 Google Play On-device AI 的 AI Pack 下发及无 NPU 运行库时的回退。
- **重建执行。** CFA 采样、几何变换、鲁棒求解和 I/O 分块留在 C++，用 CPU 做可验收基线和兜底，再按内存带宽与耗时选择 Vulkan 热点。Android GPU 不可用或初始化失败时切换 CPU。
- **模型执行。** 若轻量先验能改善动态场景或降低迭代次数，部署固定尺寸标准卷积模型。用同一批瓦片比对 NPU、LiteRT GPU、CPU 的端到端耗时、峰值内存和输出误差。设备探测、编译、运行或输出校验失败时按 NPU → GPU → CPU 回退，并记录实际后端与原因。关闭先验也可通过基础重建完成出图。优先测 FP16；INT8 要通过低照细节、暗部色偏和量化误差验证。

## 重建模型

候选输出 `X` 是参考帧坐标上的 2× 相机线性 RGB。对每个原始 Bayer 样本，用 `Aᵢ` 将 `X` 变换到第 `i` 帧，按传感器像素足迹积分，按 CFA 选通道，得到预测 `AᵢX`。用遮挡、饱和、运动和噪声权重约束它与原始 `yᵢ` 的残差，再加以参考图为中心的弱先验和色差梯度惩罚。更新方向来自 `Aᵢᵀ` 对观测残差的反投影。Farsiu 等人的多帧去马赛克与超分是该类观测模型的公开先例。RAWCameraSR 自行实现采样算子、权重、优化器和部署。

对齐后，在归一化线性域求解：

$$
\min_{0 \le X \le 1}\;
\sum_i \frac{q_i}{\sum_j q_j}\sum_{p\in V_i}\rho_\delta((A_iX)_p-y_{i,p})
+\tfrac{\lambda_a}{2}\|X-X_0\|_2^2
+\tfrac{\lambda_c}{2}\big(\|\nabla(R-G)\|_2^2+\|\nabla(B-G)\|_2^2\big)
$$

`Vᵢ` 为参考画幅内的未饱和观测，`qᵢ` 为帧配准置信度，`X₀` 为单帧估计。下一版为每个观测引入局部运动置信度及噪声方差。本项目围绕观测模型及其伴随反复校正整幅估计，可直接测量结果与输入 RAW 的一致性。

桌面原型以低通绿通道估计平移。DNG 路径随后尝试亚像素仿射精化，在同一有效区比较误差，并限制变形幅度。观测模型用轴对齐的面积平均近似传感器像素足迹，适用于小幅仿射。正投影先做共享的 2×2 盒式滤波，再从半像素错开的网格上采样。反投影按相反顺序施加伴随算子。CPU 求解使用对角预条件、投影梯度与动量更新。单帧对照为 OpenCV 边缘感知去马赛克加双三次放大。诊断用裁块中心位移对理想 2× 灰度采样的四个混叠相位构造 Gram 矩阵，报告最小特征值作为二维采样覆盖指标。输出相机线性 RGB，预览应用白平衡和显示曲线。

后续把多帧运动从全局仿射下放到分块局部仿射网格，以前后向一致性和局部几何残差拒绝错误匹配。加入光学 PSF 和 `σ²(y)=a·y+b` 噪声模型。针对重复采样位置，估计各瓦片局部采样矩阵或其近似的可观测性，用它平滑调整高频更新强度和单帧先验占比。该步骤可抑制无相位覆盖区域的伪细节，并为瓦片迭代提前停止提供依据。与公开方法、同一连拍的实际解析力和资源消耗对照后，再评估能否达到更高画质和效率。

## 免训练高画质路线

实验路径 `dng --local-motion` 在仿射补偿后用稀疏 LK 估计反向残差。以往返误差筛选控制点，用带置信度的局部插值生成位移网格。候选网格须改善共同有效区的配准误差。网格直接进入 RAW 正投影和伴随算子。局部平移估计会在纯平移或周期纹理上过拟合，当前由调用者选用。

下一版让同一套成像算子支持按区域分配计算预算。先按局部几何误差、曝光和读噪声确定每个感光点的观测权重。分块估计亚像素相位覆盖，并区分亮度和色度的采样支撑。覆盖充足时，给数据项更多高频自由度。覆盖稀疏、遮挡或光学传递接近零时，提高参考约束，或回落到单帧估计。以帧间一致性验证局部位移，用实测或低自由度的镜头 PSF、横向色差参数改善正投影。

桌面高画质档可用多尺度迭代、较完整的成像模型和较大的瓦片预算。移动档从较粗解开始，按瓦片误差下降和相位支撑决定迭代次数。两档共用 CPU 参考实现、稀疏采样映射和局部滤波算子，Vulkan 负责投影、反投影和邻域计算。大模型训练与 NPU 依赖属于后续可选扩展。验收在相同裁切、亮度、输出尺度及锐化条件下比较单帧、纯物理重建和轻量模型，同时报告真实边缘解析力、伪影、端到端耗时和峰值内存。

## 待办和验收

- [x] 确定技术栈、模块边界、观测模型和端侧回退方案。
- [x] 跑通 2× 桌面 DNG 裁块和合成真值。核对四种 CFA、奇数裁块起点、位移符号、伴随算子、同相位对照和单帧回退。
- [ ] 用真机短连拍拍静态细纹理、低光、前景运动、近景视差和重复纹理，定位双影、彩边、重复相位及对焦变化。保留未融合 DNG 和同场景单帧。
- [ ] 加局部运动、相位支持度、噪声标定、镜头 PSF 与带 halo 的全图瓦片。记录同一输入的画质、耗时和峰值内存。
- [x] 在 RTX 5060 上验证轻量残差模型训练、合成真值和真实 DNG 留帧评测。
- [ ] 基于有许可的自然图和目标设备的 RAW 标定校准模型，完成受控实拍评测。
- [ ] 将通过评测的步骤移植到 C++，校验参考图和主要中间量的一致性。做端侧 Vulkan 热点与 CPU 回退。
- [ ] 做最小 Camera2 APK，实现 RAW 连拍、导入同样的离线 burst、C++ 成片、取消和预览。实测每帧匹配、缓存上限与中断恢复。
- [ ] 先用小卷积探针验证天玑 9400+、骁龙设备的 LiteRT NPU 和回退。只有画质或性能实验支持时，才加入实际先验模型并验收整链。

## 桌面验证

| 输入 | 单帧 PSNR | 自动对齐重建 PSNR | 已知位移重建 PSNR | 二维采样覆盖 |
| --- | ---: | ---: | ---: | ---: |
| 合成 12 帧，亚像素平移 | 26.87 dB | 35.15 dB | 35.17 dB | 0.729 |
| 合成 12 帧，采样位置固定 | 26.87 dB | 27.57 dB | 27.57 dB | < 0.001 |

合成场景采用连续纹理点采样和少量独立高斯噪声，自动配准误差为 0.017 个 RAW 像素。PSNR 计算避开边缘 12 个输出像素。实拍数据通路用工作区的 10 张 Nexus 6 DNG 只读验证，320×320 裁块输出 640×640，纳入参考帧和 8 帧匹配数据。真实 DNG 缺少高分辨率真值，此次记录只用于验证导入、配准和出图。

第 2 组实拍为纸面小字。命令 `uv run --locked --project prototype rawcamera-sr dng path/to/paper-burst --out out/paper --crop 512 --max-shift 48` 使用全部 10 帧，9 帧通过仿射精化，输出 1024×1024。留出 3、6、9 帧，仅用其余 7 帧重建。使用同一套对齐和面积采样投影预测留出帧，归一化 RAW 平均绝对误差从单帧的 0.01079，降到旧版的 0.01007 和新版的 0.00978。细字的视觉提升较小，亮度噪点有所改善。面积采样合成基准的 PSNR 为 28.45 dB（单帧）和 36.67 dB（自动对齐 12 帧）。

局部网格实验采用相同求解器、同一迭代次数。本地对照记录合成真值和 DNG 留出帧对比。纯平移是 36.68 → 36.26 dB，两档空间形变是 31.10 → 33.45 和 29.23 → 31.60 dB。屏幕组在共用局部投影下的留出 RAW 误差为 0.01302 → 0.00983，纸面组为 0.00984 → 0.00981。留出帧参加评分位姿估计，像素未用于求解成片。这两组实拍缺少可对照的高分辨率真值。

## 参考资料

- [Android Camera2 CaptureSession](https://developer.android.com/reference/android/hardware/camera2/CameraCaptureSession)、[DngCreator](https://developer.android.com/reference/android/hardware/camera2/DngCreator) 、[SENSOR_TIMESTAMP](https://developer.android.com/reference/android/hardware/camera2/CaptureResult#SENSOR_TIMESTAMP) 和 [NNAPI](https://developer.android.com/ndk/guides/neuralnetworks)
- [LiteRT NPU 部署](https://developers.google.com/edge/litert/next/npu)、[LiteRT on MediaTek](https://developers.google.com/edge/litert/next/mediatek)、[LiteRT on Qualcomm](https://developers.google.com/edge/litert/next/qualcomm) 和 [ONNX Runtime QNN EP](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)
- [Farsiu 等，Multiframe Demosaicing and Super-Resolution](https://people.duke.edu/~sf59/TIP_Demosaicing_Final.pdf)
- [Wronski 等，Handheld Multi-Frame Super-Resolution](https://research.google/pubs/handheld-multi-frame-super-resolution/)
