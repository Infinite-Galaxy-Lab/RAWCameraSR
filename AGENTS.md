# Repository Guidelines

## Project Scope

RAWCameraSR aims to build a mobile camera pipeline for handheld RAW burst super-resolution on a phone GPU or NPU. The current first-party implementation is a desktop Bayer burst prototype in `prototype/`. The Android app and portable C++ core are planned in `docs/design.md`.

## Source and Data

- `prototype/` contains the CPU reference and synthetic benchmark.
- `training/` contains training, noise calibration and model evaluation. `docs/` tracks design and validation plans.
- Keep captures, model weights, generated outputs, private references and local configuration outside Git. Stage only reviewed first-party files and cite public sources where used.

## Development and Validation

Run the repro commands in `README.md` with `uv` and the prototype lockfile. When adding first-party code, document its layout, prerequisites, and commands for running and testing it in `README.md`. For imaging experiments, record the input burst, parameters, and how to reproduce the output.

本机训练通过 `training/run-comfy.ps1` 读取 ComfyUI 自带的 Python 和 CUDA PyTorch。新增依赖、安装缓存和运行缓存放在项目目录。禁止向 ComfyUI 环境安装、升级或卸载套件。

## 每次开发的要求

- **正确性和验收。** 首要目标是写出正确、高质量的代码，完整交付用户要求的工作。通过功能的实际入口验证行为是否符合预期，并记录验证结果。
- **技术选型和项目结构。** 根据目标设备、部署条件和维护成本选择语言及架构。明确目录与模块的职责、接口和依赖方向，让逻辑易于定位、维护和复用。将影响后续开发的选型及取舍写入交接文档。
- **复用现有实现。** 在保证正确性的前提下，优先沿用仓库现有的类、方法、数据表示和 API。合并或移除代码时，保留调用方依赖的行为，除非任务明确要求改变。
- **保持可读和高效。** 使用准确的命名和清晰的控制流，按需拆开复杂分支与隐含假设。避免为减少行数而缩写变量名、压缩格式或堆叠单行表达式。仅在关键且不易看懂的地方写简短中文注释，说明原因、约束或边界条件。
- **按职责组织代码。** 优先采用能直接解决问题的实现。只有当辅助函数、工具函数或类能厘清职责或提供实际复用时，才引入额外抽象。避免模板式代码堆砌和不必要的间接调用。
- **按需新增测试。** 仅在用户要求、仓库规定，或现有测试会漏掉某个具体回归时添加新测试。根据改动运行相关的现有检查，必要时手动验证。

## 开发交接

每次开发开始前阅读根目录的 `HANDOFF.md`。结束时更新项目状态、关键决策、改动位置、验证命令及结果、未决事项与下一步。记录接手所需的事实，清理过时条目。

## 子智能体协作

- 网页搜索优先委派给子智能体，以减少主智能体的搜索调用费用。只有子智能体无法取得任务所需的可靠资料时，主智能体才自行补查。
- 可用 `task_executor` 做事实核查和按明确步骤执行，可用 `project_helper` 做网页检索、项目探索、代码定位或有界检查。主智能体负责核心算法、架构决策与最终集成。
- 单项任务最多启动五个子智能体。其中 `task_executor` 最多三个，`project_helper` 最多两个并发。沿用全局规范复用相关实例，并在工作结束后及时关闭。

## Change Review

Use short, descriptive commit subjects, such as `Document RAW burst input requirements`. In a proposed change, describe the design decision or behavior, cite any references used, and report the checks performed. For image-quality changes, include comparable outputs when available.
