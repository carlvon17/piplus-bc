# Pi Plus Pro · 视觉避障与行为克隆

小派用头部 RGB-D 相机、IMU 和关节编码器绕过三个箱子。原版 BC 工程演示从静止起步到终点站稳，V2 工程把同一个避障策略接入 AMP 巡线，完成整圈赛道。

[运行与复现](docs/reproduction.md) · [整圈 V2](deploy/v2/README.md) · [训练结果](artifacts/bc/training.json) · [资源和许可](LICENSE.md)

## 直接在 BotLab 运行

**只看演示，任选一个 `.botlab.zip` 即可。** 两个工程各自包含机器人、场景、控制器和所需的 ONNX 模型。无需下载训练资源包、安装 Python 或重新训练。

| 工程 | 在源码包中选择的文件 | 运行后会看到什么 |
| --- | --- | --- |
| [直道三箱绕行](deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab/README.md) | [`deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab.zip`](deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab.zip) | 23 秒。小派从静止起步，依次绕过绿、黄、红三个箱子，在终点站稳。 |
| [整圈巡线避障 V2](deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab/README.md) | [`deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab.zip`](deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab.zip) | 82 秒。小派从 01 起点自动巡线，到三箱区减速、对正、绕行，再恢复巡线。 |

1. **取得工程 ZIP。** 下载了 `piplus-bc-source.zip` 或 GitHub 仓库压缩包时，只解压外层一次，保留表中的 `.botlab.zip` 原样。也可以点击表中的文件链接，在 GitHub 文件页选择 **Download raw file** 单独下载。
2. **打开工程。** 进入 [BotLab 网页版](https://botlab.enkeebot.com)，选择 **文件 → 打开工程文件 / ZIP…**，选中表中一个 `.botlab.zip`。导入时请勿选择外层源码包、训练资源包或旁边的同名源码目录。
3. **运行仿真。** 确认工程名为「小派 Pi Plus Pro · 直道三箱绕行」或「小派 Pi Plus Pro · 整圈巡线避障 V2」，保持编辑模式，点击顶部 **▶ 运行**。机器人会自动行走，无需手柄。运行中点 **重置** 可从起点重新开始，结束后点 **重播**。

想看整圈版何时切换控制器，可在「指标」面板观察「模式」。数值为 2 时由 BC 接管避障。详细说明见[整圈版交接过程](deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab/README.md)。

## 训练资源与复现

当前 `./reproduce.sh train` 在初训和细化时只拟合专家给出的 22 个关节目标角残差。动作分支和视觉分支各用半个批次，共享解码器，保留 32 维隐向量，取消两分支之间的隐空间对齐损失。部署仍只用视觉分支。

单独的 `piplus-bc-assets.private.zip` 只包含 **BC 最终权重** `artifacts/bc/261228/refine/actor.pt` 和 **213 条参考动作**（176 条训练、36 条验证、1 条校准）。[动作清单](data/motions/manifest.json)、训练配置和验证记录随源码提供。要复训或核对原版权重，请按[恢复说明](docs/reproduction.md#恢复资源)操作。

## 检查源码

仅检查源码和交接逻辑时可直接运行以下命令。

```bash
python3 -m venv .venv-test
source .venv-test/bin/activate
python -m pip install PyYAML
./reproduce.sh test
```

在已有训练环境的机器上直接运行 `./reproduce.sh test`。测试直接读取两个工程 ZIP。未安装 ONNX Runtime 时跳过两项推理测试。恢复资源并安装依赖后，运行 `./reproduce.sh check` 核对最终权重、动作库和两个 BotLab 包。教师反馈缓存由复训程序按需生成，已有缓存时会一并核验。

## 策略如何工作

```mermaid
flowchart LR
    C["头部 RGB-D · 25 Hz"] --> P["高度图和白线特征"]
    P --> B["BC 避障"]
    S["IMU、关节状态、相对目标"] --> B
    C --> L["V2 白线与障碍测量"]
    L --> A["AMP 巡线与对正"]
    A --> H["V2 控制权切换"]
    B --> H
    H --> J["22 个关节目标角 · 50 Hz"]
```

直道工程全程由 BC 控制。V2 巡线时由 AMP 控制，检测到前方凸起后先减速对正，再让 BC 接管。两版都用 `rgbd.onnx` 计算高度图和白线特征，`supervised.onnx` 执行监督策略。全局位姿和箱体真值只用于外部评分或显示。

## 固定实验

随附的 BC 权重、BotLab 演示和下列成绩来自启用隐空间对齐的原版实验（权重系数 0.1）。训练种子为 `261228`。176 条训练动作、36 条验证动作和 1 条校准动作各自独立。先监督训练 5,000 步，再细化 3,000 步，部署使用视觉分支。未进行世界模型联合训练。

- [原版 BC 验证](artifacts/bc/261228/refine/validation_native.json)中 36 个场景全部通关，其中 31 个全程满足 10 cm 余量标准。
- [V2 整圈验证](deploy/v2/README.md)中 01、02、03 三个起点均通关。无箱场景全程巡线。
- 10 cm 是参考动作筛选和评估标准。策略没有硬性距离保证。结果仅来自仿真，未做真机验证。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [src/piplus_bc](src/piplus_bc) | 监督训练、仿真、机器人与传感器、动作生成、部署和评测 |
| [data](data) | [动作清单](data/motions/manifest.json)、[生成参数](data/authoring)、[评测场景](data/evaluation)、训练场景与机器人配置 |
| [artifacts/bc](artifacts/bc) | 种子 261228 的两阶段配置、训练指标、验证结果及恢复后的最终权重 |
| [deploy](deploy) | 两个可直接导入的 BotLab ZIP、控制器源码和验证记录 |
| [scripts](scripts)、[tests](tests) | 资源迁移、训练脚本、回归测试 |
| [requirements](requirements)、[third_party](third_party) | 平台环境快照、上游源码与声明 |
| `outputs/` | 本次检出产生的重训、复测、编译与导出文件，默认不进 Git |

旧目录名为 `piplus_long`。旧报告、动作清单和 BotLab 包保留生成时的路径。查找对应文件请看[路径对照](docs/reproduction.md#旧路径对照)。
