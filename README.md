# Pi Plus Pro · 视觉避障与行为克隆

小派用头部 RGB-D 相机、IMU 和关节编码器绕过三个箱子。原版 BC 工程演示从静止起步到终点站稳，V2 工程把同一个避障策略接入 AMP 巡线，完成整圈赛道。

[运行与复现](docs/reproduction.md) · [整圈 V2](deploy/v2/README.md) · [训练结果](artifacts/bc/training.json) · [资源和许可](LICENSE.md)

## BotLab 工程

点击工程名可查看控制器源码、配置和操作说明。GitHub 源码包还包含训练程序、动作清单和验证记录。完整 BotLab ZIP、权重、参考动作和机器人资源单独保存在私有资源包中。

| 工程源码 | 控制方式 | 演示时长 | 恢复资源后的本地导入路径 |
| --- | --- | --- | --- |
| [小派 Pi Plus Pro · 直道三箱绕行](deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab/) | BC 避障 | 23 秒 | `deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab.zip` |
| [小派 Pi Plus Pro · 整圈巡线避障 V2](deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab/) | AMP 巡线 + BC 避障 | 82 秒 | `deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab.zip` |

已有同版本的私有资源包时，按[恢复说明](docs/reproduction.md#恢复资源)补齐文件。将表中对应的 ZIP 导入 BotLab，点击播放即可，无需安装训练环境。

## 检查源码

仅检查源码和交接逻辑时可直接运行以下命令。

```bash
python3 -m venv .venv-test
source .venv-test/bin/activate
python -m pip install PyYAML
./reproduce.sh test
```

在已有训练环境的机器上直接运行 `./reproduce.sh test`。缺少私有资源时会跳过机器人限位和两个 ONNX 测试。完整性检查用 `./reproduce.sh check`，它会逐项核对资源、两阶段权重、动作库和两个 BotLab 包。教师反馈缓存由复训程序按需生成，已有缓存时会一并核验。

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

训练种子为 `261228`。176 条训练动作、36 条验证动作和 1 条校准动作各自独立。先监督训练 5,000 步，再细化 3,000 步，部署使用视觉分支。未进行世界模型联合训练。

- [原版 BC 验证](artifacts/bc/261228/refine/validation_native.json)中 36 个场景全部通关，其中 31 个全程满足 10 cm 余量标准。
- [V2 整圈验证](deploy/v2/README.md)中 01、02、03 三个起点均通关。无箱场景全程巡线。
- 10 cm 是参考动作筛选和评估标准。策略没有硬性距离保证。结果仅来自仿真，未做真机验证。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [src/piplus_bc](src/piplus_bc) | 监督训练、仿真、机器人与传感器、动作生成、部署和评测 |
| [data](data) | [动作清单](data/motions/manifest.json)、[生成参数](data/authoring)、[评测场景](data/evaluation)、机器人资源 |
| [artifacts/bc](artifacts/bc) | 种子 261228 的两阶段配置、训练指标、验证结果及本地权重 |
| [deploy](deploy) | 两套 BotLab 工程、原始验证记录和本地导入包 |
| [scripts](scripts)、[tests](tests) | 资源迁移、训练脚本、回归测试 |
| [requirements](requirements)、[third_party](third_party) | 平台环境快照、上游源码与声明 |
| `outputs/` | 本次检出产生的重训、复测、编译与导出文件，默认不进 Git |

旧目录名为 `piplus_long`。旧报告、动作清单和 BotLab 包保留生成时的路径。查找对应文件请看[路径对照](docs/reproduction.md#旧路径对照)。
