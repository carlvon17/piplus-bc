# 许可与第三方材料

本仓库尚未为项目自有代码、训练结果和数据指定统一的公开授权。随附的第三方许可适用于各自材料。对外发布前需由相应权利人确认发布范围。

| 材料 | 仓库记录 |
| --- | --- |
| Pi Plus Pro 机器人资源 | [随附许可](data/robot/LICENSE)标注 CC BY-NC-ND 4.0。源码包包含原始训练场景和机器人配置，两个 BotLab ZIP 内含网格、贴图及调整后的仿真场景。 |
| 原厂 AMP | V2 工程使用 `amp.onnx`。现有文件中未找到单独的再分发授权。 |
| Tiangong-LoNG | [MIT 许可及署名](third_party/LICENSE.Tiangong-LoNG) |
| SuperVisualMimic | [上游项目](https://github.com/SuperVisualMimic/SuperVisualMimic)的[版本记录](third_party/supervisualmimic/REVISION)、[Apache-2.0](third_party/supervisualmimic/LICENSE)、[上游声明](third_party/supervisualmimic/NOTICE)和[本项目改动说明](src/piplus_bc/NOTICE) |
| MJLab | [上游项目](https://github.com/mujocolab/mjlab) 1.6.0，见[随附许可](third_party/mjlab/LICENSE)及[上游说明](third_party/mjlab/README.md)。本项目未随包提供其他机器人的 XML 和网格。 |
| BotLab Python SDK | 独立安装，本仓库不附带 SDK。 |

源码包内的两个 BotLab ZIP 已包含运行所需的 ONNX 模型，整圈版含原厂 AMP。公开发布源码包或单独分享工程 ZIP 前，请核对上述第三方资源的再分发授权。[训练资源清单](assets.sha256)只列出另行打包的 BC 最终权重和参考动作。
