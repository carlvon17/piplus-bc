# 许可与第三方材料

本仓库尚未为项目自有代码、训练结果和数据指定统一的公开授权。随附的第三方许可适用于各自材料。对外发布前需由相应权利人确认发布范围。

| 材料 | 仓库记录 |
| --- | --- |
| Pi Plus Pro 机器人资源 | [随附许可](data/robot/LICENSE)标注 CC BY-NC-ND 4.0。模型、网格、场地、调整后的仿真场景与完整工程 ZIP 留在本地。 |
| 原厂 AMP | V2 工程使用 `amp.onnx`。现有文件中未找到单独的再分发授权。 |
| Tiangong-LoNG | [MIT 许可及署名](third_party/LICENSE.Tiangong-LoNG) |
| SuperVisualMimic | [上游项目](https://github.com/SuperVisualMimic/SuperVisualMimic)的[版本记录](third_party/supervisualmimic/REVISION)、[Apache-2.0](third_party/supervisualmimic/LICENSE)、[上游声明](third_party/supervisualmimic/NOTICE)和[本项目改动说明](src/piplus_bc/NOTICE) |
| MJLab | [上游项目](https://github.com/mujocolab/mjlab) 1.6.0，见[随附许可](third_party/mjlab/LICENSE)及[上游说明](third_party/mjlab/README.md)。随附的其他机器人 XML 与网格在离线资源包中。 |
| BotLab Python SDK | 独立安装，本仓库不附带 SDK。 |

[资源清单](assets.sha256)记录本地文件的路径与校验值。生成的离线资源包只用于有权访问这些材料的环境间迁移。请勿将其或包含原始资源的完整 BotLab ZIP 随源码自动发布。
