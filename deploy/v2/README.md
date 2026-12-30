# 小派 Pi Plus Pro · 整圈巡线避障 V2

这是 V4 监督策略对应的整圈 BotLab 工程，包含网页首跑、重置、巡线与避障交接修复。此目录与 [原版 BC](../bc/) 一起保留。

在 [BotLab 网页版](https://botlab.enkeebot.com) 选择「文件 → 打开工程文件 / ZIP…」，直接打开[整圈巡线避障 V2 工程 ZIP](PiPlus-Pro-Full-Lap-V2.botlab.zip)，点击「运行」。默认从 01 出发，仿真时长 82 秒。无需训练资源包。查看[工程操作与指标](PiPlus-Pro-Full-Lap-V2.botlab/README.md)。

- 工程 ID 为 `6c4743cb-9b77-468a-9266-f6b145c5ba39`。
- ZIP 的 SHA-256 为 `0fe3569e1b224de093bb8dc8860f8d551376fb0593b902de17f9d54361711ebd`。与原修复包相比，仅更新了工程显示名和说明文档。解压后 49 个文件与工程目录逐一相符。
- 原厂 AMP 负责巡线和对正。白线通过 RGB 识别，箱体通过深度图中的离地凸起检测。避障由原版 V4 监督策略接管。原工程的 `rgbd.onnx` 将相机、重力方向和颈部角度转换为局部高度图与白线信息。
- V2 使用普通 ONNX 会话，把模式判断放入 `supervised.onnx`。只有模式 2 执行原 V4 计算图，其余模式清空循环状态。控制帧倒退时重置巡线历史、计时和切换状态。未重新训练权重。

## 复核记录

以下记录来自 macOS 上的 MuJoCo 4.2.0 原生仿真。每轮 4,100 个控制步，按 1 ms 物理步检查碰撞、跌倒和双脚完全出界，重置后的首步姿态均与该轮首步相同。原生渲染器报告缺少 ARB_clip_control，深度精度受限。

| 场景 | 全身最小箱距 | 结果 |
| --- | --- | --- |
| [01](validation/native-01.json) | 10.34 cm | 完成整圈，恢复巡线 |
| [02](validation/native-02.json) | 11.23 cm | 完成整圈，恢复巡线 |
| [03](validation/native-03.json) | 10.03 cm | 完成整圈，恢复巡线 |
| [移走箱体](validation/native-empty.json) | 不适用 | 完成整圈，始终由 AMP 巡线 |

[网页核算结果](validation/web.json)由修复时采集的逐帧姿态计算得出。原始轨迹已清理，保留核算报告和采集脚本。原网页环境为本机 BotLab 前端 edf8707、SDK 0.5.0、WASM 推理与硬件渲染。首跑、同页重新运行、手动重置后运行各有 4,100 帧，三轮全身最小箱距依次为 10.03、10.06、10.04 cm，均通过五个检查区并回到起点 11 cm 内。灰色箱体测试从弯道出口起步，最小箱距 9.72 cm。网页数据每 20 ms 采样，无法排除两帧之间的短时接触。

[面板抽样](validation/panel.json)仅保留 V2 轮次，控件异步刷新，手动重置轮没有完整的面板抽样。[采集脚本](validation/record_poses.js)用于历史网页测试副本，未打进项目包。控制器不读取评分用的全局姿态或箱体坐标。未验证线上站点或真机。10 cm 是评估标准，控制策略没有硬性距离保证。

## 复测与构建

在项目根目录按[运行与复现说明](../../docs/reproduction.md)准备 Python 环境和 SDK。以下命令使用原包复测，新增导出使用独立输出目录。

```bash
./reproduce.sh v2
./reproduce.sh v2 --start 02
./reproduce.sh v2 --start 03
./reproduce.sh v2 --empty
./reproduce.sh web  # 读取历史核算报告
./reproduce.sh export-v2
cmp deploy/v2/PiPlus-Pro-Full-Lap-V2.botlab.zip outputs/v2/PiPlus-Pro-Full-Lap-V2.botlab.zip
```

[模式开关](../../src/piplus_bc/deployment/gate.py)直接读取原版 BC 的监督模型。[几何测量图](../../src/piplus_bc/deployment/export_lanes.py)使用相机深度和白线信息。如需重新测量网页表现，须重新采集姿态。将首跑、重跑、重置和灰箱测试的 `time`、`qpos` 数组分别保存为 `validation/` 下的 `v2-cold.npz`、`v2-replay.npz`、`v2-reset.npz`、`v2-gray.npz`。四份文件齐全后，`./reproduce.sh web` 会重新计算并与历史报告比较。
