# 运行、复现与迁移

[返回首页](../README.md) · [V2 验收](../deploy/v2/README.md) · [许可与范围](../LICENSE.md)

下列命令在项目根目录执行。训练和导出的默认输出写入 `outputs/`，可与原记录逐项比较。

## 恢复资源

### 在 BotLab 看演示

两个完整的 BotLab ZIP 随源码提供。按[首页操作步骤](../README.md#直接在-botlab-运行)打开其中一个即可。以下命令用于本地复现。

### 恢复 BC 权重和动作

将 `piplus-bc-source.zip` 解压为 `piplus-bc/`，把同一版本的 `piplus-bc-assets.private.zip` 放在该目录旁边，保留资源包的 ZIP 格式。在 `piplus-bc/` 内用 Python 3.12 或更高版本执行下列命令，只需标准库。

```bash
python3 scripts/assets.py restore ../piplus-bc-assets.private.zip
python3 scripts/assets.py check
```

[校验清单](../assets.sha256)列出资源包中的全部 214 个文件，合计约 199 MiB。

| 文件 | 用途 |
| --- | --- |
| `artifacts/bc/261228/refine/actor.pt` | 种子 261228 的最终监督策略，初训权重由复训过程自行生成 |
| `data/motions/{train,validation,calibration}/*.npz` | 176 条训练、36 条验证和 1 条校准动作，按[动作清单](../data/motions/manifest.json)逐条校验 |

恢复只补齐缺失文件，遇到同名内容不一致会中止。请使用支持硬链接的文件系统。如需从已恢复的目录重新打包，可运行 `python3 scripts/assets.py pack ../new-assets.zip`，目标文件须不存在。资源包未加密。

### 本地仿真与导出所需的文件

训练使用的原始场景、机器人初始配置和 AnyMotion 上肢轨迹随源码提供。第一次运行 `./reproduce.sh check`、复训或导出命令时，脚本校验两个内置 BotLab ZIP，再从中补齐工程资产，并将直道工程的网格与地毯贴图复制到 `data/robot/`。训练仍使用原始的 `data/robot/scene.xml`。本地同名文件如果与包内资产不同，脚本会停止并报告路径。请保留两个工程 ZIP。

## 环境

| 用途 | 记录的环境 | 依赖清单 |
| --- | --- | --- |
| 原生回放、BotLab 导出和验证 | macOS、Python 3.12.16、MuJoCo 4.2.0、C++17 | [macos.txt](../requirements/macos.txt) |
| 复训 | Linux、Python 3.13.14、PyTorch 2.15.0+cu132、MuJoCo 和 MuJoCo Warp 3.16.0、Warp 1.19.0、NVIDIA GPU、EGL、C++17 | [linux.txt](../requirements/linux.txt) |

两份清单记录原机包版本。新机器请为对应平台建立独立环境，并检查 Python、GPU 驱动与软件包来源是否匹配。Linux 快照中的 `torch==2.15.0` 没有固定 CUDA 构建来源，训练前需确认安装的是适配本机 GPU 的版本。MJLab 和所需的 SuperVisualMimic 源码由入口脚本加载。

```bash
# 全新检出，先选用对应版本的 Python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/macos.txt  # Linux 改用 requirements/linux.txt
```

BotLab 仿真和构建需要另装带原生运行时的 BotLab Python SDK。验证环境使用 0.5.0，提交 `9bc954e76aee9e51ac7677fce200e20397d33e4e`。若未安装到当前环境，将 `BOTLAB_SRC` 指向含 `botlab/` 的 SDK 源码目录。

```bash
export BOTLAB_SRC=/path/to/botlab-python/src
```

入口优先使用已激活的环境。每个平台建立一个环境即可。

## 验证

```bash
./reproduce.sh check      # 资源签名、动作库、最终权重、两个 ZIP 及已有的教师缓存
./reproduce.sh test       # 本机完整测试或纯源码测试
./reproduce.sh replay     # 逐条回放 213 条动作，物理步长 1 ms
./reproduce.sh botlab     # 原版 BC，逐帧对照 PyTorch 与 ONNX
./reproduce.sh v2         # V2 整圈，默认起点 01
./reproduce.sh web        # 查看已保存的网页核算报告，不会启动浏览器
./reproduce.sh validate   # 原版权重的 36 个验证场景
```

整圈复测 `./reproduce.sh v2` 和 `./reproduce.sh export-v2` 可直接使用源码包中的工程，需安装对应依赖和 SDK。原版 BC 的逐帧对照和导出需要先恢复最终权重。

原版 BC 复测报告写入 `outputs/verification/`。V2 复测默认打印结果，可通过 `-o outputs/verification/lap.json` 另存。36 个场景的报告默认保存到 `outputs/validation_native.json`。

## 复训

当前初训和细化都只优化按关节尺度归一化的动作均方误差。每批 512 条样本通过动作编码器，另 512 条通过视觉编码器，两个编码器和共享解码器一起更新。训练目录的 `config.json` 用 `objective` 字段记录 `action_bc`，`metrics.jsonl` 中的 `loss` 是完整优化目标。

复训使用 [176 条训练动作](../data/motions/manifest.json)。首次运行时自动生成 `outputs/cache/train_feedback.npz`，已有文件时核验并复用。该缓存只参与训练，回放和部署均无需它。初训与细化使用同一种子、768 个仿真环境、5 ms 仿真步长、20 ms 控制周期、每次刷新 924 步和 1,024 的批量。具体学习率、采样混合比例与刷新配置保存在[初训记录](../artifacts/bc/261228/init/config.json)和[细化记录](../artifacts/bc/261228/refine/config.json)。

```bash
./reproduce.sh train
./reproduce.sh validate outputs/training/261228/refine/actor.pt outputs/retrained.json
```

训练在新目录生成 `init/actor.pt` 和 `refine/actor.pt`。再次训练可设置 `PI_RUN_ROOT=outputs/another-run`。原版最终权重 `artifacts/bc/261228/refine/actor.pt` 和随附评测记录来自启用隐空间对齐的实验。当前代码可以加载旧权重，继续训练时忽略旧配置中的 `align`。如需复现原训练目标，使用提交 `edd671b` 的代码和同一份资源包。

可运行 `./reproduce.sh feedback` 单独生成或核验教师表。若要指定其他位置，给 `feedback` 和 `train` 设置相同的 `PI_FEEDBACK_TABLE` 路径。

`./reproduce.sh motions` 从 [AnyMotion 上肢轨迹及求解记录](../data/authoring/sightline)、原始场景布局及步态参数重建动作，工作目录是 `outputs/motion_builder/`，完成后写入 `outputs/motions/`。使用 `./reproduce.sh replay --out outputs/motions` 回放。原权重会核验原始动作清单和机器人模型的字节签名，保留原件可避免重建差异影响加载。

## 重新导出

```bash
./reproduce.sh export
./reproduce.sh export-v2
./reproduce.sh v2 outputs/v2/PiPlus-Pro-Full-Lap-V2.botlab.zip
```

原版导出从固定检查点生成控制网络，读取 [BC 工程](../deploy/bc/PiPlus-Pro-Three-Box-Slalom.botlab)的入口、面板和配置，并在生成后运行验证。V2 从原版 BC 的 ONNX 图构建模式开关，重建白线和障碍测量图，沿用 V2 的 AMP、RGB-D 和场景资源。输出分别在 `outputs/bc/` 和 `outputs/v2/`。重复导出时将 `PI_BOTLAB_RESULTS` 设为新的目录。

## 旧路径对照

历史训练配置、清单和打包好的演示中保留旧路径。下表以仓库根目录为基准。

| 原位置 | 当前位置 |
| --- | --- |
| `pi_svm/`、`pi_svm/v4/` | `src/piplus_bc/` 及其中的 `authoring/`、`deployment/` |
| `pi_robot/body/`、`obstacle_first/` | `src/piplus_bc/robot/`、`src/piplus_bc/onboard/` |
| `pi_robot/assets/` | `data/robot/` |
| `pi_svm/v4/data/`、`pi_svm/v4/cases/` | `data/motions/`、`data/evaluation/cases/` |
| `runs/v4_base/261228/` | `artifacts/bc/261228/` |
| `runs/v4_base/train_feedback.npz` | `outputs/cache/train_feedback.npz`（按需生成） |
| `pi_svm/v4/results/` | 工程和原场验证在 `deploy/bc/`，训练及视野报告在 `artifacts/bc/` |
| `hybrid_web/` | 工程和验证记录在 `deploy/v2/`，生成与评分程序在 `src/piplus_bc/deployment/` |
| `mjlab_research/`、`pi_svm/upstream/` | `third_party/mjlab/`、`third_party/supervisualmimic/` |
