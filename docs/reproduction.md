# 运行、复现与迁移

[返回首页](../README.md) · [V2 验收](../deploy/v2/README.md) · [许可与范围](../LICENSE.md)

下列命令在项目根目录执行。训练和导出的默认输出写入 `outputs/`，可与原记录逐项比较。

## 恢复资源

已有完整项目可直接校验。只有 Git 源码时，从原机器取得同版本的私有资源包。脚本只使用 Python 3.12 及以上的标准库。

```bash
# 原机器，目标目录须存在，目标文件须为新文件
python3 scripts/assets.py check
python3 scripts/assets.py pack ../piplus-bc-assets.private.zip

# 新机器，在同一提交的源码根目录执行
python3 scripts/assets.py restore ../piplus-bc-assets.private.zip
python3 scripts/assets.py check
```

资源包按 [assets.sha256](../assets.sha256) 保存 375 个文件，约 521 MiB，包括两个检查点、参考动作、机器人资源和两套 BotLab 资产及 ZIP。教师反馈缓存与网页仿真原始轨迹不随包分发。环境、原始终端日志和新运行输出不在包中。训练配置、指标、验证 JSON 与源代码随 Git 保存。恢复时校验每个文件，只补齐缺失项，同名内容不一致时中止。请在支持硬链接的文件系统上运行，并为待恢复文件预留足够空间。包没有加密，请通过受控渠道迁移。原始权重和两个 ZIP 在 Git 忽略范围内，请避免在完整工作目录执行会清除忽略文件的操作。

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

入口优先使用已激活的环境。原 Mac 上请保留 `.venv-pi-svm` 和 `.venv`，前者还会加载后者的基础包。新机器按平台建立一个环境即可。不要复制虚拟环境到新机器。

## 验证

```bash
./reproduce.sh check      # 资源签名、动作库、检查点、两个 ZIP 及已有的教师缓存
./reproduce.sh test       # 本机完整测试或纯源码测试
./reproduce.sh replay     # 逐条回放 213 条动作，物理步长 1 ms
./reproduce.sh botlab     # 原版 BC，逐帧对照 PyTorch 与 ONNX
./reproduce.sh v2         # V2 整圈，默认起点 01
./reproduce.sh web        # 查看已保存的网页核算报告，不会启动浏览器
./reproduce.sh validate   # 原版权重的 36 个验证场景
```

原版 BC 复测报告写入 `outputs/verification/`。V2 复测默认打印结果，可通过 `-o outputs/verification/lap.json` 另存。36 个场景的报告默认保存到 `outputs/validation_native.json`。

## 复训

复训使用 [176 条训练动作](../data/motions/manifest.json)。首次运行时自动生成 `outputs/cache/train_feedback.npz`，已有文件时核验并复用。该缓存只参与训练，回放和部署均无需它。初训与细化使用同一种子、768 个仿真环境、5 ms 仿真步长、20 ms 控制周期、每次刷新 924 步和 1,024 的批量。具体学习率、采样混合比例与刷新配置保存在[初训记录](../artifacts/bc/261228/init/config.json)和[细化记录](../artifacts/bc/261228/refine/config.json)。

```bash
./reproduce.sh train
./reproduce.sh validate outputs/training/261228/refine/actor.pt outputs/retrained.json
```

训练在新目录生成 `init/actor.pt` 和 `refine/actor.pt`。再次训练可设置 `PI_RUN_ROOT=outputs/another-run`。原版最终权重为 `artifacts/bc/261228/refine/actor.pt`。GPU 数值差异可能导致复训权重与原件不同。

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
