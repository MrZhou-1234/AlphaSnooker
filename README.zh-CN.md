# AlphaSnooker

[English](README.md) | **简体中文**

**公开源码的非商业斯诺克 AI 研究项目。**

AlphaSnooker 是一个实验性斯诺克 AI。项目使用 pooltool 进行击球仿真和候选杆法搜索，使用 PPO 和 Candidate Double Q 对候选杆法排序，并通过自博弈训练策略。

> 本项目是研究原型，独立于 DeepMind、AlphaGo、AlphaZero 和各职业斯诺克组织。规则和物理仿真仅供研究参考。

## 项目状态

- **v7.0.0** 使用 `shared_shot_quality_v7_corner_entry` 规划器。进攻优先尝试直接进底袋，筛除高风险的先撞库入袋路线。防守会试算对手能否上手得分。袋口参数仍需实桌验证。
- 支持按球形回放并评分、标注母球期望落点范围。可另行训练一个网络提出新杆法，再由规划器进行物理复核。随包未附提议器权重。
- `checkpoints/` 随附两份冠军模型的推理权重。完整训练检查点、经验回放和训练日志单独保存。
- `tools/` 内的两局示例可以直接回放，无需载入模型。
- 训练和评测脚本是参考实现。复现完整实验需要较多 CPU 和 GPU 资源。
- 本项目公开源码并采用非商业许可证。

## 功能

- 使用 pooltool 模拟击球并生成候选杆法。
- 检查母球和目标球路线，处理撞库和解球。
- 评估击球风险并筛选候选杆法。
- 使用 PPO 训练候选杆法排序策略。
- 使用带优先经验回放的 Candidate Double Q 训练策略。
- 进行整局换位评测并计算配对统计。
- 保存对局记录，并在独立浏览器回放页面中查看。

## 环境要求

- 使用 Python 3.12 安装下列固定版本的依赖。
- 物理仿真使用 `pooltool-billiards==0.6.0`，依赖版本见 [constraints-physics.txt](constraints-physics.txt)。在 Windows 和 Linux 上运行仿真，包括无界面仿真，需要从 Panda3D 官方归档安装指定的开发版。
- 游戏和回放使用浏览器。训练或加载已训练策略时需要安装 PyTorch（`[train]`），无界面评测加载模型时也一样。

## 安装

在仓库根目录创建并激活 Python 3.12 虚拟环境。

```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS
python3.12 -m venv .venv
source .venv/bin/activate
```

安装游戏、规划器和启发式评测器。

```bash
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://archive.panda3d.org/simple/ -c constraints-physics.txt -e .
```

如需训练或载入模型进行游戏和评测，将安装命令末尾的 `-e .` 改为 `-e ".[train]"`。

## 快速开始

### 启动游戏

```bash
python -m snooker_ai.game
```

在浏览器打开终端显示的本地地址。Windows 用户也可以双击项目根目录的 [`start.cmd`](start.cmd)。

### 试用人工标注

```bash
python -m snooker_ai.game --config configs/game_v5.json --mode layout_lab
```

配置文件沿用旧文件名，运行时使用 V7 规划器。在「自由摆球」的「人工标注」面板点击「导入 JSONL」，打开[三杆示例](examples/annotation-demo.jsonl)。回放最后一颗黑球的三种打法，给未评分的一杆打分，点击「保存本杆标注」，再选择「导出当前文件」。示例球形与评分均为合成数据。详细用法见[人工标注与训练指南](docs/manual_shot_annotation.zh-CN.md)。

### 随包模型

下面是各自训练中保留的冠军模型。

| 模型 | 训练更新次数 | 权重文件 |
|---|---:|---|
| PPO | 130 | [`checkpoints/ppo-130.pt`](checkpoints/ppo-130.pt) |
| Candidate Double Q（DQN） | 90 | [`checkpoints/dqn-90.pt`](checkpoints/dqn-90.pt) |

安装 `[train]` 后，在游戏的模型设置里选择权重文件。AI vs AI 模式可以为两个席位分别载入模型。无界面评测也可以通过 `--policy-a` 和 `--policy-b` 指定这两份文件。随包权重用于游戏和评测，续训需要完整训练检查点。

### 无界面评测

下面的命令无需模型权重，使用启发式策略完成一组两局换位评测。

```text
python -m snooker_ai.evaluate --policy-a heuristic --policy-b heuristic --stage endgame --frames 2 --max-strokes 40 --candidates 8 --search-iterations 0 --no-register-rating --record-states --out runs/eval_example
```

评测器写入逐局 JSON 和汇总的 `report.json`。如何载入检查点、运行完整球局评测及解读结果，请参阅[评测与回放说明](docs/EVALUATION_AND_REPLAY.md)。耗时与物理仿真次数的限制见[规划预算说明](docs/PLANNING_BUDGET.md)。

### 回放对局

使用随包示例启动本地回放服务。

```bash
python tools/replay_server.py tools/frame_0002.json
```

服务会在浏览器打开回放页面。可在页面里选另一份记录，或在命令中传入文件路径。Windows 用户可以双击 [`launch_replay.cmd`](launch_replay.cmd)，也可以把对局记录拖到该文件上。回放会显示球桌、球位、比分、逐杆信息和双方统计。更多操作见[回放使用说明](tools/回放使用说明.md)。

## 目录结构

```text
src/snooker_ai/        物理仿真、规划、策略、训练和评测源码
tests/                 单元测试和集成测试
configs/               搜索、游戏和评测配置
benchmarks/            小型基准数据
examples/              球局与配置示例
checkpoints/           随包推理权重
scripts/               本地启动与验证脚本
tools/                 独立回放页面与服务
docs/                  架构、训练、评测与回放说明
LICENSES/              第三方许可证
```

## 测试

```bash
python -m pip install --extra-index-url https://archive.panda3d.org/simple/ -c constraints-physics.txt -e ".[train,dev,ratings]"
python -m pytest -q
```

部分集成测试会运行 pooltool 物理仿真，对 CPU 的开销较大。

## 参与开发

欢迎对斯诺克 AI 感兴趣的合作者一起开发和优化 AlphaSnooker。可以通过 GitHub Issue 讨论想法或报告可复现的问题，也可以通过 Pull Request 提交具体改动。击球规划、物理验证、游戏体验与评测都是欢迎参与的方向。

## 许可证

AlphaSnooker 原创代码与随附模型权重采用 **PolyForm Noncommercial License 1.0.0**，详见 [LICENSE](LICENSE)。项目公开源码供非商业研究、学习和评估使用。商业使用须另行取得书面授权。

第三方组件适用各自的许可证，详见 [NOTICE.md](NOTICE.md) 和 [LICENSES/](LICENSES/)。

## 免责声明

本软件供研究和教学使用，按现状提供。斯诺克规则和物理仿真均为近似实现。请勿用于正式裁判、投注、安全关键决策或商业部署。
