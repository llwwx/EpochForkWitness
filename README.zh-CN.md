<p align="center">
  <img src="assets/banner.zh-CN.svg" alt="EpochForkWitness · 训练  /  断点恢复" width="960">
</p>

<h1 align="center">EpochForkWitness</h1>

<p align="center"><strong>找出恢复训练后首次出现差异的步骤。</strong></p>

<p align="center"><img src="assets/badges.zh-CN.svg" alt="Python 3.10+ · 运行依赖 1 · 版本 0.2.1 · Ruff 0.17.8 · 许可 0BSD" width="538"></p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong> · <a href="examples/">示例</a> · <a href="tests/">测试</a></p>

[快速开始](#快速开始) · [集成方式](#集成方式) · [输入与输出](#输入与输出) · [命令行参考](#命令行参考) · [适用范围与限制](#适用范围与限制) · [开发与验证](#开发与验证)

**一分钟复现，需 CPU PyTorch ≥ 2.5** · 恢复训练时，即使损失一致，调度器计数也可能丢失。在第一次优化器更新前检查恢复状态。

```bash
python epochforkwitness.py --demo missing-extra --check-restore --summary
```

```text
REVIEW  steps=3  first_divergence=3  restore_differences=3
```

此反例退出码为 `1`。加载时已有三个调度器字段不同。恢复后一共对照三次 CPU 更新（第 3 至 5 步），其中第一次更新后学习率字段就恢复一致了。

## 为什么使用 EpochForkWitness

示例中第 3、4、5 步的损失完全相同，但恢复后的调度器在第 3 步已经不同。判断恢复是否正确时，还需要逐项检查已注册的状态。

- 权重成功加载，Adam 的动量却从零重新累积。
- 随机状态丢失，Dropout 重新采样了掩码。
- 学习率调度器的轮次计数与连续训练不同。

![损失相同，调度器状态已经偏离](assets/concept.zh-CN.svg)

## 快速开始

在仓库根目录运行，使用 Python 3.10+ · `torch>=2.5`。

Linux 和 Windows 请先安装 CI 使用的 CPU 构建。macOS 使用 `python -m pip install torch==2.5.1`。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

```bash
python -m pip install .
epochforkwitness --demo good --summary
python -m epochforkwitness --demo good --json
```

下面直接运行源码中的反例，预期退出码为 `1`。去掉 `--summary` 即可获得完整 JSON 报告。

```bash
python epochforkwitness.py --demo missing-extra --summary
```

![实测命令行输出与退出码 · EpochForkWitness](assets/demo.zh-CN.svg)

[通过报告](examples/safe-report.json) · [失败报告](examples/scheduler-broken-report.json) · [原始图表](assets/demo.png)。对照案例使用合成数据。

## 集成方式

`probe` 在前缀步骤结束后生成内存快照，先记录连续训练，再重建模型并回放相同步数。每一步比较损失、张量数值、形状、类型和嵌套状态键，退出时恢复 Python 和 CPU Torch 的随机状态。

```python
import torch
from epochforkwitness import probe


def factory():
    model = torch.nn.Linear(2, 1)
    return model, torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)


def step(model, optimizer):
    optimizer.zero_grad()
    loss = model(torch.ones(1, 2)).square().mean()
    loss.backward()
    optimizer.step()
    return loss.detach()


assert probe(factory, step, prefix=2, continuation=3)["pass"]
```

[调度器案例](examples/scheduler-broken-report.json) 对应 `--demo missing-extra`，[随机状态案例](examples/broken-report.json) 对应 `--demo missing-rng`。可以分别把 `restore_rng`、`restore_optimizer` 或 `restore_extras` 设为 `False` 来隔离遗漏。

安装后运行内置对照。接入自己的业务时，请在项目测试里断言 API 返回结果。

```yaml
- name: Check EpochForkWitness control
  run: python -m epochforkwitness --demo good --summary
```

### 找出下一步就会被覆盖的错误

给 `probe` 传入 `check_restore=True`。只要 `restore_differences` 非空，审计就会失败。即使下一步覆盖了差异、`first_divergence` 仍为 null，也能定位问题。后一个字段始终表示已完成训练步骤中的首次分歧。检查覆盖已注册状态以及 Python 与 CPU Torch 的随机状态。

要纳入独立采样器，每次运行工厂函数时创建一个新的生成器，包装后以具名扩展返回。训练步骤通过下列方式使用该生成器。

```python
from epochforkwitness import GeneratorState
import torch

extras = {"sampler": GeneratorState(torch.Generator().manual_seed(3))}
draw = torch.rand((), generator=extras["sampler"].generator)
```

## 输入与输出

| 字段 | 约束与含义 |
|---|---|
| `factory()` | 返回 CPU 模型和优化器。可追加一个字典，值必须有 `state_dict` 和 `load_state_dict` 方法。 |
| `step` | 返回有限标量损失。工厂返回的第三项也会作为第三个参数传给 step。 |
| `prefix, continuation` | 前缀为正整数，续跑 1 至 100 步，默认分别为 2 和 3。默认种子是 19。 |
| `first_divergence` | 首次不同的步号，未出现差异则为 null。`steps` 记录两侧损失和差异键路径。 |

失败报告中 `steps` 的第一项

```json
{
  "step": 3,
  "reference_loss": 0.028725672513246536,
  "resumed_loss": 0.028725672513246536,
  "differences": [
    "extras.scheduler._step_count",
    "extras.scheduler.last_epoch"
  ]
}
```

## 命令行参考

| 参数 | 作用 |
|---|---|
| `--demo` | 必选 `good`、`missing-rng`、`missing-optimizer` 或 `missing-extra`。 |
| `--check-restore` | 刚加载完就执行检查，差异路径写入 `restore_differences`。 |
| `--summary` | 输出一行结论和统计量。 |
| `--json` | 输出完整报告，默认采用此格式。 |
| `--version` | 显示版本号。 |
| `-h, --help` | 查看参数和用法。 |

| 退出码 | 含义 |
|---|---|
| `0` | 检查通过，或成功显示帮助、版本。 |
| `1` | 运行完成并发现问题。 |
| `2` | 参数、数据或输入文件无效。 |

## 适用范围与限制

建议使用小规模、确定性的 CPU 循环。GPU、分布式进程、数据加载器状态以及未注册的随机生成器均不在比较范围内。不同构建的损失数值可能不同，随附报告记录的是一次实际运行。

[PyTorch reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)

## 开发与验证

请在独立环境中运行，并确保 `dist/` 为空。[CI](.github/workflows/ci.yml) 覆盖 Linux、Windows 和 macOS 上的 Python 3.11、3.12。

```bash
# Linux / Windows，macOS 见快速开始。
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m build
python tools/check_release.py --install
python -m unittest discover -s tests -v
```

[发布检查](tools/check_release.py) 会在临时目录中调用安装后的命令。若要单独重新生成原始图表，安装 `matplotlib` 后运行 `python assets/render_demo.py`，结果为 `assets/` 下的 `demo.png` 与 `fixture-chart.svg`。

[变更记录](CHANGELOG.md) · [GitHub Actions](https://github.com/llwwx/EpochForkWitness/actions/workflows/ci.yml)

## 许可证

[0BSD](LICENSE)
