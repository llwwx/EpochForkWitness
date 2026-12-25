# EpochForkWitness

![Actual positive/negative fixture demo](assets/demo.png)

**Verify interrupted training against an uninterrupted CPU control.**

## Why
A checkpoint can reload successfully and still resume a different training trajectory. Compare losses, model state and optimizer state after **every** continuation step, rather than just checking that loading succeeded.

```sh
python epochforkwitness.py --demo good
python epochforkwitness.py --demo missing-rng
python epochforkwitness.py --demo missing-optimizer
```
The latter two are intentional negative controls (exit 1). Good exits 0. API: `probe(factory, step, prefix, continuation, restore_rng=True, restore_optimizer=True, seed=19)`; factory returns a CPU model and optimizer, step(model,opt) returns a scalar loss. The observer snapshots the model/optimizer and Python and CPU Torch RNG at the fork, then reconstructs the objects and compares exact values to the original continuation. No disk pickle or arbitrary model downloads.

中文：训练中断恢复后，即使模型权重成功载入，也可能丢失 Adam 动量、随机数状态。对连续训练与重建恢复逐步比较，精确定位首个不一致步骤/状态键。仅测试用户提供的固定 CPU 单进程训练循环；不覆盖 GPU、分布式、数据加载器和学习率调度器的自动恢复，也不保证跨平台重现。见 [PyTorch reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)。

## Development

Run `python -m unittest discover -s tests -v` from this directory. Install from this checkout with `python -m pip install .` to use `epochforkwitness`. Not a published registry package. License: 0BSD.

## Release example

Actual CLI output is saved in `examples/safe-report.json` and `examples/broken-report.json`. The demos deliberately exercise positive and negative cases; these are synthetic fixtures, not performance benchmarks. Both exit codes are tested.

GitHub Actions builds the sdist and wheel on Linux, macOS and Windows (Python 3.11/3.12), installs the wheel and verifies the console entry point outside the source tree. Hosted CI has not run yet. For a local release check, use a fresh virtual environment: install `build`, run `python -m build`, then `python tools/check_release.py --install` and the tests from the repository root.

For CPU-only installations on Linux/Windows, install the official CPU PyTorch build first: `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch`, then install this checkout.

## v0.2.0 improvements

Register schedulers or samplers implementing state_dict/load_state_dict via factory returning (model, optimizer, {name: object}); step then receives the same named mapping. Exact comparison includes each extra state. New negative control: `--demo missing-extra` demonstrates a lost scheduler state. 自定义状态对象和学习率调度器也纳入恢复检查。

### Regenerate the demonstration graphic

`python -m pip install matplotlib` then `python assets/render_demo.py`. The included PNG and editable SVG come from the saved local fixture reports, not invented benchmarks.
