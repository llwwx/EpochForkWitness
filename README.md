<h1 align="center">EpochForkWitness</h1>

<p align="center"><strong>Compare a checkpoint restart with uninterrupted PyTorch training.</strong></p>

<p align="center"><img src="assets/banner.svg" alt="Two runs replay updates 3 to 5 from the same fork." width="960"></p>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="examples/">Examples</a> · <a href="tests/">Tests</a></p>

<p align="center"><img src="assets/badges.svg" alt="Python 3.10+ · Dependencies 1 · Version 0.2.1 · Ruff 0.17.8 · License 0BSD" width="635"></p>

**Inspect a restart before the first update**  ·  The bundled CPU example drops the scheduler. Its losses still match through step 5. Run this with PyTorch 2.5+ from the checkout.

```bash
python epochforkwitness.py --demo missing-extra --check-restore --summary
```

```text
REVIEW  steps=3  first_divergence=3  restore_differences=3
```

Expect exit `1`. At load time three scheduler fields differ. After step 3, `_last_lr[0]` matches again. The two counters still disagree through step 5.

[Quick start](#quick-start) · [Integration](#integration) · [Data contract](#data-contract) · [CLI reference](#cli-reference) · [Scope and limits](#scope-and-limits) · [Development and verification](#development-and-verification)

## Why EpochForkWitness?

The bundled scheduler example has identical losses on steps 3, 4 and 5. Its resumed scheduler already disagrees on step 3. Compare registered state before treating a matching loss curve as evidence of a correct restart.

- Weights reload while Adam moments silently restart at zero.
- Dropout draws a new mask because the random state was lost.
- The learning-rate scheduler resumes with a different epoch counter.

![Three scheduler fields differ on load. Two still differ at each replay step.](assets/concept.svg)

## Quick start

From the repository root, use Python 3.10+ · `torch>=2.5`.

On Linux and Windows, install the CPU build used by CI first. On macOS use `python -m pip install torch==2.5.1`.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

```bash
python -m pip install .
epochforkwitness --demo good --summary
python -m epochforkwitness --demo good --json
```

To exercise a deliberate failure directly from the checkout, run the next command. Exit `1` is expected. Omit `--summary` for the full JSON report.

```bash
python epochforkwitness.py --demo missing-extra --summary
```

![The restore check exposes three differences before any update.](assets/demo.svg)

[Passing report](examples/safe-report.json) · [Failing report](examples/scheduler-broken-report.json) · [Original plot](assets/demo.png). Both controls use synthetic data.

## Integration

`probe` takes an in-memory snapshot after the prefix, continues the original loop, rebuilds the model and replays the same steps. It compares the loss, tensor values, shapes, dtypes and nested state keys after each step. Python and CPU Torch random states are restored on exit.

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

The [scheduler case](examples/scheduler-broken-report.json) uses `--demo missing-extra`. The [RNG case](examples/broken-report.json) uses `--demo missing-rng`. Set `restore_rng`, `restore_optimizer` or `restore_extras` to `False` independently to isolate omissions.

Run the built-in control after installation. For your own integration, assert the API result in a project test.

```yaml
- name: Check EpochForkWitness control
  run: python -m epochforkwitness --demo good --summary
```

### Catch state overwritten by the next step

Pass `check_restore=True` to `probe`. A nonempty `restore_differences` fails the audit even if a step later overwrites the error and `first_divergence` stays null. The latter always refers to a completed training step. Checks cover registered state plus Python and CPU Torch RNGs.

To include a separate sampler generator, wrap a fresh generator in each factory call and return it as a named extra. Use the underlying generator in your step.

```python
from epochforkwitness import GeneratorState
import torch

extras = {"sampler": GeneratorState(torch.Generator().manual_seed(3))}
draw = torch.rand((), generator=extras["sampler"].generator)
```

## Data contract

| Field | Contract |
|---|---|
| `factory()` | Return a CPU model and optimizer. Optionally add a dictionary of named objects with `state_dict` and `load_state_dict`. |
| `step` | Return a finite scalar loss. A third factory result also becomes the third step argument. |
| `prefix, continuation` | Positive integer prefix, 1–100 continuation steps. Defaults are 2 and 3. Default seed is 19. |
| `first_divergence` | First different step, or null. `steps` records both losses and differing key paths. |

First `steps` record from the failing report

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

## CLI reference

| Argument | Behavior |
|---|---|
| `--demo` | Choose `good`, `missing-rng`, `missing-optimizer` or `missing-extra`. |
| `--check-restore` | Audit immediately after loading and report paths under `restore_differences`. |
| `--summary` | Print a one-line verdict and counts. |
| `--json` | Print the full report. This is the default. |
| `--version` | Show the release version. |
| `-h, --help` | List options and usage. |

| Exit | Meaning |
|---|---|
| `0` | Control passed or the requested help or version was displayed. |
| `1` | A valid run produced findings. |
| `2` | Invalid arguments, data or input file. |

## Scope and limits

Use a small, deterministic CPU loop. GPU, distributed workers, data-loader state and unregistered generators are outside the comparison. Exact loss values can vary across builds. The supplied reports describe one run.

[PyTorch reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)

## Development and verification

Use a fresh environment and a clean `dist/` directory. [CI](.github/workflows/ci.yml) covers Python 3.11 and 3.12 on Linux, Windows and macOS.

```bash
# Linux / Windows. See Quick start for macOS.
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m build
python tools/check_release.py --install
python -m unittest discover -s tests -v
```

The [release check](tools/check_release.py) runs the installed command from a temporary directory. To regenerate the original plot separately, install `matplotlib` and run `python assets/render_demo.py`. This writes `demo.png` and `fixture-chart.svg` under `assets/`.

[Changelog](CHANGELOG.md) · [GitHub Actions](https://github.com/llwwx/EpochForkWitness/actions/workflows/ci.yml)

## License

[0BSD](LICENSE)
