"""Exact CPU checkpoint-resume equivalence probe."""

import copy
import math
import random


def differences(x, y, path="state"):
    import torch

    if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
        return [] if x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y) else [path]
    if type(x) is not type(y):
        return [path]
    if isinstance(x, dict):
        out = []
        for k in sorted(x.keys() | y.keys(), key=repr):
            if k not in x or k not in y:
                out.append(f"{path}.{k}")
            else:
                out.extend(differences(x[k], y[k], f"{path}.{k}"))
        return out
    if isinstance(x, (list, tuple)):
        if len(x) != len(y):
            return [path]
        return [d for i, (a, b) in enumerate(zip(x, y)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if x == y else [path]


class GeneratorState:
    """Register an independent CPU torch.Generator alongside scheduler state."""

    def __init__(self, generator):
        import torch

        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise ValueError("a CPU torch.Generator is required")
        self.generator = generator

    def state_dict(self):
        return {"state": self.generator.get_state().clone()}

    def load_state_dict(self, state):
        self.generator.set_state(state["state"])


def _state_diff(reference, resumed):
    paths = []
    for label, left, right in zip(("model", "optimizer", "extras"), reference, resumed):
        paths.extend(differences(left, right, label))
    return paths


def probe(
    factory,
    step,
    prefix=2,
    continuation=3,
    restore_rng=True,
    restore_optimizer=True,
    seed=19,
    restore_extras=True,
    *,
    check_restore=False,
):
    import torch

    if (
        type(prefix) is not int
        or type(continuation) is not int
        or prefix < 1
        or not 1 <= continuation <= 100
    ):
        raise ValueError("prefix >= 1; continuation 1..100")
    if type(check_restore) is not bool:
        raise ValueError("check_restore must be a boolean")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed outside the PyTorch manual_seed range")
    prior = (random.getstate(), torch.random.get_rng_state())

    def unpack(built):
        if not isinstance(built, (list, tuple)):
            raise ValueError("factory must return a model and optimizer")
        if len(built) == 2:
            return (*built, {}, False)
        if len(built) != 3 or not isinstance(built[2], dict):
            raise ValueError("factory must return (model, optimizer[, named_stateful_objects])")
        if not all(
            isinstance(k, str) and k and hasattr(v, "state_dict") and hasattr(v, "load_state_dict")
            for k, v in built[2].items()
        ):
            raise ValueError("extras must provide state_dict and load_state_dict")
        return (*built, True)

    def state(m, o, extras):
        if any(v.device.type != "cpu" for v in list(m.parameters()) + list(m.buffers())):
            raise ValueError("CPU model required")
        return copy.deepcopy(
            (
                m.state_dict(),
                o.state_dict(),
                {k: v.state_dict() for k, v in extras.items()},
            )
        )

    def tick(m, o, extras, extended):
        value = float(step(m, o, extras) if extended else step(m, o))
        if not math.isfinite(value):
            raise ValueError("nonfinite training loss")
        return value, state(m, o, extras)

    try:
        random.seed(seed)
        # Seed just the CPU generator covered by this probe.
        torch.random.default_generator.manual_seed(seed)
        m, o, extras, extended = unpack(factory())
        state(m, o, extras)  # check CPU before running any training step
        for _ in range(prefix):
            tick(m, o, extras, extended)
        snap = state(m, o, extras)
        rng = (random.getstate(), torch.random.get_rng_state().clone())
        reference = [tick(m, o, extras, extended) for _ in range(continuation)]
        m2, o2, extras2, extended2 = unpack(factory())
        state(m2, o2, extras2)
        if set(extras) != set(extras2) or extended != extended2:
            raise ValueError("factory changed extra state objects")
        m2.load_state_dict(copy.deepcopy(snap[0]) if check_restore else snap[0])
        if restore_optimizer:
            o2.load_state_dict(copy.deepcopy(snap[1]))
        if restore_extras:
            for k, v in extras2.items():
                v.load_state_dict(copy.deepcopy(snap[2][k]))
        if restore_rng:
            random.setstate(rng[0])
            torch.random.set_rng_state(rng[1])
        restore_paths = []
        if check_restore:
            restore_paths = _state_diff(snap, state(m2, o2, extras2))
            if rng[0] != random.getstate():
                restore_paths.append("rng.python")
            if not torch.equal(rng[1], torch.random.get_rng_state()):
                restore_paths.append("rng.torch_cpu")
        rows = []
        for i, (loss0, s0) in enumerate(reference):
            loss1, s1 = tick(m2, o2, extras2, extended2)
            ds = _state_diff(s0, s1)
            if loss1 != loss0:
                ds.insert(0, "loss")
            rows.append(
                {
                    "step": prefix + i + 1,
                    "reference_loss": loss0,
                    "resumed_loss": loss1,
                    "differences": sorted(ds),
                }
            )
        bad = next((r["step"] for r in rows if r["differences"]), None)
        report = {"pass": bad is None and not restore_paths, "first_divergence": bad, "steps": rows}
        if check_restore:
            report["restore_differences"] = sorted(restore_paths)
        return report
    finally:
        random.setstate(prior[0])
        torch.random.set_rng_state(prior[1])


def demo(mode, *, check_restore=False):
    import torch

    def factory():
        m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.4), torch.nn.Linear(8, 1))
        o = torch.optim.Adam(m.parameters(), lr=0.01)
        return (
            m,
            o,
            {"scheduler": torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5)},
        )

    def step(m, o, extras):
        o.zero_grad()
        x = torch.randn(5, 4) + random.random()
        loss = m(x).square().mean()
        loss.backward()
        o.step()
        extras["scheduler"].step()
        return loss.detach()

    return probe(
        factory,
        step,
        restore_rng=mode != "missing-rng",
        restore_optimizer=mode != "missing-optimizer",
        restore_extras=mode != "missing-extra",
        check_restore=check_restore,
    )


__version__ = "0.2.1"


def main(argv=None):
    import argparse
    import json
    import sys

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=f"epochforkwitness {__version__}")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--summary", action="store_true", help="Print a one-line verdict")
    output.add_argument("--json", action="store_true", help="Print the full JSON report (default)")
    p.add_argument(
        "--demo",
        choices=["good", "missing-rng", "missing-optimizer", "missing-extra"],
        required=True,
    )
    p.add_argument(
        "--check-restore",
        action="store_true",
        help="Also compare state immediately after restore, before any update",
    )
    a = p.parse_args(argv)
    try:
        r = demo(a.demo, check_restore=a.check_restore)
        if a.summary:
            verdict = "PASS" if r["pass"] else "REVIEW"
            suffix = (
                f"  restore_differences={len(r['restore_differences'])}" if a.check_restore else ""
            )
            print(
                f"{verdict}  steps={len(r['steps'])}  first_divergence={r['first_divergence']}{suffix}"
            )
        else:
            print(json.dumps(r, indent=2))
        return int(not r["pass"])
    except (ValueError, ImportError) as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
