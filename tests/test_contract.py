"""Exercise the checkout as users do and compare both controls with their reports."""

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from epochforkwitness import demo, differences, probe

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "examples" / (name + ".json")).read_text(encoding="utf8"))


def run_cli(*args):
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )


class TestContract(unittest.TestCase):
    def test_direct_and_module_version(self):
        for command in (["epochforkwitness.py"], ["-m", "epochforkwitness"]):
            p = run_cli(*command, "--version")
            self.assertEqual((p.returncode, p.stdout.strip()), (0, "epochforkwitness 0.2.1"))

    def test_cli_and_saved_reports(self):
        cases = [
            (["--demo", "good"], "safe-report", 0, "PASS  steps=3  first_divergence=None"),
            (
                ["--demo", "missing-extra"],
                "scheduler-broken-report",
                1,
                "REVIEW  steps=3  first_divergence=3",
            ),
        ]
        for arguments, report_name, code, summary in cases:
            with self.subTest(arguments=arguments):
                obj = run_cli("-m", "epochforkwitness", *arguments, "--json")
                self.assertEqual(obj.returncode, code, obj.stderr)
                got, expected = json.loads(obj.stdout), load(report_name)
                # Floating-point loss can differ across Torch builds. Check all
                # structural fields exactly and equality between both local runs.
                for step, fixture in zip(got["steps"], expected["steps"]):
                    self.assertEqual(step["reference_loss"], step["resumed_loss"])
                    for key in ("reference_loss", "resumed_loss"):
                        self.assertTrue(isinstance(step.pop(key), float))
                        fixture.pop(key)
                self.assertEqual(got, expected)
                report = run_cli("epochforkwitness.py", *arguments, "--summary")
                self.assertEqual(report.returncode, code, report.stderr)
                self.assertEqual(report.stdout.strip(), summary)
                for suffix in ("", ".zh-CN"):
                    self.assertIn(
                        summary, (ROOT / f"assets/demo{suffix}.svg").read_text(encoding="utf8")
                    )

    def test_ambiguous_output_mode(self):
        p = run_cli("-m", "epochforkwitness", *["--demo", "good"], "--summary", "--json")
        self.assertEqual(p.returncode, 2)
        self.assertIn("--summary", p.stderr)


class TestContinuation(unittest.TestCase):
    @staticmethod
    def factory():
        model = torch.nn.Linear(1, 1)
        return model, torch.optim.SGD(model.parameters(), lr=0.1)

    def test_rng_restoration_after_failure(self):
        initial = random.getstate(), torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            probe(self.factory, lambda m, o: float("inf"))
        self.assertEqual(initial[0], random.getstate())
        self.assertTrue(torch.equal(initial[1], torch.random.get_rng_state()))

    def test_control_horizon(self):
        for p, n in ((0, 1), (1, 0), (1, 101), (True, 1), (1, 1.5)):
            with self.subTest(prefix=p, continuation=n), self.assertRaises(ValueError):
                probe(self.factory, lambda m, o: 0, prefix=p, continuation=n)
        report = probe(self.factory, lambda m, o: 0, prefix=1, continuation=100)
        self.assertEqual(report["steps"][-1]["step"], 101)
        self.assertTrue(report["pass"])

    def test_invalid_or_changing_extra_state(self):
        for suffix in ((None,), ({"": object()},), (1, 2)):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                probe(lambda: (*self.factory(), *suffix), lambda *args: 0)
        calls = iter((self.factory(), (*self.factory(), {})))
        with self.assertRaisesRegex(ValueError, "changed"):
            probe(lambda: next(calls), lambda *args: 0)

    def test_equal_loss_can_hide_scheduler_divergence(self):
        result = demo("missing-extra")
        for step in result["steps"]:
            self.assertEqual(step["reference_loss"], step["resumed_loss"])
            self.assertIn("extras.scheduler.last_epoch", step["differences"])

    def test_nested_state_shapes_and_scalar_types(self):
        self.assertEqual(differences(torch.ones(1), torch.ones(1, dtype=torch.double)), ["state"])
        self.assertEqual(differences({"b": (1, 2), "a": 0}, {"b": (1,)}), ["state.a", "state.b"])
        self.assertEqual(differences([True], [1]), ["state[0]"])

    def test_cli_failure_diagnostic(self):
        import io
        from contextlib import redirect_stderr
        from unittest.mock import patch

        from epochforkwitness import main

        with (
            patch("epochforkwitness.demo", side_effect=ValueError("invalid sample")),
            redirect_stderr(io.StringIO()) as error,
        ):
            self.assertEqual(main(["--demo", "good"]), 2)
        self.assertIn("invalid sample", error.getvalue())

    def test_cpu_required_before_first_step(self):
        model = torch.nn.Linear(1, 1, device="meta")
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaisesRegex(ValueError, "CPU"):
            probe(lambda: (model, opt), lambda m, o: self.fail("unexpected training step"))

    def test_layered_interfaces(self):
        import io
        from contextlib import redirect_stdout

        from epochforkwitness import main

        args = ["--demo", "good"]
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(args), 0)
        self.assertTrue(json.loads(stream.getvalue())["pass"])
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main([*args, "--summary"]), 0)
        self.assertTrue(stream.getvalue().startswith("PASS  "))
