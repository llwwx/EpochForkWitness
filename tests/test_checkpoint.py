import random
import unittest

import torch

from epochforkwitness import GeneratorState, demo, probe


class Slot:
    def __init__(self):
        self.value = 0

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


def factory():
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return (
        model,
        optimizer,
        {"slot": Slot(), "sampler": GeneratorState(torch.Generator().manual_seed(3))},
    )


class Restore(unittest.TestCase):
    def test_step_overwrites_checkpoint_evidence(self):
        def reset(model, optimizer, extras):
            extras["slot"].value = 42
            return 0.0

        self.assertTrue(probe(factory, reset, restore_extras=False)["pass"])
        result = probe(factory, reset, restore_extras=False, check_restore=True)
        self.assertFalse(result["pass"])
        self.assertIsNone(result["first_divergence"])
        self.assertEqual(result["restore_differences"], ["extras.slot.value"])

    def test_custom_generator_continues_exactly(self):
        def step(model, optimizer, extras):
            return torch.rand((), generator=extras["sampler"].generator)

        good = probe(factory, step, check_restore=True)
        self.assertTrue(good["pass"])
        self.assertEqual(good["restore_differences"], [])
        bad = probe(factory, step, check_restore=True, restore_extras=False)
        self.assertEqual(bad["restore_differences"], ["extras.sampler.state"])
        self.assertEqual(bad["first_divergence"], 3)

    def test_missing_global_rng_and_caller_restoration(self):
        prior = (random.getstate(), torch.random.get_rng_state())
        r = demo("missing-rng", check_restore=True)
        self.assertEqual(r["restore_differences"], ["rng.python", "rng.torch_cpu"])
        self.assertEqual(random.getstate(), prior[0])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), prior[1]))

    def test_transient_learning_rate_discrepancy(self):
        result = demo("missing-extra", check_restore=True)
        path = "extras.scheduler._last_lr[0]"
        self.assertIn(path, result["restore_differences"])
        self.assertNotIn(path, result["steps"][0]["differences"])

    def test_optimizer_omission(self):
        self.assertTrue(
            any(
                path.startswith("optimizer.")
                for path in demo("missing-optimizer", check_restore=True)["restore_differences"]
            )
        )

    def test_validation_before_training(self):
        with self.assertRaises(ValueError):
            GeneratorState(random.Random())
        for opts in ({"seed": True}, {"seed": 2**64}, {"seed": -(2**63) - 1}, {"check_restore": 1}):
            with self.assertRaises(ValueError):
                probe(lambda: self.fail("unexpected build"), lambda *a: 0, **opts)
        with self.assertRaisesRegex(ValueError, "factory"):
            probe(lambda: None, lambda *a: 0)
