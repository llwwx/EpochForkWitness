import random
import unittest

import torch

from epochforkwitness import demo, differences


class Test(unittest.TestCase):
    def test_good(self):
        self.assertTrue(demo("good")["pass"])

    def test_rng(self):
        self.assertEqual(demo("missing-rng")["first_divergence"], 3)

    def test_optimizer(self):
        self.assertEqual(demo("missing-optimizer")["first_divergence"], 3)

    def test_model_tensor(self):
        self.assertEqual(differences(torch.tensor([1]), torch.tensor([2])), ["state"])

    def test_container(self):
        self.assertEqual(differences({"x": [1]}, {"x": [2]}), ["state.x[0]"])

    def test_rng_restored(self):
        a = random.getstate()
        b = torch.random.get_rng_state().clone()
        demo("good")
        self.assertEqual(a, random.getstate())
        self.assertTrue(torch.equal(b, torch.random.get_rng_state()))
