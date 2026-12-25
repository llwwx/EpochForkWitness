import unittest
from epochforkwitness import demo, probe
import torch


class V02(unittest.TestCase):
    def test_scheduler_omission(self):
        r = demo("missing-extra")
        self.assertFalse(r["pass"])
        self.assertTrue(
            any(x.startswith("extras.scheduler") for x in r["steps"][0]["differences"])
        )

    def test_scheduler_restored(self):
        self.assertTrue(demo("good")["pass"])

    def test_legacy_factory(self):
        def factory():
            m = torch.nn.Linear(2, 1)
            return m, torch.optim.SGD(m.parameters(), lr=0.1)

        def step(m, o):
            o.zero_grad()
            z = m(torch.ones(1, 2)).sum()
            z.backward()
            o.step()
            return z.detach()

        self.assertTrue(probe(factory, step)["pass"])
