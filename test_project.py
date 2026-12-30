import unittest
import numpy as np
import torch
from codematch import examples, ranking, Joint
class CodeTests(unittest.TestCase):
    def test_no_future_attempt_features(self):
        problems = {(1, str(i)): dict(rating=900, tags=["math"]) for i in range(9)}
        hist = [(i, i, (1, str(i)), False) for i in range(4)]

        def first(seq):
            splits, _, _ = examples(problems, {"fake": seq})
            return next(a for a in splits if len(a))

        x, m, y, _, _ = first(hist)
        self.assertTrue(m[0, 0])
        self.assertFalse(m[0, y[0]])
        self.assertTrue(torch.equal(x[0], first(hist[:2])[0][0]))
        rank, _ = Joint(9)(x, m)
        self.assertTrue(torch.isneginf(rank[m]).all())

    def test_rank_metric(self):
        res = ranking(
            torch.tensor([[1.0, 3.0, 2.0]]), torch.tensor([2]), torch.tensor([0])
        )
        self.assertEqual(res["MRR"], 0.5)


class ApplicationTests(unittest.TestCase):
    def test_unseen_practice(self):
        from practice import suggest

        result = suggest(["2000A+", "2000B-"])
        self.assertEqual(len(result), 5)
        self.assertFalse({(2000, "A"), (2000, "B")} & {r[0] for r in result})
