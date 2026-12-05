import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import vde, gw
from report import aggregate
from scienceqa import sample_ids, parse_answer


class Tests(unittest.TestCase):
    def test_entropy(self):
        x = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
        np.testing.assert_allclose(vde(x + 7), [np.log(2), 1])

    def test_invalid(self):
        for x in (np.zeros((3, 3)), [[np.nan, 1], [1, 0]]):
            with self.assertRaises(ValueError):
                vde(x)

    def test_gw(self):
        x = np.eye(2)
        self.assertAlmostEqual(gw(x, x[::-1]), 0)
        with self.assertRaises(ValueError):
            gw(x, np.eye(3))

    def test_samples(self):
        for model in ["clip", "siglip"]:
            ids = pd.read_csv(f"reference/{model}/visual_ids.csv")
            for seed in range(2026, 2031):
                np.testing.assert_array_equal(ids[str(seed)], sample_ids(model, seed, 100))

    def test_choices(self):
        self.assertEqual(parse_answer("F.", 6), "F")
        self.assertEqual(parse_answer("F.", 4), "")

    def test_reference(self):
        for model, expected in [("siglip", [[27,26,25], [27,26,20]]),
                                ("clip", [[23,24,22], [23,21,22]])]:
            _, ranks = aggregate(Path("reference"), model)
            self.assertEqual([r["top3"] for r in ranks], expected)
            self.assertTrue(all(r["hit"] for r in ranks))
