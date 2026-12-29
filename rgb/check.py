"""Sensor isolation and image causality on fresh development cases."""

import ast
from pathlib import Path
from secrets import randbits
import unittest
import numpy as np
from jointed.layout import sample
from jointed.sim import reset
from scene import TASKS
from .camera import Camera
from .evaluate import POLICY, size
from .offline import reproduce
from .sim import run
from .vision import scan


class Checks(unittest.TestCase):
    def test_imports(self):
        self.assertLessEqual(size(), 5120)
        for file in POLICY:
            for node in ast.walk(ast.parse(Path(file).read_text())):
                if isinstance(node, ast.Import):
                    self.assertEqual([m.name for m in node.names], ["numpy"])
                if isinstance(node, ast.ImportFrom):
                    self.assertIn(node.module, ["vision", "calibration", "math", "cmath"])

    def test_blackout(self):
        for task in TASKS:
            with self.subTest(task=task):
                cfg = sample(task, "train", randbits(128) << 1)
                with self.assertRaisesRegex(ValueError, "missing RGB"):
                    run(cfg, sensor=lambda *_: lambda *_: np.zeros((1152, 2048, 3), np.uint8))

    def test_rgb_only(self):
        for task in TASKS:
            with self.subTest(task=task):
                cfg = sample(task, "train", randbits(128) << 1)
                shots = []
                r = run(cfg, record=lambda name, k, im: shots.append((name, im)))
                key = "jepa" if task == "push" else task
                self.assertEqual(r["actions"], reproduce(key, iter(shots)))
                if task == "push":
                    self.assertEqual(len(r["hits"]), 2)
                    self.assertGreaterEqual(sum(s == "top" for s, _ in shots), 3)
                if task == "jepa":
                    hidden = [(s, im if s == "top" else np.zeros_like(im)) for s, im in shots]
                    with self.assertRaises((ValueError, StopIteration)):
                        reproduce(key, iter(hidden))

    def test_image_translation(self):
        cfg = sample("marker", "train", randbits(128) << 1)
        _, d, _ = reset(cfg)
        rgb = Camera("marker", cfg["sensor"])(d, "top")
        goal, items = scan("marker", rgb)
        moved, other = scan("marker", np.roll(rgb, 16, axis=1))
        self.assertAlmostEqual((moved[0] - goal[0]).real, 16 * (710 - 54) / 1500, places=4)
        self.assertAlmostEqual((other[0][0] - items[0][0]).real, 16 * (710 - 144) / 1500, places=4)


if __name__ == "__main__":
    unittest.main()
