"""Measure image-only estimates against labels AFTER inference (fresh dev only)."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from secrets import randbits
from multiprocessing import Pool
from math import pi
import numpy as np
from .camera import Camera, compile_native
from .vision import scan
from jointed.layout import sample
from jointed.sim import reset


def trial(task):
    cfg = sample(task, "train", randbits(128) << 1)
    _, d, _ = reset(cfg)
    im = Camera(task, cfg["sensor"])(d, "top")
    g, p = scan(task, im)

    def err(a, b):
        period = pi / 2 if task == "cube" else 2 * pi
        return abs(a[0] - 1000 * complex(*b[:2])), abs(
            (a[-1] - b[-1] + period / 2) % period - period / 2
        ) * 180 / pi

    return [err(a, b) for a, b in zip(p, cfg["poses"])] + ([err(g, cfg["goal"])] if g else [])


if __name__ == "__main__":
    compile_native()
    with Pool(32) as pool:
        for t in ["jepa", "marker", "buds", "cube"]:
            r = pool.map(trial, [t] * 300)
            print(
                t,
                "p95/max error (mm, degree); goal last except cube",
                np.percentile(r, [95, 100], axis=0).round(4),
                flush=True,
            )
