"""Simulator side only. Physical primitives, surface paint, and RGB cameras."""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import numpy as np
from jointed.film import Geometry
from .calibration import H, W, F, Z, Y


@lru_cache(None)
def compile_native():
    src = Path(__file__).with_name("sensor.cpp")
    key = hashlib.sha256(src.read_bytes() + Path("camera_cpu.cpp").read_bytes()).hexdigest()[:16]
    so = src.with_name(f"sensor-{key}.so")
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fopenmp", "-fPIC", "-shared", str(src), "-o", str(tmp)],
            check=True,
        )
        tmp.replace(so)
    lib = ct.CDLL(str(so.resolve()))
    lib.snap.argtypes = [
        ct.c_void_p,
        ct.c_int,
        *([ct.c_float] * 3),
        ct.c_int,
        ct.c_int,
        ct.c_uint32,
        ct.c_void_p,
    ]
    lib.draw.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, *([ct.c_int] * 5), ct.c_void_p]
    lib.snap.restype = lib.draw.restype = None
    return lib


class Painted(Geometry):
    """Visible paint only: no changes to collision geometry, inertia or contact."""

    def __init__(self, task):
        self.task = task
        self.buds = task == "buds"

    def create(self, d, wide=False):
        rows, cams = super().create(d, wide)
        extra = []

        def stripe(body, x, y, z, w, h, color):
            b = d.body(body)
            R = b.xmat.reshape(3, 3)
            extra.append(
                [*(b.xpos + R @ [x, y, z]), *R.T.ravel(), w, h, 0.00001, *color, 0, 0.000005, 2]
            )

        pink = (210, 50, 186)
        if self.task in ("jepa", "push"):
            # Baseline has no visible letter slots. Paint the top edge of the goal row.
            stripe("target", 0, 0.04, 0.00002, 0.148, 0.002, pink)
        if self.task == "cube":
            rows[0, 15:18] = (144, 146, 148)
        if self.task in ("buds", "marker"):
            # Paint the existing front lip of the socket and a two-tone cap or L/R stripe.
            if self.buds:
                stripe("target", 0, -0.013, 0.02402, 0.030, 0.004, pink)
            else:
                stripe("target", 0, -0.016, 0.05402, 0.0105, 0.0045, pink)
            for j in range(2 if self.buds else 1):
                z = 0.03002 if self.buds else 0.08402
                stripe(
                    "p" + str(j), -0.0035, 0, z, 0.0035, 0.004, (236, 66, 38) if not j else (29, 188, 83)
                )
                stripe("p" + str(j), 0.0035, 0, z, 0.0035, 0.004, (243, 190, 36))
        if extra:
            rows = np.vstack((rows, np.asarray(extra, np.float32)))
        return rows, cams


class Camera:
    def __init__(self, task, seed):
        self.lib = compile_native()
        self.scene = Painted(task)
        self.rng = np.random.default_rng(seed)

    def __call__(self, d, name):
        rows, cams = self.scene.create(d)
        if name == "top":
            rgb = np.empty((H, W, 3), np.uint8)
            self.lib.snap(
                rows.ctypes.data,
                len(rows),
                Z / 1000,
                Y / 1000,
                F,
                W,
                H,
                int(self.rng.integers(2**32)),
                rgb.ctypes.data,
            )
        else:
            assert name in ("wrist0", "wrist1") and self.scene.task in ("jepa", "push")
            cam = cams[int(name[-1]) * 2]
            rgb = np.empty((144, 192, 3), np.uint8)
            self.lib.draw(
                rows.ctypes.data, len(rows), cam.ctypes.data, 1, 192, 144, 1, 1, rgb.ctypes.data
            )
        return rgb
