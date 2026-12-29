"""Read-only visual rig driven by MuJoCo transforms; no dynamics or controller hooks."""

import ctypes as ct
from math import sin, cos, radians, tan, sqrt, pi
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IDENTITY = np.eye(3)
X, Y, Z = IDENTITY
DARK = (47, 47, 51)
METAL = (103, 103, 106)
WHITE = (239, 238, 235)
BLACK = (27, 27, 29)
PALETTE = [(54, 133, 201), (31, 169, 111), (193, 48, 52), (239, 190, 48)]


def unit(v):
    return v / np.linalg.norm(v)


def frame(z, x):
    z = unit(z)
    y = unit(np.cross(z, x))
    return np.column_stack((np.cross(y, z), y, z))


def camera(eye, at, up, angle):
    f = unit(at - eye)
    right = unit(np.cross(f, up))
    return [*eye, *right, *np.cross(right, f), *f, tan(radians(angle / 2))]


class Studio:
    def __init__(self, task):
        self.task = task
        self.buds = task == "buds"
        self.parts = []
        self.origin = np.zeros(3)
        self.R = IDENTITY

    def local(self, p, R=IDENTITY):
        self.origin = np.asarray(p)
        self.R = R

    def add(self, p, half, col, kind=0, bevel=0.001, gloss=18, R=IDENTITY):
        self.parts.append(
            [
                *(self.origin + self.R @ p),
                *(self.R @ R).T.ravel(),
                *half,
                *col,
                kind,
                min(bevel, 0.85 * min(half)),
                gloss,
            ]
        )

    def tube(self, a, b, r, col, gloss=22):
        a, b = np.asarray(a), np.asarray(b)
        v = b - a
        self.add(
            (a + b) / 2,
            (r, r, np.linalg.norm(v) / 2),
            col,
            1,
            0.002,
            gloss,
            frame(v, X if abs(unit(v)[0]) < 0.9 else Y),
        )

    def ball(self, p, r, col, gloss=25):
        self.add(p, (r, r, r), col, 2, gloss=gloss)

    def set(self, wide):
        self.local((0, 0, 0))
        desk = (18, 77, 240) if self.buds else (229, 226, 222)
        wall = (
            (222, 207, 203)
            if self.buds
            else (152, 166, 145)
            if self.task == "marker"
            else (173, 175, 168)
        )
        if wide:
            self.add((0, -0.184, -0.023), (0.815, 0.53, 0.023), desk, gloss=5)
            self.add((0, -0.425, 0.002), (0.408, 0.075, 0.002), BLACK, gloss=10)
            for s in (-1, 1):
                self.add((0, -0.425 + s * 0.067, 0.004), (0.404, 0.004, 0.001), METAL)
                self.add((0.33 * s, -0.425, 0.006), (0.071, 0.063, 0.002), DARK)
                for a in (-1, 1):
                    for b in (-1, 1):
                        pos = np.array(
                            [0.33 * s + a * 0.061, -0.425 + b * 0.052, 0.008]
                        )
                        self.tube(pos, pos + 0.002 * Z, 0.003, METAL)
        else:
            self.add((0, -0.135, -0.023), (0.59, 0.48, 0.023), desk, gloss=5)
        self.add((0, 0.362, 0.36), (2, 0.016, 1), wall, gloss=1)
        for s in [-1, 1]:
            self.add(
                (s * (0.88 if wide else 0.62), 0, 0.36), (0.02, 1.0, 1.0), wall, gloss=1
            )
        self.add((0, -1.7 if wide else -0.95, 0.12), (1, 0.02, 0.9), wall, gloss=1)
        self.add((0, 0, -0.40), (1, 1, 0.02), DARK)

    def arm(self, i, base, R, fork):
        # Two-link display chain: elbow sits on the intersection of two spheres.
        # Only the wrist and fingertip poses come from the evaluated robot.
        side = 2 * i - 1
        enamel = WHITE if self.buds else (61, 60, 65)
        self.local((0, 0, 0))
        shoulder = np.array([side * 0.33, -0.425, 0.115])
        end = base + R[:, 2] * 0.164
        self.tube(shoulder - Z * 0.116, shoulder, 0.055, enamel)
        self.tube(shoulder - Z * 0.116, shoulder - Z * 0.102, 0.071, BLACK)
        delta = end - shoulder
        vec = unit(delta)
        up = unit(Z * 0.60 + side * X * 0.59 - Y * 0.80)
        if abs(up @ vec) > 0.996:
            up = Y
        elbow = (
            shoulder
            + delta / 2
            + unit(up - (up @ vec) * vec) * sqrt(max(0, 0.479**2 - delta @ delta / 4))
        )
        for a, b, r in [(shoulder, elbow, 0.039), (elbow, end, 0.029)]:
            u = unit(b - a)
            self.tube(a, b, r, enamel, 42)
            self.tube(a + u * 0.063, b - u * 0.08, r + 0.001, enamel, 47)
            self.tube(a + u * 0.078, a + u * 0.081, r + 0.0014, BLACK)
            self.tube(b - u * 0.095, b - u * 0.09, r + 0.002, DARK)
            self.tube(a + u * 0.036, a + u * 0.047, r + 0.003, METAL)
            self.tube(b - u * 0.055, b - u * 0.04, r + 0.002, DARK)
            self.tube(b - u * 0.034, b - u * 0.022, r + 0.002, enamel)
        for point, r in [(shoulder, 0.056), (elbow, 0.049), (end, 0.036)]:
            self.ball(point, r, enamel, 39)
            self.tube(point - X * r, point + X * r, r * 0.91, enamel, 42)
            self.tube(
                point + X * r * side, point + X * (r + 0.004) * side, r * 0.76, DARK
            )
            self.tube(
                point + X * (r + 0.004) * side,
                point + X * (r + 0.006) * side,
                r * 0.54,
                METAL,
            )
        self.local(base, R)
        self.tube(Z * 0.102, Z * 0.165, 0.027, enamel, 42)
        self.tube(Z * 0.13, Z * 0.14, 0.030, BLACK)
        self.tube(Z * 0.105, Z * 0.112, 0.028, METAL)
        self.add((0, 0, 0.095), (0.033, 0.019, 0.016), enamel, bevel=0.005)
        self.add((0, 0, 0.073), (0.055, 0.011, 0.008), DARK, bevel=0.002)
        self.add((0, 0, 0.068), (0.045, 0.0115, 0.003), METAL)
        # The camera is offset from the jaws; its horizontal axis follows wrist yaw.
        s = 1 if self.task == "cube" else -1
        self.add((0, 0.034 * s, 0.119), (0.012, 0.026, 0.004), enamel)
        self.add((0, 0.063 * s, 0.118), (0.042, 0.011, 0.009), WHITE, bevel=0.004)
        self.add((0, 0.063 * s, 0.109), (0.037, 0.008, 0.0015), BLACK)
        for j in (-1, 1):
            self.tube(
                np.array([j * 0.025, s * 0.063, 0.11]),
                np.array([j * 0.025, s * 0.063, 0.106]),
                0.004,
                METAL,
            )
        return camera(
            base + R @ np.array([0, s * 0.064, 0.083]),
            base + R @ np.array([0, s * 0.021, 0]),
            s * R[:, 1],
            61,
        )

    def robot(self, d):
        cameras = []
        for i in (0, 1):
            w = d.body(f"w{i}")
            R = w.xmat.reshape(3, 3).copy()
            fork = i == 0 and self.task == "cube"
            if fork:
                R = R @ np.column_stack((X, Z, -Y))
            cameras.append(self.arm(i, w.xpos, R, fork))
            for j, sign in enumerate((-1, 1)):
                self.local(d.body(f"f{i}{j}").xpos, R)
                self.add(
                    (sign * 0.003, 0, 0), (0.003, 0.005, 0.007), BLACK, bevel=0.0006
                )
                self.add(
                    (sign * 0.004, 0, 0.028), (0.0024, 0.005, 0.024), DARK, bevel=0.0007
                )
                self.add(
                    (sign * 0.008, 0, 0.032),
                    (0.0024, 0.005, 0.022),
                    DARK,
                    bevel=0.0007,
                    R=frame(unit(Z + sign * X * 0.18), Y),
                )
                self.add((sign * 0.006, 0, 0.054), (0.0045, 0.007, 0.011), DARK)
                self.add((sign * 0.004, 0, 0.062), (0.009, 0.0085, 0.004), BLACK)
                for k in (0, 1):
                    p = np.array([sign * 0.004, 0, 0.056 + k * 0.006])
                    self.tube(p - Y * 0.009, p + Y * 0.009, 0.0015, METAL)
        return cameras

    def glyph(self, j):
        color = PALETTE[j]

        # Cosmetic rounded strokes, in the letter body's frame. Coordinates in mm.
        def stroke(x, y, a, b, width=8):
            u = unit(np.array([a - x, b - y, 0.0]))
            self.add(
                ((x + a) * 0.0005, (y + b) * 0.0005, 0),
                (np.hypot(a - x, b - y) * 0.0005 + 0.0004, width * 0.0005, 0.011),
                color,
                bevel=0.0007,
                gloss=29,
                R=frame(Z, u),
            )

        if j == 0:
            stroke(14, 30, 14, -10, 14)
            theta = np.linspace(0, -pi * 0.92, 15)
            for a, b in zip(theta, theta[1:]):
                stroke(
                    15 * cos(a) - 1,
                    16 * sin(a) - 10,
                    15 * cos(b) - 1,
                    16 * sin(b) - 10,
                    10,
                )
        elif j in (1, 2):
            stroke(-14, -30, -14, 30, 14)
            stroke(-14, 26, 19 if j == 1 else 7, 26)
            stroke(-14, 0, 15 if j == 1 else 7, 0)
            if j == 1:
                stroke(-14, -26, 19, -26)
            else:
                theta = np.linspace(-pi / 2, pi / 2, 18)
                for a, b in zip(theta, theta[1:]):
                    stroke(
                        7 + 11 * cos(a),
                        13 + 13 * sin(a),
                        7 + 11 * cos(b),
                        13 + 13 * sin(b),
                    )
        else:
            stroke(-19, -29, -13, 7, 12)
            stroke(-13, 7, -4, 27, 11)
            stroke(-4, 26, 4, 26, 9)
            stroke(4, 27, 19, -29, 10)
            stroke(-13, -10, 13, -10)

    def cube(self, d):
        colors = [
            ((246, 140, 41), (202, 37, 44)),
            ((238, 238, 230), (226, 192, 53)),
            ((39, 166, 90), (49, 112, 217)),
        ]
        for k in range(3):
            body = d.body("face" if k == 2 else "p0")
            self.local(body.xpos, body.xmat.reshape(3, 3))
            for i in range(-1, 2):
                for j in range(-1, 2):
                    p = np.array([i * 0.02, j * 0.02, 0 if k == 2 else 0.02 * k - 0.01])
                    self.add(p, (0.0099,) * 3, BLACK, bevel=0.0016)
                    for axis, sign in enumerate([i, j, k - 1]):
                        if not sign:
                            continue
                        size = np.full(3, 0.00955)
                        size[axis] = 0.00048
                        self.add(
                            p + IDENTITY[axis] * sign * 0.00987,
                            size,
                            colors[axis][int(sign > 0)],
                            bevel=0.00038,
                            gloss=48,
                        )

    def props(self, d):
        if self.task == "cube":
            return self.cube(d)
        if self.task in ("jepa", "push"):
            for j in range(4):
                body = d.body(f"p{j}")
                self.local(body.xpos, body.xmat.reshape(3, 3))
                self.glyph(j)
            return
        body = d.body("target")
        self.local(body.xpos, body.xmat.reshape(3, 3))
        if self.task == "marker":
            for i in range(36):
                a = i * pi / 18
                u = np.array([cos(a), sin(a), 0])
                self.add(
                    0.015 * u + 0.027 * Z,
                    (0.003, 0.00134, 0.027),
                    (147, 184, 163),
                    R=frame(Z, u),
                    bevel=0.00015,
                )
            body = d.body("p0")
            self.local(body.xpos, body.xmat.reshape(3, 3))
            self.tube(-Z * 0.060, Z * 0.060, 0.009, WHITE)
            self.tube(Z * 0.059, Z * 0.084, 0.0092, BLACK)
            self.tube(-Z * 0.060, -Z * 0.056, 0.0091, BLACK)
            for h in (0.038, 0.042):
                self.tube(Z * h, Z * (h + 0.001), 0.00905, (127, 137, 146))
            return
        self.add((0, 0, 0.001), (0.046, 0.033, 0.001), (68, 62, 68))
        self.add((0, 0, 0.013), (0.009, 0.017, 0.012), WHITE, bevel=0.004)
        for sign in [-1, 1]:
            self.add(
                (sign * 0.027, 0, 0.012), (0.004, 0.016, 0.012), WHITE, bevel=0.003
            )
            self.add(
                (0, sign * 0.013, 0.012), (0.031, 0.005, 0.012), WHITE, bevel=0.003
            )
            self.add((sign * 0.029, 0.015, 0.035), (0.002, 0.003, 0.0085), WHITE)
        lid = d.body("lid")
        self.local(lid.xpos, lid.xmat.reshape(3, 3))
        self.add(
            (0, -0.018, 0.001), (0.031, 0.018, 0.003), WHITE, bevel=0.0025, gloss=46
        )
        for j in range(2):
            b = d.body(f"p{j}")
            self.local(b.xpos, b.xmat.reshape(3, 3))
            self.tube(-Z * 0.012, Z * 0.014, 0.005, WHITE, 45)
            self.add((0, 0, 0.021), (0.009, 0.010, 0.009), WHITE, 2, gloss=43)
            self.add((0, (2 * j - 1) * 0.009, 0.021), (0.004, 0.0015, 0.003), BLACK, 2)

    def create(self, d, wide=False):
        self.parts = []
        self.set(wide)
        self.props(d)
        left, right = self.robot(d)
        if wide:
            cams = [
                camera(
                    np.array([0.012, -1.21, 1.73]), np.array([0, -0.306, 0.11]), Z, 34
                )
            ]
        else:
            eye = np.array([0.005, -0.445, 0.855])
            at = np.array([0, 0.007, 0.01])
            angle = 38
            if self.task == "cube":
                at = d.body("p0").xpos.copy() * [1, 1, 0]
                eye = at + np.array([0, -0.33, 0.58])
                angle = 38
            if self.task == "marker":
                angle = 30
                at = np.array([0, 0, 0.036])
            if self.buds:
                eye = np.array([0, -0.62, 0.51])
                at = np.array([0, 0.035, 0.012])
                angle = 44
            head = camera(eye, at, Z, angle)
            cams = [head, left, right] if self.buds else [left, head, right]
        return np.asarray(self.parts, dtype="f"), np.asarray(cams, dtype="f")


def compile_native():
    source = Path(__file__).with_name("camera_cpu.cpp")
    lib = source.with_suffix(".so")
    if not lib.exists() or lib.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(
            [
                "g++",
                "-Ofast",
                "-march=native",
                "-fno-finite-math-only",
                "-std=c++17",
                "-shared",
                "-fopenmp",
                "-fPIC",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
    return lib


class Renderer:
    def __init__(self, task, scale=1, samples=6, threads=6, wide=False):
        self.studio = Studio(task)
        self.wide = wide
        self.samples = samples
        self.threads = threads
        self.draw = ct.CDLL(str(compile_native())).draw
        self.draw.argtypes = (
            [ct.c_void_p, ct.c_int, ct.c_void_p] + [ct.c_int] * 5 + [ct.c_void_p]
        )
        self.draw.restype = None
        self.w, self.h = (
            (960 * scale, 540 * scale) if wide else (320 * scale, 240 * scale)
        )
        self.top = 0 if wide or task == "buds" else 28 * scale
        self.out = np.zeros(
            (self.h + self.top, self.w if wide else 3 * self.w, 3), np.uint8
        )
        if self.top:
            band = Image.new("RGB", (self.w * 3, self.top), "#242320")
            pen = ImageDraw.Draw(band)
            for i, label in enumerate(["Left Wrist", "Head Camera", "Right Wrist"]):
                pen.text(
                    (self.w * i + 10 * scale, 5 * scale),
                    f"{label}  ({self.w}x{self.h})",
                    fill="#eeece8",
                    font=ImageFont.load_default(size=16 * scale),
                )
            self.out[: self.top] = np.asarray(band)

    def render(self, d):
        shapes, cams = self.studio.create(d, self.wide)
        assert (
            shapes.shape[1] == 21
            and cams.shape[1] == 13
            and np.isfinite(shapes).all()
            and np.isfinite(cams).all()
        )
        self.draw(
            shapes.ctypes.data,
            len(shapes),
            cams.ctypes.data,
            len(cams),
            self.w,
            self.h,
            self.samples,
            self.threads,
            self.out[self.top :].ctypes.data,
        )
        return self.out
