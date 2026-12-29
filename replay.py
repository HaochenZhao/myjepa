"""Read-only replay. Pillow draws actual MuJoCo geoms; never sends observations back."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
from imageio_ffmpeg import write_frames
from PIL import Image, ImageDraw, ImageFont

from evaluate import digest, trial
from scene import TASKS, rot
from sim import run

TITLE = dict(
    jepa="Spell JEPA",
    push="Spell JEPA  /  external pushes",
    cube="Single face turn",
    marker="Marker insertion",
    buds="Earbud pair + close lid",
)
DARK = "#13283d"
SIZE = (1280, 720)
FONT = ImageFont.load_default(size=22)
SMALL = ImageFont.load_default(size=17)
CORNERS = np.array(list(product([-1, 1], repeat=3)))
FACES = [
    [0, 1, 3, 2],
    [4, 6, 7, 5],
    [0, 4, 5, 1],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 5, 7, 3],
]


def render(cfg, m, d, writer):
    task = cfg["task"]
    img = Image.new("RGB", SIZE, DARK)
    draw = ImageDraw.Draw(img)
    draw.text((36, 21), "MYJEPA   /   " + TITLE[task], font=FONT, fill="white")
    draw.text(
        (1240, 24),
        f"CPU MUJOCO     {d.time:05.2f} s   /   1x",
        anchor="ra",
        fill="#b7dbed",
        font=SMALL,
    )
    x, y, t = cfg["goal"]
    # Orthographic projection and painter sorting, for inspection rather than scoring.
    for detail in [False, True]:
        w, h = (412, 566) if detail else (796, 566)
        panel = Image.new("RGB", (w, h), "#e4ebef")
        pen = ImageDraw.Draw(panel)
        elev = 0.84 if detail else 1.14
        az = -0.34 if detail else 0
        c, s = np.cos(elev), np.sin(elev)
        basis = np.array([[1.0, 0, 0], [0, -s, -c], [0, -c, s]])
        basis[:, :2] = basis[:, :2] @ rot(az)
        center = np.array([x, y, 0.068]) if detail else np.array([0.0, -0.035, 0.088])
        scale = (
            (1060 if task in ("jepa", "push") else 1990 if task == "cube" else 1920)
            if detail
            else 772
        )

        def project(points, center=center, basis=basis, scale=scale, w=w, h=h):
            return ((points - center) @ basis.T) * scale + [w / 2, h / 2, 0]

        def line(points, color, width=1, pen=pen, project=project):
            pen.line(
                [tuple(p) for p in project(np.asarray(points))[:, :2]],
                fill=color,
                width=width,
            )

        for v in np.arange(-0.5, 0.51, 0.05):
            line([(v, -0.55, 0), (v, 0.55, 0)], "#d6e1e7")
            line([(-0.55, v, 0), (0.55, v, 0)], "#d6e1e7")
        if task in ("jepa", "push"):
            for j in range(4):
                points = []
                for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
                    a, b = rot(t) @ [(j - 1.5) * 0.079 + 0.026 * dx, 0.035 * dy]
                    points.append((x + a, y + b, 0))
                line(points, "#7790a2", 2)
        faces = []
        for g in range(1, m.ngeom):
            matrix = d.geom_xmat[g].reshape(3, 3)
            size = m.geom_size[g].copy()
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
                size = [size[0], size[0], size[1]]
            xyz = project((CORNERS * size) @ matrix.T + d.geom_xpos[g])
            if (
                xyz[:, 0].max() < 0
                or xyz[:, 0].min() > w
                or xyz[:, 1].max() < 0
                or xyz[:, 1].min() > h
            ):
                continue
            color = m.geom_rgba[g, :3] * 255
            for f, idx in enumerate(FACES):
                normal = matrix[:, f // 2] * (1 if f % 2 else -1)
                if normal @ basis[2] <= 1e-7:
                    continue
                light = 0.73 + 0.28 * normal[2] - 0.1 * normal[1]
                rgb = tuple(np.clip(color * light, 0, 255).astype(int))
                v = xyz[idx]
                cube = task == "cube" and m.body(m.geom_bodyid[g]).name in (
                    "face",
                    "p0",
                )
                faces.append(
                    (
                        v[:, 2].mean(),
                        v[:, :2],
                        rgb,
                        cube,
                        f,
                        m.body(m.geom_bodyid[g]).name,
                    )
                )
        for _, v, color, cube, f, name in sorted(faces, key=lambda q: q[0]):
            pen.polygon(list(map(tuple, v)), fill=color, outline="#475467")
            if cube:
                # Sticker grid is visual only and rotates with the actual passive hinge.
                for k in (1 / 3, 2 / 3):
                    pen.line(
                        [
                            tuple(v[0] * (1 - k) + v[1] * k),
                            tuple(v[3] * (1 - k) + v[2] * k),
                        ],
                        fill=DARK,
                        width=2,
                    )
                    if f == 5:
                        pen.line(
                            [
                                tuple(v[0] * (1 - k) + v[3] * k),
                                tuple(v[1] * (1 - k) + v[2] * k),
                            ],
                            fill=DARK,
                            width=2,
                        )
                if f == 5:
                    point = v[0] * 0.66 + v.mean(axis=0) * 0.34
                    pen.ellipse((*tuple(point - 4), *tuple(point + 4)), fill="white")
        if task == "push" and np.linalg.norm(d.xfrc_applied) > 0:
            px, py = project(d.xpos[m.body("p0").id])[:2]
            pen.ellipse(
                (px - 40, py - 40, px + 40, py + 40), outline="#db3b25", width=4
            )
            pen.text((px, py - 67), "PUSH", fill="#ae2012", font=SMALL, anchor="ma")
        pen.text((16, 14), "TARGET" if detail else "WORKSPACE", font=SMALL, fill=DARK)
        img.paste(panel, (834 if detail else 24, 70))
    info = "Blue: left gripper    /    Purple: right gripper"
    if task in ("cube", "buds"):
        info += (
            "        "
            + ("Face" if task == "cube" else "Lid")
            + f" angle: {np.degrees(d.qpos[-1]):.1f} deg"
        )
    if task == "push":
        info += "        Red ring: applied force"
    draw.text((36, 662), info, font=SMALL, fill="#c7e5ef")
    draw.text(
        (1240, 662),
        "SIMULATION   /   schematic replay",
        anchor="ra",
        font=SMALL,
        fill="#c7e5ef",
    )
    writer.send(img.tobytes())


def replay(job):
    path, cfg, expected, index, video = job
    task = cfg["task"]
    if video:
        dest = path / "videos" / f"{task}-{index}.mp4"
        dest.parent.mkdir(exist_ok=True)
        writer = write_frames(
            str(dest),
            SIZE,
            fps=25,
            codec="libx264",
            output_params=["-threads", "2", "-preset", "fast", "-crf", "17"],
            quality=None,
        )
        writer.send(None)
        try:
            result = run(cfg, frame=lambda m, d, k: render(cfg, m, d, writer))
        finally:
            writer.close()
        r = dict(task=task, seed=cfg["seed"], **result)
    else:
        r = trial((task, cfg["seed"], cfg))
    assert json.loads(json.dumps(r)) == expected, (expected, r)
    print(task, index, "matches original:", r["ok"], r["errors"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--task", choices=TASKS, default="push")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--video", action="store_true")
    p.add_argument(
        "--examples",
        action="store_true",
        help="render trial zero for all tasks plus all failures",
    )
    a = p.parse_args()
    meta = json.loads((a.path / "config.json").read_text())
    assert all(digest(k) == v for k, v in meta["files"].items())
    assert digest(a.path / "manifest.jsonl") == meta["manifest"]
    assert (
        digest(a.path / "results.jsonl")
        == json.loads((a.path / "summary.json").read_text())["results"]
    )
    jobs = []
    with (
        (a.path / "manifest.jsonl").open() as cases,
        (a.path / "results.jsonl").open() as results,
    ):
        for i, (case, row) in enumerate(zip(cases, results, strict=True)):
            cfg, r = json.loads(case), json.loads(row)
            idx = i // len(TASKS)
            if (
                (idx == 0 or not r["ok"])
                if a.examples
                else (idx == a.index and cfg["task"] == a.task)
            ):
                jobs.append((a.path, cfg, r, idx, a.examples or a.video))
    if not jobs:
        p.error("trial not found")
    with get_context("fork").Pool(min(7, len(jobs))) as pool:
        pool.map(replay, jobs)


if __name__ == "__main__":
    main()
