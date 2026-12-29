"""Re-render frozen runs as three camera RGB or a separate third-person view."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from imageio_ffmpeg import write_frames
from PIL import Image
from cameras import Renderer as CPU, compile_native
import numpy as np
import mujoco as mj
from evaluate import digest
from scene import TASKS
from .sim import run


class Geometry:
    """One shape per simulated collision geom. No reconstructed links or props."""

    def create(self, d, wide=False):
        m = d.model
        if not hasattr(self, "rows"):
            self.rows = np.empty((m.ngeom, 21), np.float32)
            self.rows[:, 12:15] = m.geom_size
            self.rows[:, 15:18] = 255 * m.geom_rgba[:, :3]
            for i, kind in enumerate(m.geom_type):
                if kind == mj.mjtGeom.mjGEOM_BOX:
                    self.rows[i, 18] = 0
                elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                    self.rows[i, 18] = 1
                    r, h = m.geom_size[i, :2]
                    self.rows[i, 12:15] = (r, r, h)
                elif kind == mj.mjtGeom.mjGEOM_SPHERE:
                    self.rows[i, 18] = 2
                    self.rows[i, 12:15] = m.geom_size[i, 0]
                else:
                    raise ValueError(f"Unsupported physical geometry {kind}")
            self.rows[:, 19] = np.minimum(0.001, self.rows[:, 12:15].min(axis=1) * 0.18)
            self.rows[:, 20] = np.where(m.geom_bodyid == 0, 3, 23)
        self.rows[:, :3] = d.geom_xpos
        self.rows[:, 3:12] = d.geom_xmat.reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)
        names = (
            ["wide"]
            if wide
            else (["head", "wrist0", "wrist1"] if self.buds else ["wrist0", "head", "wrist1"])
        )
        cams = []
        for name in names:
            i = m.camera(name).id
            right, up, back = d.cam_xmat[i].reshape(3, 3).T
            cams.append([*d.cam_xpos[i], *right, *up, *-back, np.tan(np.deg2rad(m.cam_fovy[i] / 2))])
        return self.rows, np.array(cams, dtype=np.float32)


class Renderer(CPU):
    def __init__(self, task, *args):
        super().__init__(task, *args)
        self.studio = Geometry()
        self.studio.buds = task == "buds"


def records(path):
    meta = json.loads((path / "config.json").read_text())
    if "jointed/model.py" not in meta["files"]:
        raise ValueError("Expected a jointed run")
    report = json.loads((path / "summary.json").read_text())
    for name, sha in meta["files"].items():
        if digest(name) != sha:
            raise RuntimeError(f"Changed evaluation file: {name}")
    if (
        digest(path / "manifest.jsonl") != meta["manifest"]
        or digest(path / "results.jsonl") != report["results"]
    ):
        raise RuntimeError("Run metadata mismatch")
    with (path / "manifest.jsonl").open() as a, (path / "results.jsonl").open() as b:
        for i, (case, result) in enumerate(zip(a, b, strict=True)):
            cfg, r = json.loads(case), json.loads(result)
            if cfg["seed"] != r["seed"] or cfg["task"] != r["task"]:
                raise ValueError("Mismatched trial")
            yield i // len(TASKS), cfg, r


def render(job):
    args, idx, cfg, expected = job
    task = cfg["task"]
    folder = args.path / ("wide" if args.wide else "tricam")
    folder.mkdir(exist_ok=True)
    out = folder / f"{task}-{idx}.mp4"
    tmp = out.with_suffix(f".{os.getpid()}.partial.mp4")
    renderer = Renderer(task, args.scale, args.samples, args.threads, args.wide)
    h, w = renderer.out.shape[:2]
    kwargs = dict(
        fps=25,
        macro_block_size=1,
        codec="libx264",
        quality=None,
        output_params=[
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
        ],
    )
    writer = write_frames(str(tmp), (w, h), **kwargs)
    writer.send(None)
    frames = 0

    def capture(m, d, k):
        nonlocal frames
        image = renderer.render(d)
        writer.send(image.tobytes())
        frames += 1
        if args.still is not None and frames == args.still + 1:
            Image.fromarray(image).save(out.with_suffix(".png"))

    try:
        try:
            result = run(cfg, frame=capture)
        finally:
            writer.close()
        actual = dict(task=task, seed=cfg["seed"], **result)
        if json.loads(json.dumps(actual)) != expected:
            raise RuntimeError(f"Physics mismatch: {out}")
        if tmp.stat().st_size < 1000:
            raise RuntimeError("Video encode failed")
        tmp.replace(out)
        out.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    task=task,
                    seed=cfg["seed"],
                    index=idx,
                    samples=args.samples,
                    frames=frames,
                    size=[w, h],
                    fps=25,
                    match=True,
                    ok=expected["ok"],
                    errors=expected["errors"],
                    geometry="mujoco_collision",
                    sha256=digest(out),
                ),
                indent=2,
            )
        )
        print(out, frames, "frames; matched original; success:", result["ok"], flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--task", choices=TASKS, default="push")
    p.add_argument("--index", type=int, default=0)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument(
        "--first", action="store_true", help="first trial of each task, regardless of outcome"
    )
    selection.add_argument("--examples", action="store_true", help="first trial per task and any failures")
    p.add_argument("--wide", action="store_true", help="one wide view instead of three cameras")
    p.add_argument("--scale", type=int, choices=(1, 2), default=1)
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--still", type=int, help="also export zero-based frame number as PNG")
    args = p.parse_args()
    if min(args.samples, args.threads, args.jobs) <= 0:
        p.error("samples, jobs and threads must be positive")
    jobs = []
    for idx, cfg, r in records(args.path):
        selected = idx == args.index and cfg["task"] == args.task
        if args.first or args.examples:
            selected = idx == 0 or (args.examples and not r["ok"])
        if selected:
            jobs.append((args, idx, cfg, r))
    if not jobs:
        p.error("trial not found")
    compile_native()
    with get_context("fork").Pool(min(len(jobs), args.jobs)) as pool:
        pool.map(render, jobs)


if __name__ == "__main__":
    main()
