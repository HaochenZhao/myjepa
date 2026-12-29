"""Precommit all trials before running a frozen policy. No selection or resets."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
import sys
import time
import secrets
import shutil
import platform
from pathlib import Path
from multiprocessing import get_context
from collections import Counter
import numpy as np
import mujoco as mj
from scene import TASKS
from jointed.layout import sample
from jointed.evaluate import FILES as SIM_FILES
from .camera import compile_native
from .sim import run
from evaluate import digest, lower

POLICY = ("rgb/vision.py", "rgb/calibration.py", "rgb/policy.py")
FILES = (
    *SIM_FILES,
    *POLICY,
    "rgb/__init__.py",
    "rgb/sim.py",
    "rgb/evaluate.py",
    "rgb/sensor.cpp",
    "rgb/camera.py",
    "camera_cpu.cpp",
    "jointed/film.py",
    "cameras.py",
)


def size():
    return sum(Path(p).stat().st_size for p in POLICY)


def trial(item):
    task, seed, cfg = item
    try:
        result = run(cfg)
        json.dumps(result, allow_nan=False)
    except Exception as exc:
        result = dict(ok=False, errors=[repr(exc)])
    return dict(task=task, seed=seed, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("-n", type=int, default=100)
    parser.add_argument("-j", type=int, default=8)
    parser.add_argument("--root", type=int, help="replay an earlier batch")
    compile_native()
    args = parser.parse_args()
    assert 0 < args.n < 2**32 and args.j >= 1
    start = time.monotonic()
    path = Path("runs") / ("rgb-" + args.split + "-" + str(time.time_ns()))
    path.mkdir(parents=True)
    (path / "jointed").mkdir()
    (path / "rgb").mkdir()
    before = {p: digest(p) for p in FILES}
    for p in FILES:
        shutil.copyfile(p, path / p)
    root = secrets.randbits(128) if args.root is None else args.root
    assert 0 <= root < 2**128
    items = []
    with (path / "manifest.jsonl").open("x") as out:
        for j in range(args.n):
            for i, task in enumerate(TASKS):
                seed = (root << 36) | (j << 4) | (i << 1) | int(args.split == "test")
                cfg = sample(task, args.split, seed)
                items.append((task, seed, cfg))
                print(json.dumps(dict(seed=seed, **cfg)), file=out)
    meta = dict(
        vars(args),
        root=root,
        files=before,
        manifest=digest(path / "manifest.jsonl"),
        bytes=size(),
        policy={name: before[name] for name in POLICY},
        observation="RGB uint8 only, named task (push maps to jepa)",
        python=platform.python_version(),
        mujoco=mj.__version__,
        numpy=np.__version__,
        replay=args.root is not None,
        rig="PiPER-derived dual 6R with custom jaws",
    )
    (path / "config.json").write_text(json.dumps(meta, indent=2))
    print(path, root, meta["policy"], flush=True)
    results = {t: [] for t in TASKS}
    with get_context("fork").Pool(args.j) as pool, (path / "results.jsonl").open("x") as out:
        for index, r in enumerate(pool.imap(trial, items, chunksize=2), 1):
            results[r["task"]].append(r)
            print(json.dumps(r, allow_nan=False), file=out)
            if index % 500 == 0:
                print(index, "/", len(items), round(time.monotonic() - start, 2), flush=True)
    assert all(digest(p) == digest(path / p) == v for p, v in before.items())
    summary = {}
    for t, rows in results.items():
        n = len(rows)
        assert n == args.n
        k = sum(r["ok"] for r in rows)
        errors = Counter(e for r in rows for e in r["errors"])
        stats = dict(successes=k, n=n, rate=k / n, lower=lower(k, n), errors=errors)
        summary[t] = stats
        print(t, stats, flush=True)
    (path / "summary.json").write_text(
        json.dumps(
            dict(
                tasks=summary,
                seconds=time.monotonic() - start,
                results=digest(path / "results.jsonl"),
            ),
            indent=2,
        )
    )
    if any(s["rate"] < 0.99 for s in summary.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
