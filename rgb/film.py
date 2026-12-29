"""Export exactly the pixels that drove a recorded rollout and optional synchronized video."""

import argparse
import json
from pathlib import Path
from imageio_ffmpeg import write_frames
from PIL import Image, ImageDraw, ImageFont
from cameras import Renderer
from jointed.film import records
from scene import TASKS
from .camera import Painted
from .sim import run
from .offline import verify


def export(path, idx, cfg, expected, video, threads):
    task = cfg["task"]
    folder = path / "inputs" / f"{task}-{idx}"
    folder.mkdir(parents=True, exist_ok=True)
    title = ImageFont.load_default(size=18)
    images = []
    shots = {}
    if video:
        render = Renderer(task, 1, 4, threads, True)
        render.studio = Painted(task)
        tmp = folder / "preview.partial.mp4"
        writer = write_frames(
            str(tmp),
            (1440, 540),
            fps=25,
            macro_block_size=1,
            codec="libx264",
            quality=8,
            output_params=["-threads", "2", "-movflags", "+faststart"],
        )
        writer.send(None)

    def record(name, k, array):
        im = Image.fromarray(array)
        file = f"{len(images):02d}-{name}.png"
        im.save(folder / file, compress_level=2)
        images.append((name, file))
        shots["top" if name == "top" else "wrist"] = (im, name, k)

    def capture(m, d, k):
        frame = Image.new("RGB", (1440, 540), "#17212b")
        frame.paste(Image.fromarray(render.render(d)), (0, 0))
        pen = ImageDraw.Draw(frame)
        for key, y, w, h in [("top", 0, 480, 270), ("wrist", 270, 360, 270)]:
            if key not in shots:
                continue
            im, name, step = shots[key]
            frame.paste(im.resize((w, h)), (960 + (480 - w) // 2, y))
            pen.rectangle((960, y, 1440, y + 26), fill="#17212b")
            pen.text(
                (972, y + 2), f"Last RGB: {name}    t = {step * 0.01:.2f} s", fill="white", font=title
            )
        writer.send(frame.tobytes())

    try:
        result = run(cfg, record=record, frame=capture if video else None)
    finally:
        if video:
            writer.close()
    if json.loads(json.dumps(dict(task=task, seed=cfg["seed"], **result))) != expected:
        raise RuntimeError("frozen rollout mismatch")
    (folder / "index.json").write_text(
        json.dumps(
            dict(task="jepa" if task == "push" else task, images=images, actions=expected["actions"]),
            indent=2,
        )
    )
    verify(folder)
    if video:
        tmp.replace(folder / "preview.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--video", action="store_true")
    p.add_argument("--threads", type=int, default=10)
    a = p.parse_args()
    if "rgb/policy.py" not in json.loads((a.path / "config.json").read_text())["files"]:
        p.error("RGB run required")
    count = 0
    for i, cfg, r in records(a.path):
        if i > a.index:
            break
        if i == a.index and (not a.task or cfg["task"] == a.task):
            export(a.path, i, cfg, r, a.video, a.threads)
            count += 1
    if not count:
        p.error("trial missing")
