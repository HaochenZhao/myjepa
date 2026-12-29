"""Five simultaneous external views, retimed to a common finish from real replay frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from math import atan, degrees
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import write_frames
from cameras import camera
from jointed.film import records
from scene import TASKS
from .camera import Painted, compile_native
from .sim import run

W, H = 2560, 704
PW, PH = 492, 488
FPS, MOTION = 25, 300
MINT = "#77edc3"
WHITE = "#f5f8fc"
GRAY = "#a2b2c4"
BG = "#101820"
TITLES = ["JEPA arrangement", "Cube face turn", "Marker insertion", "Earbuds + lid", "JEPA recovery"]


@lru_cache(None)
def font(px, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", px)
    except OSError:
        return ImageFont.load_default(size=px)


def smooth(v):
    x = min(1, max(0, v))
    return x * x * (3 - 2 * x)


def view(cfg, t):
    # Display camera only. The policy still uses the calibrated overhead and wrist RGBs.
    task = cfg["task"]
    up = [0, 0, 1]
    x, y = cfg["poses"][0][:2]
    a, b = cfg["goal"][:2]
    if task in ("jepa", "push"):
        near = smooth((t - 0.84) / 0.135)
        start = 1 - smooth((t - 0.15) / 0.10) if task == "push" else 0
        at = (a * near + x * start, b * near - 0.055 * (1 - near), 0.028)
        offset = (0, 0.32, 1.14)
        up = [0, 1, 0]
        width = 0.835 - 0.416 * near - 0.47 * start
    elif task == "cube":
        at = (x, y, 0.08)
        offset = (0.26, 0.65, 0.41)
        width = 0.24
    elif task == "marker":
        f = smooth((t - 0.34) / 0.34)
        at = ((1 - f) * (a + x) * 0.5 + f * a, (1 - f) * (b + y) * 0.5 + f * b, 0.105 - 0.034 * f)
        offset = (-0.21, 0.72, 0.50)
        width = max(0.38, abs(a - x) + 0.20) * (1 - f) + 0.25 * f
    else:
        f = smooth((t - 0.54) / 0.23)
        at = (f * a, f * b, 0.047)
        offset = (0.58, -0.06, 0.55)
        width = 0.345 - 0.17 * f
    eye = np.add(at, offset)
    angle = degrees(2 * atan(width * PH / (2 * PW * np.linalg.norm(offset))))
    return np.array(camera(eye, np.array(at), np.array(up), angle), dtype=np.float32)


def replay(cfg, expected):
    task = cfg["task"]
    scene = Painted(task)
    frames = []

    def capture(m, d, k):
        rows, _ = scene.create(d, True)
        frames.append((d.time, rows.copy()))

    result = run(cfg, frame=capture)
    actual = json.loads(json.dumps(dict(task=task, seed=cfg["seed"], **result)))
    if actual != expected or not actual["ok"]:
        raise RuntimeError(f"{task}: not a verified success; no substitution")
    print(task, len(frames), "frames verified", expected["time"], "s", flush=True)
    return cfg, frames, expected


def panel(episode, t, samples, threads):
    cfg, frames, r = episode
    stamp, rows = frames[round(t * (len(frames) - 1))]
    cam = view(cfg, t)
    pixels = np.empty((PH, PW, 3), np.uint8)
    compile_native().draw(
        rows.ctypes.data, len(rows), cam.ctypes.data, 1, PW, PH, samples, threads, pixels.ctypes.data
    )
    return Image.fromarray(pixels), stamp


def compose(episodes, t, pool, opts):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)

    def text(x, y, label, px, color=WHITE, bold=False, side="lm"):
        draw.text((x, y), label, font=font(px, bold), fill=color, anchor=side)

    text(26, 43, "myjepa", 42, MINT, True)
    text(231, 44, "Five tasks from RGB", 34, WHITE, True)
    text(
        W - 26,
        44,
        "CPU MuJoCo     /     RGB only     /     Synchronized playback",
        24,
        GRAY,
        False,
        "rm",
    )
    draw.line((26, 87, W - 26, 87), fill="#394654", width=2)
    jobs = [pool.submit(panel, e, t, opts.samples, opts.threads) for e in episodes]
    for i, job in enumerate(jobs):
        left = 26 + 504 * i
        right = left + PW
        frame, stamp = job.result()
        image.paste(frame, (left, 146))
        text(left + 4, 116, f"0{i + 1}", 21, MINT, True)
        text(left + 52, 116, TITLES[i], 26, WHITE, True)
        draw.rectangle((left, 634, right - 1, 638), fill="#38434d")
        if t > 0:
            draw.rectangle((left, 634, left + round(t * PW) - 1, 638), fill=MINT)
        r = episodes[i][2]
        if t == 1:
            draw.line([(left + 6, 669), (left + 14, 677), (left + 30, 659)], fill=MINT, width=4)
            text(left + 43, 668, "SUCCESS", 22, MINT, True)
        else:
            label = f"{(r['time'] - 0.1) * FPS / MOTION:.2f}× speed"
            if i == 4:
                watches = [k * 0.01 for name, k in r["shots"] if name.startswith("wrist")]
                for j, hit in enumerate(watches[:2]):
                    if hit - 0.13 <= stamp < hit + 1.25:
                        label = f"Push {j + 1}  /  replan"
            text(left + 4, 668, label, 22, MINT if label.startswith("Push") else GRAY, True)
        text(
            right - 5,
            668,
            f"{min(r['time'], stamp):.2f} / {r['time']:.2f} s" if t != 1 else f"{r['time']:.2f} s",
            21,
            GRAY,
            False,
            "rm",
        )
    return image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4, help="threads per view")
    ap.add_argument("--preview", action="store_true")
    opts = ap.parse_args()
    if min(opts.threads, opts.samples) < 1:
        ap.error("positive samples and threads required")
    episodes = []
    for i, cfg, r in records(opts.run):
        if i == opts.index:
            episodes.append(replay(cfg, r))
        if len(episodes) == 5:
            break
    if tuple(e[0]["task"] for e in episodes) != tuple(TASKS):
        ap.error("missing trials")
    out = opts.run / f"five-tasks-{opts.index}"
    with ThreadPoolExecutor(5) as pool:
        if opts.preview:
            strip = Image.new("RGB", (1440, 396 * 3))
            for i, t in enumerate((0.08, 0.50, 1.0)):
                strip.paste(compose(episodes, t, pool, opts).resize((1440, 396)), (0, i * 396))
            strip.save(out.with_suffix(".preview.jpg"), quality=94)
            return
        tmp = out.with_suffix(".partial.mp4")
        writer = write_frames(
            str(tmp),
            (W, H),
            fps=FPS,
            macro_block_size=1,
            codec="libx264",
            quality=None,
            output_params=[
                "-preset",
                "medium",
                "-threads",
                "6",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
                "-map_metadata",
                "-1",
            ],
        )
        writer.send(None)
        try:
            for n in range(MOTION + 1):
                frame = compose(episodes, n / MOTION, pool, opts)
                if n in (MOTION // 2, MOTION):
                    frame.save(out.with_suffix(".jpg" if n == MOTION else ".mid.jpg"), quality=95)
                buf = frame.tobytes()
                for _ in range(12 if n == 0 else 39 if n == MOTION else 1):
                    writer.send(buf)
        finally:
            writer.close()
        tmp.replace(out.with_suffix(".mp4"))
        print(out.with_suffix(".mp4"), flush=True)


if __name__ == "__main__":
    main()
