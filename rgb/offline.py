"""Replay RGB -> task commands without importing MuJoCo, physics or the renderer."""

import json
from pathlib import Path
import sys
from hashlib import sha256
from struct import Struct
import numpy as np
from PIL import Image
from .policy import play


def reproduce(task, images):
    digest = sha256()
    pack = Struct("<10d").pack
    controller = play(task)
    send = None
    while True:
        try:
            item = controller.send(send)
        except StopIteration:
            break
        if isinstance(item, str):
            name, send = next(images)
            if item != name:
                raise ValueError("camera mismatch")
        else:
            send = None
            digest.update(pack(*item[0], *item[1]))
    if next(images, None) is not None:
        raise ValueError("unused frames")
    return digest.hexdigest()


def verify(path):
    meta = json.loads((path / "index.json").read_text())
    frames = ((c, np.array(Image.open(path / f))) for c, f in meta["images"])
    if reproduce(meta["task"], frames) != meta["actions"]:
        raise ValueError("command mismatch")
    print(path, "matched", len(meta["images"]), "PNG inputs", meta["actions"])


if __name__ == "__main__":
    for path in sys.argv[1:]:
        verify(Path(path))
    assert "mujoco" not in sys.modules
