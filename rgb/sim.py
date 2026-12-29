"""The only bridge across the environment / image policy boundary."""

from hashlib import sha256
from struct import Struct
from jointed.sim import run as physics
from .camera import Camera
from .policy import play


def run(cfg, frame=None, record=None, policy=play, sensor=Camera):
    camera = sensor(cfg["task"], cfg["sensor"])
    waiting = None
    pixels = None
    shots = []
    digest = sha256()
    pack = Struct("<10d").pack

    def observe(m, d, k):
        nonlocal pixels
        if waiting is not None and pixels is None:
            pixels = camera(d, waiting)
            assert pixels.dtype.name == "uint8" and pixels.shape[-1] == 3 and pixels.flags.owndata
            shots.append((waiting, k))
            if record:
                record(waiting, k, pixels.copy())
        if frame:
            frame(m, d, k)

    def drive(task, _unused_goal, home, _unused_pose_reader):
        # The policy never gets the simulator, callback, goal or disturbance label.
        nonlocal waiting, pixels
        commands = policy("jepa" if task == "push" else task)
        last = home
        item = next(commands)
        while True:
            image = None
            if isinstance(item, str):
                waiting = item
                while pixels is None:
                    yield last
                image = pixels
                waiting = pixels = None
            else:
                digest.update(pack(*item[0], *item[1]))
                last = item
                yield last
            try:
                item = commands.send(image)
            except StopIteration:
                return

    result = physics(cfg, policy=drive, frame=observe)
    result["shots"] = shots
    result["actions"] = digest.hexdigest()
    return result
