"""Pose feedback -> two XYZ/yaw/jaw servo commands at 100 Hz."""

from math import pi, sin, cos, dist, ceil, atan2
from .model import BASE_X, BASE_Y


def offset(p, x=0, y=0):
    a, b, t = p
    return a + x * cos(t) - y * sin(t), b + x * sin(t) + y * cos(t), t


def play(task, goal, home, see):
    u = list(home)

    def move(i, p, z, g, n=0):
        x, y, t = p
        a, b, h, r, _ = u[i]
        v = (x, y, z, t, g)
        n = max(n, 10, ceil(205 * dist((a, b, h), v[:3])), ceil(38 * abs(v[3] - r)))
        start = u[i]
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * cos(pi * k / n)
            u[i] = tuple(c + f * (d - c) for c, d in zip(start, v))
            yield tuple(u)
        for _ in range(5):
            yield tuple(u)

    def park(i):
        x, y, z, t, g = home[i]
        yield from move(i, (x, y, t), z, g)

    if task == "cube":
        # Hold the lower layers while the other jaw pair torques the free face.
        x, y, t = see(0)
        p = x, y, (t + pi / 4) % (pi / 2) - 3 * pi / 4
        yield from move(0, p, 0.16, 0.034)
        yield from move(0, p, 0.02, 0.034, 36)
        yield from move(0, p, 0.02, 0.025)
        yield from move(0, p, 0.11, 0.025, 35)
        x, y, t = see(0)
        q = x, y, t % (pi / 2) - pi / 2
        yield from move(1, q, 0.205, 0.034)
        yield from move(1, q, 0.14, 0.034, 28)
        yield from move(1, q, 0.14, 0.026)
        turn = (*q[:2], q[2] + pi / 2)
        yield from move(1, turn, 0.14, 0.026, 70)
        yield from move(1, turn, 0.14, 0.034)
        yield from move(1, turn, 0.205, 0.034)
        yield from park(1)
        yield from move(0, p, 0.0206, 0.025, 40)
        yield from move(0, p, 0.0206, 0.034)
        yield from move(0, p, 0.17, 0.034)
        yield from park(0)
        return

    # id, grasp XY, slot X, height, half-width, opening
    if task == "marker":
        jobs = [(0, 0, 0, 0, 0.088, 0.009, 0.019)]
    elif task == "buds":
        jobs = [(i, 0, 0, (2 * i - 1) * 0.016, 0.033, 0.009, 0.014) for i in range(2)]
    else:
        jobs = [
            (i, 0.014 if not i else -0.014, y, (i - 1.5) * 0.079, 0.011, 0.007, 0.012)
            for i, y in enumerate((0, -0.0115, -0.016, 0.004))
        ]
    arms = [j % 2 for j in range(len(jobs))]
    if len(jobs) == 4:
        order = sorted(range(4), key=lambda j: see(j)[0])
        for k, j in enumerate(order):
            arms[j] = int(k >= 2)
    for j, dx, dy, slot, z, w, g in jobs:
        i = arms[j]

        def az(a):
            return atan2((2 * i - 1) * BASE_X - a[0], a[1] - BASE_Y)

        for _ in range(5):
            p = offset(see(j), dx, dy)
            q = offset(goal, slot + dx, dy)
            # Equivalent jaw rotations: select a continuous wrist branch for the carry.
            _, a, b = min(
                (max(abs(az(p) - a), abs(az(q) - b)) + 0.06 * abs(b - a), a, b)
                for k in range(-2, 3)
                for turns in range(-2, 3)
                if (k - turns) % 2 == 0
                for a, b in [(p[2] + k * pi, q[2] + turns * pi)]
            )
            p = (*p[:2], a)
            q = (*q[:2], b)
            yield from move(i, p, 0.19, g)
            yield from move(i, p, z + 0.029, g, 35)
            # Re-plan after motion, independent of which object was disturbed.
            live = offset(see(j), dx, dy)
            if dist(p[:2], live[:2]) < 0.001 and abs(cos(p[2] - live[2])) > 0.99999:
                break
            yield from move(i, p, 0.17, g)
        yield from move(i, p, z, g, 18)
        yield from move(i, p, z, w - 0.003)
        lift = 0.114 if len(jobs) == 4 else 0.195
        yield from move(i, p, lift, w - 0.003, 48)
        # Limit yaw speed of the tall, top-grasped marker to ~1.5 rad/s.
        duration = max(140, ceil(105 * abs(b - a))) if task == "marker" else 64
        yield from move(i, q, lift, w - 0.003, duration)
        # Measure transport slip before crossing the rim or touching the table.
        yield from move(i, q, z + 0.064, w - 0.003, 40)
        a, b, r = offset(see(j), dx, dy)
        x, y, t = q
        q = (2 * x - a, 2 * y - b, t + (goal[2] - r + pi) % (2 * pi) - pi)
        yield from move(i, q, z + 0.0006, w - 0.003, 36)
        yield from move(i, q, z + 0.0006, g, 22 if task == "marker" else 10)
        yield from move(i, q, lift, g, 44)
        yield from park(i)
    if task == "buds":
        p = offset(goal, 0, 0.06)
        q = offset(goal, 0, -0.006)
        yield from move(1, p, 0.16, 0.006)
        yield from move(1, p, 0.072, 0.006)
        yield from move(1, q, 0.072, 0.006, 44)
        yield from move(1, q, 0.17, 0.006)
        yield from park(1)
