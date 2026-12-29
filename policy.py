"""Pose feedback -> two XYZ/yaw/jaw servo commands at 100 Hz."""

from math import pi, sin, cos, dist, ceil


def offset(p, x=0, y=0):
    a, b, t = p
    return a + x * cos(t) - y * sin(t), b + x * sin(t) + y * cos(t), t


def play(task, goal, home, see):
    # Commands are (x,y,z,yaw,half-gap). Object observations never include a seed.
    u = list(home)

    def move(i, p, z, g, n=0, unwind=False):
        x, y, t = p
        a, b, h, r, w = u[i]
        angle = t if unwind else r + (t - r + pi) % (2 * pi) - pi
        v = (x, y, z, angle, g)
        n = max(n, 10, ceil(175 * dist((a, b, h), v[:3])), ceil(28 * abs(v[3] - r)))
        start = u[i]
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * cos(pi * k / n)
            u[i] = tuple(c + f * (d - c) for c, d in zip(start, v))
            yield tuple(u)
        for _ in range(6):
            yield tuple(u)

    def park(i):
        x, y, z, t, g = home[i]
        yield from move(i, (x, y, t), z, g, unwind=True)

    if task == "cube":
        # Hold the lower layers while the other jaw pair torques the free face.
        p = see(0)
        yield from move(0, p, 0.16, 0.04)
        yield from move(0, p, 0.02, 0.039, 36)
        yield from move(0, p, 0.02, 0.025)
        yield from move(0, p, 0.11, 0.025, 35)
        q = see(0)
        yield from move(1, q, 0.205, 0.039)
        yield from move(1, q, 0.14, 0.039, 28)
        yield from move(1, q, 0.14, 0.026)
        turn = (*q[:2], q[2] + pi / 2)
        yield from move(1, turn, 0.14, 0.026, 70)
        yield from move(1, turn, 0.14, 0.04)
        yield from move(1, turn, 0.205, 0.04)
        yield from park(1)
        yield from move(0, p, 0.0206, 0.025, 40)
        yield from move(0, p, 0.0206, 0.04)
        yield from move(0, p, 0.17, 0.04)
        yield from park(0)
        return

    # object, grasp offset, slot offset, pad height, half-width, open gap
    if task == "marker":
        jobs = [(0, 0, 0, 0, 0.088, 0.009, 0.019)]
    elif task == "buds":
        jobs = [(i, 0, 0, (2 * i - 1) * 0.016, 0.033, 0.009, 0.014) for i in range(2)]
    else:
        jobs = [
            (i, 0.014 if not i else -0.014, y, (i - 1.5) * 0.079, 0.011, 0.007, 0.012)
            for i, y in enumerate((0, -0.0115, -0.0115, 0.004))
        ]
    for j, dx, dy, slot, z, w, g in jobs:
        i = j % 2
        for _ in range(5):
            p = offset(see(j), dx, dy)
            yield from move(i, p, 0.19, g)
            yield from move(i, p, z + 0.029, g, 35)
            # Re-plan after motion, independent of which object was disturbed.
            live = offset(see(j), dx, dy)
            if dist(p[:2], live[:2]) < 0.001 and cos(p[2] - live[2]) > 0.99999:
                break
            yield from move(i, p, 0.17, g)
        yield from move(i, p, z, g, 18)
        yield from move(i, p, z, w - 0.003)
        yield from move(i, p, 0.195, w - 0.003, 48)
        q = offset(goal, slot + dx, dy)
        yield from move(i, q, 0.195, w - 0.003, 64)
        # Measure transport slip before crossing the rim or touching the table.
        yield from move(i, q, z + 0.064, w - 0.003, 40)
        a, b, r = offset(see(j), dx, dy)
        x, y, t = q
        q = (2 * x - a, 2 * y - b, 2 * t - r)
        yield from move(i, q, z + 0.0006, w - 0.003, 36)
        yield from move(i, q, z + 0.0006, g)
        yield from move(i, q, 0.19, g, 44)
        yield from park(i)
    if task == "buds":
        p = offset(goal, 0, 0.06)
        q = offset(goal, 0, -0.006)
        yield from move(1, p, 0.16, 0.006)
        yield from move(1, p, 0.072, 0.006)
        yield from move(1, q, 0.072, 0.006, 44)
        yield from move(1, q, 0.17, 0.006)
        yield from park(1)
