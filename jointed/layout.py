"""Declared workcell distribution and unmodified Cartesian stress distribution."""

from scene import sample as original


def sample(task, split, seed, stress=False):
    # A partially packed tray can leave no legal fourth position. Retry layout
    # generation only, never a simulated trajectory. Record the exact restart.
    for attempt in range(32):
        try:
            c = original(task, split, seed + (attempt << 164))
            break
        except RuntimeError as e:
            if str(e) != "layout sampler exhausted":
                raise
    else:
        raise RuntimeError("no legal initial layout")
    c["layout_attempt"] = attempt
    if stress:
        return c
    if task in ("push", "jepa"):
        # Full-width staging tray, separated from the destination rail. Keep
        # the J row away from the base by the maximum double-push distance.
        from math import hypot, cos, sin
        import numpy as np

        rng = np.random.default_rng([seed, 17])

        def offset(r):
            return r * (rng.uniform(-0.68, 0.68) if split == "train" else 2 * rng.beta(0.65, 0.65) - 1)

        gx, gy, t = offset(0.036), 0.024 + offset(0.014), offset(0.24)
        c["goal"] = [gx, gy, t]
        targets = [(gx + i * 0.079 * cos(t), gy + i * 0.079 * sin(t)) for i in (-1.5, -0.5, 0.5, 1.5)]
        for retry in range(50):
            tray = []
            for j in range(4):
                for _ in range(128):
                    x = rng.uniform(-0.30, 0.30) if split == "train" else offset(0.348)
                    y = -0.086 + offset(0.023) if j == 0 else -0.124 + offset(0.056)
                    if any(hypot(x - a, y - b) < 0.082 for a, b in targets):
                        continue
                    if all(
                        hypot(x - a, y - b) > (0.17 if k == 0 else 0.089) for k, (a, b) in enumerate(tray)
                    ):
                        tray.append((x, y))
                        break
                else:
                    break
            if len(tray) == 4:
                break
        else:
            raise RuntimeError("staging exhausted")
        c["tray_attempt"] = retry
        for p, xy in zip(c["poses"], tray):
            p[:2] = xy
    elif task == "cube":
        p = c["poses"][0]
        p[0] *= 0.33
        p[1] = -0.037 + p[1] * 0.5
        c["goal"] = [p[0], p[1], p[3]]
    else:
        c["goal"] = [c["goal"][0] * 0.66, 0.039 + (c["goal"][1] - 0.135) * 0.52, c["goal"][2]]
        for p in c["poses"]:
            p[0] *= 0.85
            p[1] = -0.102 + 0.8 * (p[1] + 0.108)
    return c
