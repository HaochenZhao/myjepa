"""CPU MuJoCo rollout and independent trajectory checks."""

from math import atan2, cos, sin, pi, acos, dist
from functools import lru_cache
import numpy as np
import mujoco as mj
from scene import SUB
from .model import build, home as rest, ik
from .policy import play


@lru_cache(None)
def template(task):
    m, n = build(task)
    return m, n, m.body_mass.copy(), m.body_inertia.copy()


def reset(cfg):
    task = cfg["task"]
    m, n, mass, inertia = template(task)
    ids = [m.body(f"p{i}").id for i in range(n)]
    scaled = ids + ([m.body("face").id] if task == "cube" else [])
    m.body_mass[scaled] = mass[scaled] * cfg["scale"]
    m.body_inertia[scaled] = inertia[scaled] * cfg["scale"]
    m.geom_friction[m.geom_priority == 2, 0] = cfg["grip"]
    x, y, t = cfg["goal"]
    target = m.body("target")
    target.pos[:] = (x, y, 0)
    target.quat[:] = (cos(t / 2), 0, 0, sin(t / 2))
    d = mj.MjData(m)
    mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    for i, c in enumerate(rest(task)):
        d.qpos[8 * i : 8 * i + 8] = d.ctrl[8 * i : 8 * i + 8] = ik(i, c, i == 0 and task == "cube")
    for i, (x, y, z, t) in enumerate(cfg["poses"]):
        d.qpos[16 + 7 * i : 23 + 7 * i] = (x, y, z, cos(t / 2), 0, 0, sin(t / 2))
    if task == "buds":
        d.qpos[-1] = cfg["lid"]
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=50)
    return m, d, ids


def run(cfg, policy=play, frame=None):
    task = cfg["task"]
    cube = task == "cube"
    buds = task == "buds"
    m, d, ids = reset(cfg)

    def pose(i):
        idx = ids[i]
        return float(d.xpos[idx, 0]), float(d.xpos[idx, 1]), atan2(d.xmat[idx, 3], d.xmat[idx, 0])

    noise = np.random.default_rng(cfg["sensor"])

    def see(i):
        x, y, t = pose(i)
        a, b, r = noise.uniform(-1, 1, 3)
        return x + 0.0001 * a, y + 0.0001 * b, t + 0.00025 * r

    home = rest(task)
    tcp = [d.body(f"w{i}").xpos for i in range(2)]
    last = d.ctrl.copy()
    # Joint velocity feed-forward through the position servo reference.
    lead = -m.actuator_biasprm[:, 2] / m.actuator_gainprm[:, 0]
    lead[[6, 7, 14, 15]] = 0
    peak = 0.0
    violation = 0.0
    moving = np.array([*range(6), *range(8, 14)])
    bounds = m.jnt_range[moving]
    limit_low, limit_high = bounds.T
    goal = tuple(cfg["goal"])
    gx, gy, theta = goal
    # Scoring uses full pose, independent of the policy's 2D observation.
    targets = []
    for i in range(len(ids)):
        spacing = {4: 0.079, 2: 0.016 * 2, 1: 0}[len(ids)]
        s = (i - (len(ids) - 1) / 2) * spacing
        targets.append((gx + s * cos(theta), gy + s * sin(theta), cfg["poses"][i][2]))
    pads = [[m.body(f"f{i}{j}").id for j in range(2)] for i in range(2)]
    fids = set(pads[0] + pads[1])
    hands = [set(pads[i] + [m.body(f"w{i}").id]) for i in range(2)]
    robot = hands[0] | hands[1] | {m.body(f"arm{i}_{j}").id for i in range(2) for j in range(1, 7)}
    bases = {m.body(f"base{i}").id for i in range(2)}
    face = m.body("face").id if cube else None
    lid = m.body("lid").id if buds else None
    checks = set()
    lifts = set()
    turn = 0.0
    hits = []
    excursions = []
    countdown = 0
    ready = True
    active_arm = 0
    pushes = cfg["pushes"]
    worst = [0.0, 0.0, 0.0, 0.0]
    errors = set()

    def inspect():
        nonlocal turn
        contacts = set()
        for a, b in m.geom_bodyid[d.contact.geom]:
            if a in robot:
                contacts.add((a, b))
            if b in robot:
                contacts.add((b, a))
        if any(b in robot or b in bases or b == 0 for a, b in contacts):
            errors.add("arm collision")
            for a, b in contacts:
                if b in robot or b in bases or b == 0:
                    errors.add(f"{m.body(a).name}:{m.body(b).name}")

        def held(i, b):
            return all((f, b) in contacts for f in pads[i])

        for j, idx in enumerate(ids):
            if d.xpos[idx, 2] > targets[j][2] + 0.05:
                for i in range(2):
                    if held(i, idx):
                        lifts.add(j)
                        checks.add(i)
                if cube and held(0, idx) and held(1, face):
                    turn = max(turn, float(d.qpos[-1]))
        if buds and any(a in fids and b == lid for a, b in contacts):
            checks.add("lid")

    def grade():
        for i, idx in enumerate(ids):
            r = d.xmat[idx]
            angle = acos(
                np.clip(
                    ((r[0] + r[4]) * cos(theta) + (r[3] - r[1]) * sin(theta) + r[8] - 1) * 0.5,
                    -1,
                    1,
                )
            )
            error = dist(targets[i], d.xpos[idx])
            worst[0] = max(worst[0], error)
            worst[1] = max(worst[1], angle)
            if error > {"marker": 0.002, "buds": 0.002, "cube": 0.008}.get(task, 0.006):
                errors.add("position")
            if angle > (5 if task == "cube" else 4) * pi / 180:
                errors.add("orientation")
        worst[2] = max(worst[2], float(np.max(abs(d.qvel[16:]))))
        if worst[2] > 0.08:
            errors.add("moving")
        if min(tcp[0][2], tcp[1][2]) < 0.15:
            errors.add("not withdrawn")
        if cube or buds:
            err = abs(float(d.qpos[-1]) - (pi / 2 if cube else 0))
            worst[3] = max(worst[3], err)
            if err > 0.055:
                errors.add("hinge")

    # Vectorized check for brief forbidden contacts even between 100 Hz samples.
    forbidden = np.zeros((m.ngeom, m.ngeom), dtype=bool)
    arm_geoms = np.isin(m.geom_bodyid, list(robot))
    forbidden[:] = arm_geoms[:, None] & np.isin(m.geom_bodyid, list(robot | bases | {0}))[None, :]
    forbidden |= forbidden.T.copy()

    def bounded():
        # Re-time commands to bound reference joint rates; never skip a waypoint.
        for command in policy(task, goal, home, see):
            try:
                q = np.array([ik(i, c, cube and i == 0) for i, c in enumerate(command)]).ravel()
            except ValueError as e:
                errors.add(str(e))
                return
            difference = q - last
            count = int(np.ceil(max(abs(difference.reshape(2, 8)[:, :6]).max() / 0.045, 1)))
            if count > 1:
                start = last.copy()
                for j in range(1, count):
                    yield start + difference * (j / count)
            yield q

    for k, requested in enumerate(bounded()):
        if k >= 3200:
            errors.add("timeout")
            break
        if requested.shape != (16,) or not np.isfinite(requested).all():
            errors.add("invalid command")
            break
        if errors:
            break
        if pushes:
            p = d.xpos[ids[0]]
            if tcp[active_arm][2] > 0.12 and not countdown:
                ready = True
            if ready and len(hits) < len(pushes):
                height, a, acc = pushes[len(hits)]
                arm = min((0, 1), key=lambda j: dist(p[:2], tcp[j][:2]))
                if tcp[arm][2] < height and dist(p[:2], tcp[arm][:2]) < 0.028:
                    active_arm = arm
                    start = p.copy()
                    excursions.append(0.0)
                    d.xfrc_applied[ids[0], :2] = m.body_mass[ids[0]] * acc * np.array([sin(a), -cos(a)])
                    ready = False
                    countdown = 4
        # Only bounded joint motor references enter MuJoCo. No state writes.
        delta = (requested - last) / SUB
        d.ctrl[:] = last + lead * delta / m.opt.timestep
        for _ in range(SUB):
            d.ctrl[:] += delta
            mj.mj_step(m, d)
            # ncon can be zero in free flight.
            if d.ncon:
                pairs = d.contact.geom
                if forbidden[pairs[:, 0], pairs[:, 1]].any() or (
                    buds and "lid" not in checks and m.body_geomadr[lid] in pairs
                ):
                    inspect()
        last[:] = requested
        v = d.qpos[moving]
        violation = max(violation, float(max(np.max(v - limit_high), np.max(limit_low - v))))
        peak = max(peak, float(np.max(abs(d.qvel[moving]))))
        if violation > 1e-3:
            errors.add("joint limit")
        if pushes and excursions and not ready:
            excursions[-1] = max(excursions[-1], dist(start[:2], p[:2]))
        if countdown:
            countdown -= 1
            if countdown == 0:
                d.xfrc_applied[ids[0]] = 0
                hits.append(dist(start[:2], p[:2]))
        inspect()
        if frame and k % 4 == 0:
            frame(m, d, k)
    d.ctrl[:] = last
    for k in range(40):
        mj.mj_step(m, d, nstep=SUB)
        if k >= 20:
            grade()
            inspect()
        if frame and k % 4 == 0:
            frame(m, d, -1)
    if not all(np.isfinite(worst)):
        errors.add("nonfinite")
    if len(lifts) != len(ids):
        errors.add("no lift")
    if len(ids) > 1 and not {0, 1} <= checks:
        errors.add("one hand")
    if cube and turn < 1.48:
        errors.add("no bimanual turn")
    if buds and "lid" not in checks:
        errors.add("no lid contact")
    if task == "push" and (len(hits) != 2 or any(h < 0.006 for h in hits) or min(excursions) < 0.015):
        errors.add("missed push")
    if not np.isfinite(d.qpos).all() or d.warning.number.any():
        errors.add("physics")
    return dict(
        ok=not errors,
        peak=peak,
        limit=violation,
        arms=sorted(i for i in checks if isinstance(i, int)),
        errors=sorted(errors),
        worst=worst,
        time=round(d.time, 3),
        hits=hits,
        excursions=excursions,
        lifted=sorted(lifts),
        turn=turn,
        final=[pose(i) for i in range(len(ids))],
    )
