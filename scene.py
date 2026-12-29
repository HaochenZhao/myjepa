"""Procedural collision geometry, SI units. All movable pieces are passive."""

from math import cos, sin, pi
import mujoco as mj
import numpy as np

TASKS = ("jepa", "cube", "marker", "buds", "push")
DT = 0.002
SUB = 5
HOME = np.array([[-0.445, -0.34, 0.25, 0.0, 0.04, 0.04], [0.445, -0.34, 0.25, 0.0, 0.04, 0.04]])
COLORS = ("0.9 .29 .16", ".05 .56 .78", ".94 .66 .05", ".12 .64 .42")


def fmt(seq):
    return " ".join(map(str, seq))


def rot(t):
    return np.array([[cos(t), -sin(t)], [sin(t), cos(t)]])


def box(pos, half, color, mass=0.01, extra=""):
    return f'<geom type="box" pos="{fmt(pos)}" size="{fmt(half)}" rgba="{color} 1" mass="{mass}" {extra}/>'


def hand(i, fork=False):
    # Lower cube fork enters from the side, all other grippers from above.
    s = f'<body name="w{i}" gravcomp="1"><inertial mass=".24" pos="0 0 0" diaginertia=".001 .001 .001"/>'
    a = ""
    for j, axis in enumerate(("1 0 0", "0 1 0", "0 0 1", "0 0 1")):
        kind = "hinge" if j == 3 else "slide"
        s += f'<joint name="h{i}{j}" type="{kind}" axis="{axis}"/>'
        gain = (
            'kp="16" kv=".25" forcerange="-2 2"'
            if j == 3
            else 'kp="6000" kv="80" forcerange="-90 90"'
        )
        a += f'<position joint="h{i}{j}" {gain}/>'
    steel = (".22 .44 .63", ".62 .34 .63")[i]
    bridge = (
        ((0, -0.074, 0), (0.055, 0.005, 0.006)) if fork else ((0, 0, 0.073), (0.055, 0.006, 0.006))
    )
    s += box(*bridge, steel, 0.0)
    for j, side in enumerate((-1, 1)):
        name = f"f{i}{j}"
        s += f'<body name="{name}" gravcomp="1"><joint name="{name}" type="slide" axis="{side} 0 0" range=".002 .05"/>'
        post = (
            ((0.004 * side, -0.037, 0), (0.002, 0.034, 0.005))
            if fork
            else ((0.004 * side, 0, 0.037), (0.002, 0.004, 0.032))
        )
        s += box(*post, steel, 0.0)
        s += (
            box(
                (0.003 * side, 0, 0),
                (0.003, 0.005, 0.007),
                (".11 .19 .32", ".36 .16 .44")[i],
                0.02,
                'priority="2" condim="6" friction="1.45 .003 .0004"',
            )
            + "</body>"
        )
        a += f'<position joint="{name}" kp="1300" kv="9" forcerange="-10 10"/>'
    return s + "</body>", a


def letters(k):
    # Composite glyphs in mm: (center x,y, half extents x,y).
    strokes = [
        [(14, 0, 7, 30), (-4, -23, 11, 7), (-16, -14, 5, 9), (-4, 24, 11, 6)],
        [(-14, 0, 7, 30), (7, 24, 14, 6), (7, -24, 14, 6), (4, 0, 11, 5)],
        [(-14, 0, 7, 30), (7, 24, 14, 6), (7, 0, 14, 5), (15, 11.5, 6, 6.5)],
        [(-14, 0, 7, 30), (14, 0, 7, 30), (0, 24, 7, 6), (0, -12, 7, 5)],
    ][k]
    return "".join(
        box((x / 1000, y / 1000, 0), (w / 1000, h / 1000, 0.011), COLORS[k], w * h * 4e-5)
        for x, y, w, h in strokes
    )


def fixture(task):
    # Open sockets with real walls. z=0 is the work surface and socket floor.
    if task == "marker":
        r, t, h = 0.011, 0.005, 0.027
        return "".join(
            box((s * (r + t), 0, h), (t, r + 2 * t, h), ".22 .42 .49")
            + box((0, s * (r + t), h), (r, t, h), ".22 .42 .49")
            for s in [-1, 1]
        )
    if task != "buds":
        return ""
    c = ".32 .49 .7"
    s = box((0, 0, 0.012), (0.009, 0.008, 0.012), c)
    for sign in [-1, 1]:
        s += box((sign * 0.027, 0, 0.012), (0.004, 0.008, 0.012), c)
        s += box((0, sign * 0.013, 0.012), (0.031, 0.005, 0.012), c)
        s += box((sign * 0.029, 0.015, 0.035), (0.002, 0.003, 0.0085), c)
    s += '<body name="lid" pos="0 .018 .046"><joint name="lid" type="hinge" axis="-1 0 0" range="0 2.05" damping=".00018" solreflimit=".004 1"/>'
    return (
        s
        + box(
            (0, -0.018, 0), (0.031, 0.018, 0.002), ".5 .72 .92", 0.018, 'friction=".24 .001 .0001"'
        )
        + "</body>"
    )


def build(task):
    hands, drives = zip(hand(0, task == "cube"), hand(1))
    body = (
        '<geom name="table" type="plane" size=".52 .42 .02" rgba=".86 .88 .9 1" friction=".45 .001 .0001"/>'
        + "".join(hands)
    )
    if task in ("jepa", "push"):
        pieces = [letters(i) for i in range(4)]
    elif task == "cube":
        pieces = [
            box((0, 0, 0), (0.03, 0.03, 0.02), COLORS[1], 0.075)
            + '<body name="face" pos="0 0 .03"><joint name="face" type="hinge" axis="0 0 1" damping=".0008" frictionloss=".001"/>'
            + box((0, 0, 0), (0.03, 0.03, 0.01), COLORS[0], 0.035)
            + "</body>"
        ]
    elif task == "marker":
        pieces = [
            box((0, 0, 0), (0.009, 0.009, 0.06), ".92 .94 .97", 0.027)
            + '<geom type="cylinder" size=".0085 .012" pos="0 0 .072" mass=".004" rgba=".08 .26 .73 1"/>'
        ]
    elif task == "buds":
        pieces = [
            box((0, 0, 0), (0.005, 0.006, 0.012), ".85 .9 .94", 0.007)
            + box((0, 0, 0.021), (0.009, 0.009, 0.009), ".96 .97 .99", 0.011)
            + box((0, sign * 0.0095, 0.021), (0.005, 0.0005, 0.004), ".17 .22 .29", 0.0002)
            for sign in [-1, 1]
        ]
    else:
        raise ValueError(task)
    for i, piece in enumerate(pieces):
        body += f'<body name="p{i}"><freejoint/>{piece}</body>'
    body += '<body name="target">' + fixture(task) + "</body>"
    xml = f"""<mujoco><compiler angle="radian"/><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="50" solver="Newton" iterations="15" tolerance="1e-9"/>
    <default><geom solref=".004 1" solimp=".95 .99 .001" friction=".5 .001 .0001"/></default>
    <worldbody>{body}</worldbody><actuator>{"".join(drives)}</actuator></mujoco>"""
    return mj.MjModel.from_xml_string(xml), len(pieces)


def sample(task, split, seed):
    assert split in ("train", "test")
    rng = np.random.default_rng(seed)
    test = split == "test"

    def draw(radius):
        return radius * (2 * rng.beta(0.65, 0.65) - 1 if test else rng.uniform(-1, 1) * 0.68)

    def angle():
        return rng.choice([-1, 1]) * rng.uniform(1.6, pi) if test else rng.uniform(-1.5, 1.5)

    goal = [draw(0.09), 0.135 + draw(0.056), draw(0.34)]
    if task in ("jepa", "push"):
        poses = []
        # Sample arbitrary order/layout, reserving a corridor for a double push.
        for _ in range(500):
            x = draw(0.348) if test else rng.uniform(-0.30, 0.30)
            y = -0.145 + draw(0.074)
            if all(
                np.hypot(x - a, y - b) > (0.155 if j == 0 else 0.094)
                for j, (a, b, _, _) in enumerate(poses)
            ):
                poses.append([x, y, 0.011, angle()])
                if len(poses) == 4:
                    break
        if len(poses) != 4:
            raise RuntimeError("layout sampler exhausted")
    elif task == "cube":
        poses = [[draw(0.19), draw(0.12), 0.02, angle()]]
        goal = [*poses[0][:2], poses[0][-1]]
    elif task == "marker":
        poses = [[draw(0.22), -0.108 + draw(0.082), 0.06, angle()]]
    else:
        poses = [
            [x + draw(0.077), -0.108 + draw(0.082), 0.012, angle()]
            for x in rng.permutation([-0.132, 0.132])
        ]

    def push():
        # Test approaches are disturbed earlier or later than training approaches.
        height = (
            rng.choice([rng.uniform(0.052, 0.060), rng.uniform(0.078, 0.087)])
            if test
            else rng.uniform(0.060, 0.078)
        )
        return [height, rng.uniform(-0.65, 0.65) + rng.choice([0.0, pi]), rng.uniform(17, 22)]

    return dict(
        task=task,
        sensor=int(rng.integers(0, 2**63 - 1)),
        poses=poses,
        goal=goal,
        scale=1 + draw(0.24),
        grip=1.45 + draw(0.28),
        lid=1.92 + draw(0.11),
        pushes=[push(), push()] if task == "push" else [],
    )
