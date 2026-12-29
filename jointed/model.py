"""PiPER chain and inertias adapted from google-deepmind/mujoco_menagerie
agilex_piper/piper.xml (blob 367a6ea600c15f01027a2d8b825db0d172d26bb5).
MIT, see PIPER_LICENSE. Rounded orthogonal axes, custom mounts, servos, tools
and primitive collision geometry. No display-only robot geometry.
"""

import os
from math import sin, cos, atan2, hypot, pi, acos, asin, sqrt
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scene import build as cartesian, fmt

BASE_X = 0.114
BASE_Y = -0.337
BASE_Z = 0.204
TIP = 0.124
FORK = 0.104
HOME = ((-0.35, -0.106, 0.184, 0.0, 0.034), (0.35, -0.106, 0.184, 0.0, 0.034))
U, V = 0.28358, 0.028726
A, B = 0.24221, 0.068514
L1, L2 = hypot(U, V), hypot(A, B)
ALPHA = atan2(V, U)
BETA = atan2(B, A) - ALPHA
TILT = atan2(0.087136, 0.996196)
LIMITS = ((-2.618, 2.618), (0, 3.14), (-2.697, 0), (-1.832, 1.832), (-1.22, 1.22), (-3.14, 3.14))
INERTIA = [
    (
        "0.00131676 0.000310289 -0.00922875",
        "0.557105 0.432155 0.377373 0.600388",
        ".097868",
        "9.25942e-05 8.3083e-05 7.69469e-05",
    ),
    (
        "0.148794 -0.00242027 0.00175155",
        "-0.0249063 0.70684 0.00803509 0.706889",
        ".290889",
        ".00177549 .00173142 .00014552",
    ),
    (
        "-0.0996835 0.0349477 0.000508026",
        ".0777021 .702287 -.0990541 .700674",
        ".290848",
        ".000241946 .000222224 .000100384",
    ),
    (
        ".000276465 -.00102804 -.00472831",
        ".492305 .505285 .503294 .499017",
        ".127087",
        "4.87057e-05 4.10595e-05 3.82001e-05",
    ),
    ("8.82262e-05 .0566829 -.0019612", ".507447 .490986 .506887 .494466", ".144711", ".001 .001 .001"),
    (".0010312 .0121761 .0315481", ".0230402 .707091 .0373344 .70576", "1.2", ".001 .001 .001"),
]


def ik(i, cmd, fork=False):
    """Elbow-up analytical inverse for a downward tool. No joint clipping."""
    x, y, z, t, g = cmd
    if fork:
        x += FORK * sin(t)
        y -= FORK * cos(t)
    x -= (2 * i - 1) * BASE_X
    y -= BASE_Y
    d = hypot(x, y)
    if d <= 0.0014165:
        raise ValueError("reach")
    az = atan2(y, x) - asin(0.0014165 / d)
    r = sqrt(d * d - 0.0014165**2)
    h = z + TIP + 0.091 - (BASE_Z + 0.123)
    distance = hypot(r, h)
    if not L1 - L2 < distance < L1 + L2:
        raise ValueError("reach")
    a = pi - ALPHA - atan2(h, r) - acos((distance * distance + L1 * L1 - L2 * L2) / (2 * distance * L1))
    b = acos((distance * distance - L1 * L1 - L2 * L2) / (2 * L1 * L2)) - (pi - ALPHA - BETA)
    q = (az - pi / 2, a, b, 0, pi / 2 + TILT - a - b, az - pi / 2 - t)
    for k, (v, (low, high)) in enumerate(zip(q, LIMITS)):
        if not low <= v <= high:
            raise ValueError(f"joint{k + 1}")
    if not 0.002 <= g <= 0.035:
        raise ValueError("gap")
    return (*q, g, g)


def geom(body, kind, pos, size, color=".20 .21 .24 1", **kw):
    return ET.SubElement(body, "geom", type=kind, pos=fmt(pos), size=fmt(size), rgba=color, **kw)


def mount(world, act, contact, i, wrist, drives, fork):
    base = ET.SubElement(
        world,
        "body",
        name=f"base{i}",
        pos=fmt(((2 * i - 1) * BASE_X, BASE_Y, BASE_Z)),
        euler=f"0 0 {pi / 2}",
    )
    geom(base, "cylinder", (0, 0, (0.09 - BASE_Z) / 2), (0.048, (BASE_Z + 0.09) / 2))
    geom(base, "cylinder", (0, 0, 0.082), (0.045, 0.009), ".45 .47 .51 1")
    ET.SubElement(contact, "exclude", body1=f"base{i}", body2=f"arm{i}_1")
    body = base
    poses = [
        ("0 0 .123", ".70710678 0 0 -.70710678"),
        ("0 0 0", ".5 .5 -.5 -.5"),
        (fmt((U, V, 0)), fmt((cos(ALPHA / 2), 0, 0, sin(ALPHA / 2)))),
        (fmt((-A, B, 0)), ".544767 -.544769 -.450809 .450808"),
        ("0 0 0", ".70710678 .70710678 0 0"),
        ("0 .091 .0014165", "0 0 -.70710678 -.70710678"),
    ]
    gains = [(2400, 62, 70), (2600, 68, 70), (1700, 36, 55), (220, 3, 15), (300, 5, 15), (135, 2, 10)]
    for j, ((pos, quat), limits, (com, iq, mass, diag), (kp, kv, torque)) in enumerate(
        zip(poses, LIMITS, INERTIA, gains), 1
    ):
        name = f"arm{i}_{j}"
        body = ET.SubElement(body, "body", name=name, pos=pos, quat=quat, gravcomp="1")
        ET.SubElement(body, "inertial", pos=com, quat=iq, mass=mass, diaginertia=diag)
        ET.SubElement(
            body, "joint", name=name, axis="0 0 1", range=fmt(limits), armature=".005", frictionloss=".03"
        )
        ET.SubElement(
            act,
            "position",
            joint=name,
            kp=str(kp),
            kv=str(kv),
            ctrlrange=fmt(limits),
            forcerange=fmt((-torque, torque)),
        )
        if j == 1:
            geom(body, "sphere", (0, 0, 0), (0.037,))
        if j == 2:
            ET.SubElement(
                body,
                "geom",
                type="cylinder",
                fromto=fmt((0.033, 0.00334, 0, U - 0.012, V - 0.0012, 0)),
                size=".026",
                rgba=".26 .27 .3 1",
            )
            geom(body, "cylinder", (U, V, 0), (0.034, 0.035))
        if j == 3:
            ET.SubElement(
                body,
                "geom",
                type="cylinder",
                fromto=fmt((0, 0, 0, -A * 0.84, B * 0.84, 0)),
                size=".021",
                rgba=".19 .2 .23 1",
            )
        if j == 4:
            geom(body, "cylinder", (0, 0, -0.025), (0.026, 0.028), ".3 .31 .34 1")
        if j == 5:
            geom(body, "sphere", (0, 0, 0), (0.028,))
            ET.SubElement(
                body,
                "geom",
                type="cylinder",
                fromto="0 .01 0 0 .091 .0014165",
                size=".021",
                rgba=".18 .19 .21 1",
            )
        if j == 6:
            geom(body, "cylinder", (0, 0, 0.022), (0.022, 0.026))
    for child in list(wrist):
        if child.tag in ("joint", "inertial"):
            wrist.remove(child)
    wrist.set("pos", fmt((0, 0, TIP)))
    # q6=0 makes the jaw axis perpendicular to the radial direction.
    wrist.set("quat", ".0 .70710678 -.70710678 0")
    if fork:
        wrist.set("pos", fmt((-FORK, 0, TIP)))
        wrist.find("geom").set("pos", fmt((0, -FORK, 0)))
        geom(wrist, "box", (0, -FORK, 0.041), (0.013, 0.012, 0.041))
    else:
        geom(wrist, "box", (0, 0, 0.085), (0.035, 0.014, 0.012))
    for j, f in enumerate(wrist.findall("body")):
        f.find("joint").set("range", ".002 .035")
        if fork:
            stem = f.find("geom")
            stem.set("pos", fmt(((2 * j - 1) * 0.004, -FORK / 2, 0)))
            stem.set("size", fmt((0.002, FORK / 2, 0.005)))
        for g in f.findall("geom"):
            g.set("rgba", ".12 .13 .15 1")
    # Fixed camera extrinsics in the actual wrist frame. Camera looks along -Z.
    z = np.array([0.0, 0.043, 0.083])
    z /= np.linalg.norm(z)
    x = np.array([-1.0, 0.0, 0.0])
    pos = np.array([0.0, 0.064, 0.083])
    if fork:
        rot = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        pos = rot @ pos
        z = rot @ z
    ET.SubElement(
        wrist, "camera", name=f"wrist{i}", pos=fmt(pos), xyaxes=fmt([*x, *np.cross(z, x)]), fovy="61"
    )
    body.append(wrist)
    for drive in drives:
        act.append(drive)


def build(task):
    # Reuse the exact benchmark objects and jaws without modifying frozen sources.
    m, n = cartesian(task)
    with os.fdopen(os.memfd_create("mjcf"), "w+b") as buf:
        mj.mj_saveLastXML(f"/proc/self/fd/{buf.fileno()}", m)
        xml = ET.fromstring(buf.read())
    world = xml.find("worldbody")
    act = xml.find("actuator")
    contact = ET.SubElement(xml, "contact")
    objects = world.findall("body")
    motors = list(act)
    act.clear()
    for b in objects:
        world.remove(b)
    table = world.find("geom")
    table.set("type", "box")
    table.set("pos", "0 0 -.025")
    table.set("size", ".55 .47 .025")
    for i in range(2):
        mount(world, act, contact, i, objects[i], motors[6 * i + 4 : 6 * i + 6], task == "cube" and i == 0)
    for b in objects[2:]:
        world.append(b)
    for j, b in enumerate(objects[2:6] if n == 4 else []):
        for g in b.findall("geom"):
            g.set("rgba", (".16 .52 .85 1", ".12 .69 .44 1", ".85 .19 .22 1", ".97 .75 .1 1")[j])
    if task == "cube":
        # 27 contacting cuboids on two rigid layers; no sticker-only display geometry.
        colors = [
            ".83 .1 .08 1",
            ".97 .75 .1 1",
            ".17 .47 .9 1",
            ".11 .68 .38 1",
            ".95 .95 .92 1",
            ".94 .39 .05 1",
        ]
        for layer, count in [(objects[2], 2), (objects[2].find("body"), 1)]:
            old = layer.find("geom")
            layer.remove(old)
            for k in range(count):
                for a in range(-1, 2):
                    for b in range(-1, 2):
                        geom(
                            layer,
                            "box",
                            (0.02 * a, 0.02 * b, 0 if count == 1 else k * 0.02 - 0.01),
                            (0.01,) * 3,
                            colors[(3 * a + b + k + count) % 6],
                            mass=str(float(old.get("mass")) / (9 * count)),
                        )
    if task == "buds":
        table.set("rgba", ".08 .29 .89 1")
    for name, eye, at, fov in [
        ("head", (0, -0.45, 0.83), (0, -0.07, 0.01), 40),
        ("wide", (0, -1.1, 1.08), (0, -0.17, 0.17), 45),
    ]:
        ET.SubElement(
            world,
            "camera",
            name=name,
            pos=fmt(eye),
            xyaxes=fmt([1, 0, 0, 0, eye[2] - at[2], at[1] - eye[1]]),
            fovy=str(fov),
        )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), n


def home(task):
    if task == "cube":
        return ((-0.224, -0.126, 0.16, -pi / 2, 0.034), HOME[1])
    return HOME
