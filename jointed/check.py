"""Physics, pose, renderer and negative controls, using development cases only."""

import secrets
import unittest
from math import atan2, cos
import numpy as np
import mujoco as mj
from scene import TASKS
from .layout import sample
from .model import ik
from .sim import reset, run
from .film import Geometry


class Checks(unittest.TestCase):
    def test_model_and_camera_contract(self):
        for task in TASKS:
            with self.subTest(task=task):
                m, d, ids = reset(sample(task, "train", secrets.randbits(128) << 1))
                self.assertEqual(m.neq, 0)
                self.assertEqual(m.nu, 16)
                self.assertTrue(np.all(m.actuator_forcelimited))
                self.assertEqual(m.actuator_trnid[:, 0].tolist(), list(range(16)))
                for idx in ids:
                    self.assertEqual(m.body_dofnum[idx], 6)
                for i in range(2):
                    self.assertTrue(np.all(m.jnt_type[8 * i : 8 * i + 6] == mj.mjtJoint.mjJNT_HINGE))
                    self.assertTrue(np.all(m.jnt_limited[8 * i : 8 * i + 8]))
                    self.assertEqual(m.cam_bodyid[m.camera(f"wrist{i}").id], m.body(f"w{i}").id)
                    for z in (0.025, 0.12, 0.157):
                        t = -1.4 if task == "cube" and i == 0 else 0.55
                        cmd = ((2 * i - 1) * 0.08, -0.03, z, t, 0.025)
                        d.qpos[8 * i : 8 * i + 8] = ik(i, cmd, task == "cube" and i == 0)
                        mj.mj_forward(m, d)
                        tcp = d.body(f"w{i}")
                        np.testing.assert_allclose(tcp.xpos, cmd[:3], atol=4e-6)
                        self.assertGreater(cos(atan2(tcp.xmat[3], tcp.xmat[0]) - t), 0.999999)
                visual = Geometry()
                visual.buds = task == "buds"
                parts, cams = visual.create(d)
                self.assertEqual(parts.shape, (m.ngeom, 21))
                self.assertTrue(np.all(m.geom_contype != 0))
                np.testing.assert_allclose(parts[:, :3], d.geom_xpos, atol=1e-6)
                np.testing.assert_allclose(
                    parts[:, 3:12].reshape(-1, 3, 3).transpose(0, 2, 1),
                    d.geom_xmat.reshape(-1, 3, 3),
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    parts[:, 12:15][m.geom_type == mj.mjtGeom.mjGEOM_BOX],
                    m.geom_size[m.geom_type == mj.mjtGeom.mjGEOM_BOX],
                    atol=1e-7,
                )
                self.assertEqual(cams.shape, (3, 13))
                self.assertEqual(visual.create(d, True)[1].shape, (1, 13))

    def test_negative_controls(self):
        for task in TASKS:
            cfg = sample(task, "train", secrets.randbits(128) << 1)
            result = run(cfg, policy=lambda *a: iter(()))
            self.assertIn("no lift", result["errors"])
            if task == "push":
                self.assertIn("missed push", result["errors"])
            if task == "cube":
                self.assertIn("no bimanual turn", result["errors"])
            if task == "buds":
                self.assertIn("no lid contact", result["errors"])
        with self.assertRaisesRegex(ValueError, "reach"):
            ik(1, (0.49, 0.41, 0.18, 0, 0.03))
        with self.assertRaisesRegex(ValueError, "joint6"):
            ik(1, (0.1, -0.08, 0.15, 6, 0.03))

    def test_determinism(self):
        cfg = sample("cube", "train", secrets.randbits(128) << 1)
        first = run(cfg)
        self.assertEqual(first, run(cfg))


if __name__ == "__main__":
    unittest.main()
