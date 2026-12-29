# myjepa

[简体中文](README_CN.md) · [Policy](rgb/policy.py) · [Vision](rgb/vision.py) · [Test report](reports/rgb/rgb-test-1798549088498491896/summary.json)

Five simulated manipulation tasks, one **4,335-byte RGB-only heuristic policy**. CPU MuJoCo, no demonstrations, neural networks or gradient descent. The development loop changes Python rules based on randomized simulation failures, not weights.

[![Five successful task rollouts side by side](media/five-tasks.jpg)](media/five-tasks.mp4)

[Watch the five tasks together](media/five-tasks.mp4) · [Download MP4](https://raw.githubusercontent.com/HaochenZhao/myjepa/main/media/five-tasks.mp4) · 14 seconds. External views of trial 0 from each held-out task, retimed to finish together. Each panel shows its own simulation clock.

An independent experiment inspired by [INTACT-Zero](https://roboparty.github.io/INTACT-Zero/) and [Jiayi Weng's challenge](https://x.com/Trinkle23897/status/2137792253796175998). This is a custom, marked workcell, not an official benchmark or a hardware result.

## Held-out results

One frozen policy, 5,000 new episodes per task. **24,980/25,000 passed (99.92%).**

- JEPA letter arrangement: 4,995/5,000 (99.90%)
- Bimanual cube face turn, +90°: 5,000/5,000 (100%)
- Upright marker insertion: 4,999/5,000 (99.98%)
- Two earbuds inserted and lid closed: 4,999/5,000 (99.98%)
- JEPA after two external pushes: 4,987/5,000 (99.74%)

All 20 failures count: 11 wrist IK limits, 4 arm collisions, 5 timeouts. The lowest one-sided 99% exact binomial lower bound is 99.518% (Bonferroni family coverage ≥95% for the five tasks under independent sampling from these distributions).

Each run draws a fresh 128-bit root and writes its manifest before simulation. Development and test seeds use different low bits. Initial yaw is in ±1.5 rad during development vs absolute yaw in [1.6, π] at test. Test offsets, masses and friction span wider, edge-weighted ranges; push timings also differ. See [layout](jointed/layout.py), [sampling](scene.py), [scoring](jointed/sim.py) and [archived configurations](reports/rgb).

## Run

Linux, Python 3.13, `uv`, g++ with C++17 and OpenMP. No GPU or display required. The native sensor builds on first use. Use normal Python, not `-O`.

```sh
git clone https://github.com/HaochenZhao/myjepa.git
cd myjepa
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python -m rgb.check
python -m rgb.evaluate train -n 500 -j 8
python -m rgb.evaluate test -n 5000 -j 8
```

`-n` counts episodes **per task**; reduce it for a smoke test. Exit code 1 after a completed evaluation means a task fell below 99%. To replay a published batch instead of generating unseen cases, add `--root` from its `config.json` and use the same split and sample count. Raw runs are generated locally. Substitute the two printed paths:

```sh
TRAIN=runs/rgb-train-REPLACE_ME
TEST=runs/rgb-test-REPLACE_ME
python -m rgb.audit "$TRAIN" "$TEST"
python -m rgb.film "$TEST" --index 0
python -m rgb.offline "$TEST"/inputs/*
python -m rgb.film "$TEST" --task push --index 0 --video
```

The audit rebuilds every configuration and checks source hashes, splits and counts. Offline replay reproduces the policy command digest from the saved RGB frames without importing MuJoCo. Camera waits, IK and motor control are downstream of that digest.

To recreate just the five clips, replay the first trial of the published test root. Use the printed directory in the second command. The [montage script](rgb/showcase.py) verifies each result and stops on failure instead of substituting another trial.

```sh
python -m rgb.evaluate test -n 1 -j 5 --root 164517766511145820009721750730625900042
python -m rgb.showcase runs/rgb-test-REPLACE_ME --samples 16 --threads 4
```

## What the policy sees

`play(task)` receives a task instruction and requested RGB frames, not object identities, coordinates, depth, masks, seeds, target pose or disturbance events. Both letter tasks use `play('jepa')`. Color thresholds and complex image moments recover poses using known dimensions and a calibrated overhead camera. Wrist RGB checks each letter grasp; a mismatch triggers retreat and a fresh overhead observation. Cube, marker and earbuds use one initial photo followed by open-loop motion.

The letter target line, socket lips, cap orientation and earbud identities have **visible color markings**. The scene assumes known lighting ranges, flat or upright objects and a fixed layout distribution adapted to the arm mounts. It does not establish performance on unmarked objects, arbitrary workspaces or real robots. The cube has one rotating layer. The two PiPER-derived arms also handle the earbuds; the tools and servos are not hardware calibrated.

The byte count covers [planning](rgb/policy.py), [visual estimation](rgb/vision.py) and [calibration](rgb/calibration.py), excluding NumPy, rendering, shared IK, servo control, simulation and evaluation. `jointed/` supplies the physical rig and an earlier pose-based baseline; the root scripts contain the older Cartesian baseline. Use `python -m rgb.…` for RGB experiments.

Kinematic and inertial parameters are adapted from [MuJoCo Menagerie's AgileX PiPER](https://github.com/google-deepmind/mujoco_menagerie/blob/main/agilex_piper/piper.xml). See the [upstream MIT notice](jointed/PIPER_LICENSE).
