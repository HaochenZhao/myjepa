"""Development-only positive, negative and reproducibility controls."""

import secrets

from scene import TASKS, sample
from sim import play, reset, run


def idle(*args):
    return iter(())


def blind(task, goal, home, see):
    # Freeze perception of J at reset, while leaving physical pushes enabled.
    old = see(0)
    return play(task, goal, home, lambda i: old if i == 0 else see(i))


def only_insert(task, goal, home, see):
    # Suppress the last approach to the lid after both grippers have returned.
    raised = False
    for cmd in play(task, goal, home, see):
        if cmd[1][2] < 0.06:
            raised = True
        if raised and cmd[1][2] > 0.249:
            break
        yield cmd


def no_twist(task, goal, home, see):
    for left, right in play(task, goal, home, see):
        yield left, (*right[:4], 0.044)


def main():
    for task in TASKS:
        c = sample(task, "train", secrets.randbits(160) << 1)
        m, _, ids = reset(c)
        assert m.neq == 0 and list(m.actuator_trnid[:, 0]) == list(range(12))
        assert all(m.body_dofnum[i] == 6 for i in ids)
        neg = run(c, idle)
        assert not neg["ok"] and "no lift" in neg["errors"]
        pos = run(c)
        assert pos["ok"] and pos == run(c), (c, pos)
        if task == "push":
            assert "missed push" in run(dict(c, pushes=[]))["errors"]
            assert not run(c, blind)["ok"]
        if task == "buds":
            assert "hinge" in run(c, only_insert)["errors"]
        if task == "cube":
            assert "no bimanual turn" in run(c, no_twist)["errors"]
        print(task, "OK")


if __name__ == "__main__":
    main()
