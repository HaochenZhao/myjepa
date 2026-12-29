"""Recompute manifests and aggregate scores, without calling the policy."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluate import FILES, POLICY, digest, lower, size
from scene import TASKS
from jointed.layout import sample


def audit(path, split):
    meta = json.loads((path / "config.json").read_text())
    report = json.loads((path / "summary.json").read_text())
    assert meta["split"] == split
    assert meta["bytes"] == size()
    assert meta["policy"] == {p: digest(p) for p in POLICY}
    assert set(meta["files"]) == set(FILES)
    for p in FILES:
        assert digest(path / p) == digest(p) == meta["files"][p]
    assert digest(path / "manifest.jsonl") == meta["manifest"]
    assert digest(path / "results.jsonl") == report["results"]
    seeds = set()
    rows = {task: [] for task in TASKS}
    orders = set()
    with (
        (path / "manifest.jsonl").open() as manifest,
        (path / "results.jsonl").open() as results,
    ):
        for i, (a, b) in enumerate(zip(manifest, results, strict=True)):
            c, r = json.loads(a), json.loads(b)
            j, k = divmod(i, len(TASKS))
            task = TASKS[k]
            seed = meta["root"] << 36 | j << 4 | k << 1 | int(split == "test")
            assert seed == c.pop("seed") == r["seed"] and seed not in seeds
            seeds.add(seed)
            assert task == c["task"] == r["task"] and c == sample(task, split, seed)
            for *_, yaw in c["poses"]:
                assert abs(yaw) <= 1.5 if split == "train" else abs(yaw) >= 1.6
            if task == "jepa":
                orders.add(tuple(np.argsort([p[0] for p in c["poses"]])))
            assert r["ok"] == (not r["errors"])
            if r["ok"]:
                assert r["lifted"] == list(range(len(c["poses"])))
                assert r["time"] <= 32.501 and r["worst"][2] <= 0.08
                assert len(r["actions"]) == 64 and r["shots"][0] == ["top", 0]
                if task in ("jepa", "push"):
                    assert sum(name.startswith("wrist") for name, k in r["shots"]) >= 4
                    if task == "push":
                        assert sum(name == "top" for name, k in r["shots"]) >= 3
                assert r["limit"] <= 1e-3
                if len(c["poses"]) > 1:
                    assert r["arms"] == [0, 1]
                if task == "push":
                    assert (
                        len(r["hits"]) == len(r["excursions"]) == 2
                        and min(r["excursions"]) >= 0.015
                        and min(r["hits"]) >= 0.006
                    )
                if task == "cube":
                    assert r["turn"] >= 1.48 and r["worst"][3] <= 0.055
                if task == "buds":
                    assert r["worst"][3] <= 0.055
            rows[task].append(r)
    print(split, "unique seeds", len(seeds), "JEPA x-order permutations", len(orders))
    for task, records in rows.items():
        stats = report["tasks"][task]
        n = len(records)
        k = sum(r["ok"] for r in records)
        assert n == meta["n"] == stats["n"] and k == stats["successes"]
        assert k / n == stats["rate"] and lower(k, n) == stats["lower"]
        assert Counter(e for r in records for e in r["errors"]) == stats["errors"]
        print(
            task,
            k,
            n,
            round(100 * lower(k, n), 5),
            "% lower; first 10 failed indices:",
            [i for i, r in enumerate(records) if not r["ok"]][:10],
        )
    print(
        "push travel, mm: min/median/max",
        np.percentile(
            [v * 1000 for r in rows["push"] for v in r.get("excursions", [])],
            [0, 50, 100],
        ),
    )
    return seeds, meta


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        sys.exit("Use python -m rgb.audit TRAIN_DIR TEST_DIR without -O")
    train, a = audit(Path(sys.argv[1]), "train")
    test, b = audit(Path(sys.argv[2]), "test")
    assert train.isdisjoint(test) and a["root"] != b["root"]
    print("Verified: matching frozen sources, disjoint splits, all rows and reports.")
