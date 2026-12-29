"""Development-only marker load test. Never uses an eval manifest or test sampler."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from collections import Counter
from multiprocessing import Pool
from secrets import randbits
import numpy as np
from .layout import sample
from .sim import run


def probe(seed):
    c = sample("marker", "train", seed)
    rng = np.random.default_rng([seed, 41])
    sign = rng.choice([-1, 1])
    c["goal"][-1] = -sign * rng.uniform(2.3, 3.14)
    c["scale"] = rng.uniform(1.24, 1.35)
    c["grip"] = rng.uniform(1.05, 1.17)
    return run(c)


if __name__ == "__main__":
    with Pool(32) as pool:
        r = pool.map(probe, [randbits(128) << 1 for _ in range(1000)])
    print(
        "development overload:",
        sum(z["ok"] for z in r),
        "/",
        len(r),
        Counter(e for z in r for e in z["errors"]),
    )
    print("median, p95, p99 worst errors:", np.percentile([z["worst"] for z in r], [50, 95, 99], axis=0))
