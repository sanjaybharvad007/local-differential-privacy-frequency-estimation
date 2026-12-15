import math

import numpy as np
import pytest

from ldp import data, mechanisms as M, privacy

D, EPS = 48, 2.0
COUNTS = data.zipf_counts(30000, D, seed=1)
N = int(COUNTS.sum())


def make(name, d=D, eps=EPS, seed=0):
    return M.make(name, d, eps, **({"k": 16, "m": 64, "seed": seed} if name in ("cms", "hcms") else {}))


def estimates(mech, counts, runs, seed=0):
    rng = np.random.default_rng(seed)
    n = int(np.sum(counts))
    return np.array([mech.estimate(mech.collect(counts, rng), n) for _ in range(runs)])


@pytest.mark.parametrize("name", M.NAMES)
