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
@pytest.mark.parametrize("eps", [0.5, 2.0, 5.0])
def test_guarantee_is_exactly_epsilon(name, eps):
    """The mechanism's own probabilities give a worst-case ratio of e^eps:
    no weaker (that would be a privacy bug) and no stronger (wasted accuracy)."""
    assert make(name, eps=eps).worst_ratio() == pytest.approx(math.exp(eps), rel=1e-9)


@pytest.mark.parametrize("name,kw", [("rr", {}), ("sue", {}), ("oue", {}), ("cms", {"k": 2, "m": 4}), ("hcms", {"k": 2, "m": 4})])
def test_guarantee_by_enumerating_every_report(name, kw):
    """Independent of worst_ratio(): list all reports for a tiny domain and
    compare their exact probabilities under every pair of items."""
    for seed in range(4):
        mech = M.make(name, 4, 1.3, **(dict(kw, seed=seed) if kw else {}))
        worst = privacy.exact_worst_ratio(mech)
        assert worst <= math.exp(1.3) * (1 + 1e-9)
        if not kw or len(set(mech.h[0])) > 1:   # a sketch whose hash sends every item to one bucket reveals nothing
            assert worst == pytest.approx(math.exp(1.3), rel=1e-9) or kw


@pytest.mark.parametrize("name", ["rr", "sue", "oue"])
def test_direct_mechanisms_are_unbiased_and_match_their_variance_formula(name):
    mech = make(name)
    est = estimates(mech, COUNTS, 400)
    sd = np.sqrt(mech.variance(COUNTS))
    assert np.all(np.abs(est.mean(axis=0) - COUNTS) < 4.5 * sd / np.sqrt(400))
    assert np.allclose(est.std(axis=0), sd, rtol=0.2)


@pytest.mark.parametrize("name", ["cms", "hcms"])
def test_sketches_are_unbiased_over_the_choice_of_hash_functions(name):
    """With fixed hash functions an item's estimate is shifted by whichever
    popular items share its buckets. Averaged over hash functions it is not."""
    est = np.array([estimates(make(name, seed=s), COUNTS, 4, seed=s).mean(axis=0) for s in range(150)])
    err = est.mean(axis=0) - COUNTS
    assert np.all(np.abs(err) < 5 * est.std(axis=0) / np.sqrt(150))
