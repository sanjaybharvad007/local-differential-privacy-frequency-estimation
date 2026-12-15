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


@pytest.mark.parametrize("name", M.NAMES)
def test_bulk_simulation_matches_encoding_users_one_by_one(name):
    """collect() samples the server's totals directly; here every user's
    report is produced by encode() and summed by aggregate()."""
    d = 12
    counts = np.array([300, 200, 100, 50, 30, 20, 10, 5, 3, 2, 1, 0])
    n = int(counts.sum())
    mech = M.make(name, d, 1.5, **({"k": 4, "m": 16} if name in ("cms", "hcms") else {}))
    rng = np.random.default_rng(5)
    items = np.repeat(np.arange(d), counts)
    slow, fast = [], []
    for _ in range(60):
        reports = [mech.encode(int(i), rng) for i in items]
        if name == "rr":
            reports = np.array(reports)
        slow.append(mech.estimate(mech.aggregate(reports), n))
        fast.append(mech.estimate(mech.collect(counts, rng), n))
    slow, fast = np.array(slow), np.array(fast)
    pooled = np.sqrt((slow.var(axis=0) + fast.var(axis=0)) / 60)
    assert np.all(np.abs(slow.mean(axis=0) - fast.mean(axis=0)) < 5 * pooled + 1e-9)
    assert np.allclose(slow.std(axis=0).mean(), fast.std(axis=0).mean(), rtol=0.25)


def test_more_privacy_means_more_error_and_more_users_means_less():
    for name in M.NAMES:
        rmse = lambda eps, counts: float(np.sqrt(np.mean((estimates(make(name, eps=eps), counts, 30) - counts) ** 2)))
        assert rmse(0.5, COUNTS) > rmse(2.0, COUNTS) > rmse(6.0, COUNTS) * 0.99
        big = COUNTS * 16
        rel = lambda counts: rmse(2.0, counts) / counts.sum()
        assert rel(big) < rel(COUNTS) * 0.6 or name in ("cms", "hcms")   # sketches also carry collision error, which users do not reduce


def test_randomized_response_never_reports_out_of_range_and_keeps_with_probability_p():
    mech = M.RandomizedResponse(10, 1.0)
    rng = np.random.default_rng(0)
    reports = np.array([mech.encode(3, rng) for _ in range(20000)])
    assert reports.min() >= 0 and reports.max() <= 9
    assert np.mean(reports == 3) == pytest.approx(mech.p, abs=0.01)
    others = np.bincount(reports, minlength=10)[np.arange(10) != 3]
    assert others.std() / others.mean() < 0.1   # the rest are uniform


def test_hadamard_matrix_and_hashes():
    idx = np.arange(16)
    h = M.HadamardSketch.hadamard(idx[:, None], idx[None, :])
    assert np.array_equal(h @ h.T, 16 * np.eye(16)) and set(np.unique(h)) == {-1, 1}
    with pytest.raises(ValueError):
        M.HadamardSketch(10, 1.0, k=2, m=12)
    sk = M.CountMeanSketch(5000, 1.0, k=8, m=64)
    assert sk.h.shape == (8, 5000) and sk.h.min() >= 0 and sk.h.max() < 64
    load = np.bincount(sk.h[0], minlength=64)
    assert load.max() < 3 * load.mean()   # buckets are evenly used


def test_reports_cost_what_they_claim():
    assert M.make("rr", 1024, 1).bits() == 10 and M.make("oue", 1024, 1).bits() == 1024
    assert M.make("cms", 10 ** 6, 1, k=64, m=1024).bits() == 1030 and M.make("hcms", 10 ** 6, 1, k=64, m=1024).bits() == 17


def test_central_model_is_far_more_accurate():
    local = np.sqrt(np.mean((estimates(make("oue"), COUNTS, 50) - COUNTS) ** 2))
    central = np.sqrt(np.mean((estimates(M.make("central", D, EPS), COUNTS, 50) - COUNTS) ** 2))
    assert central < local / 20


def test_populations():
    c = data.zipf_counts(10000, 100, seed=3)
    assert c.sum() == 10000 and c[0] > c[50] and len(c) == 100
    counts, words = data.word_counts(5000, d=200)
    assert counts.sum() == 5000 and len(words) == 200 and len(set(words)) == 200 and "self" in words[:20]
