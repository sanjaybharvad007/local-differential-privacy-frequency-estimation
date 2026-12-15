"""Check the privacy guarantee by brute force on configurations small
enough to enumerate: list every possible report, compute its exact
probability under every item, and take the largest ratio."""
import itertools
import math

import numpy as np


def exact_worst_ratio(mech):
    """Largest P(report | item a) / P(report | item b) over all reports and
    all pairs of items. Only for tiny domains and sketches."""
    d = mech.d
    kind = type(mech).__name__
    if kind == "RandomizedResponse":
        prob = np.full((d, d), mech.q)
        np.fill_diagonal(prob, mech.p)                      # prob[item, report]
    elif kind == "UnaryEncoding":
        reports = list(itertools.product((0, 1), repeat=d))
        prob = np.ones((d, len(reports)))
        for item in range(d):
            for r, bits in enumerate(reports):
                for pos, bit in enumerate(bits):
                    one = mech.p if pos == item else mech.q
                    prob[item, r] *= one if bit else 1 - one
    elif kind == "CountMeanSketch":
        vectors = list(itertools.product((-1, 1), repeat=mech.m))
        prob = np.zeros((d, mech.k * len(vectors)))
        for item in range(d):
            for j in range(mech.k):
                for r, v in enumerate(vectors):
                    pr = 1.0 / mech.k
                    for pos, entry in enumerate(v):
                        truth = 1 if pos == mech.h[j, item] else -1
                        pr *= 1 - mech.flip if entry == truth else mech.flip
                    prob[item, j * len(vectors) + r] = pr
    elif kind == "HadamardSketch":
        prob = np.zeros((d, mech.k * mech.m * 2))
        for item in range(d):
            for j in range(mech.k):
                for l in range(mech.m):
                    truth = int(mech.hadamard(np.array(mech.h[j, item]), np.array(l)))
                    for s, w in enumerate((-1, 1)):
                        prob[item, (j * mech.m + l) * 2 + s] = (1 - mech.flip if w == truth else mech.flip) / (mech.k * mech.m)
    else:
        raise ValueError(kind)
    assert np.allclose(prob.sum(axis=1), 1.0)
    worst = 0.0
    for a in range(d):
        for b in range(d):
            if a != b:
                worst = max(worst, float(np.max(prob[a] / prob[b])))
    return worst


def epsilon_of(ratio):
    return math.log(ratio)
