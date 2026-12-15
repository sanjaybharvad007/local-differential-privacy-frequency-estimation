"""Run every experiment and write results/results.json.

    python3 scripts/run_experiments.py [--repeats 20] [--only epsilon,users]
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ldp import data, mechanisms as M  # noqa: E402

LABEL = {"rr": "randomized response", "sue": "symmetric unary encoding", "oue": "optimized unary encoding",
         "cms": "count mean sketch", "hcms": "Hadamard sketch (1 bit)", "central": "central model"}
SKETCH = {"k": 64, "m": 1024}


def build(name, d, eps, seed=0, **kw):
    return M.make(name, d, eps, **(dict(SKETCH, seed=seed, **kw) if name in ("cms", "hcms") else {}))


def measure(name, counts, eps, repeats, seed=0, **kw):
    """Run a mechanism `repeats` times (fresh randomness and, for sketches,
    fresh hash functions each time) and summarise its error."""
    counts = np.asarray(counts)
    n, d = int(counts.sum()), len(counts)
    top = np.argsort(-counts)[:10]
    sq, rel, runs = [], [], []
    for r in range(repeats):
        mech = build(name, d, eps, seed=seed + r, **kw)
        est = mech.estimate(mech.collect(counts, np.random.default_rng(1000 * seed + r)), n)
        sq.append(np.mean((est - counts) ** 2))
        rel.append(np.mean(np.abs(est[top] - counts[top]) / counts[top]))
        runs.append(est)
    out = {"rmse_users": float(np.sqrt(np.mean(sq))), "rmse_percent_of_users": float(100 * np.sqrt(np.mean(sq)) / n),
           "top10_relative_error": float(np.mean(rel)), "bits_per_report": build(name, d, eps, **kw).bits()}
    mech = build(name, d, eps, **kw)
    if hasattr(mech, "variance"):
        out["theory_rmse_users"] = float(np.sqrt(np.mean(mech.variance(counts))))
    return out, np.array(runs)


def exp_epsilon(repeats):
    counts = data.zipf_counts(1_000_000, 1024, seed=1)
    rows = []
    for eps in (0.5, 1, 2, 4, 8):
        for name in ("rr", "sue", "oue", "cms", "hcms", "central"):
            r, _ = measure(name, counts, eps, repeats)
            rows.append(dict(r, mechanism=name, epsilon=eps))
    return {"users": 1_000_000, "items": 1024, "rows": rows}


def exp_users(repeats):
    rows = []
    for n in (1_000, 10_000, 100_000, 1_000_000, 3_000_000):
        counts = data.zipf_counts(n, 1024, seed=2)
        for name in ("rr", "oue", "cms", "hcms"):
            r, _ = measure(name, counts, 2.0, max(4, repeats // 2))
            rows.append(dict(r, mechanism=name, users=n))
    return {"epsilon": 2.0, "items": 1024, "rows": rows}


def exp_domain(repeats):
    rows = []
    for d in (16, 64, 256, 1024, 4096, 16384, 65536):
        counts = data.zipf_counts(1_000_000, d, seed=3)
        for name in ("rr", "oue", "cms", "hcms"):
            r, _ = measure(name, counts, 2.0, max(4, repeats // 4))
            rows.append(dict(r, mechanism=name, items=d))
    return {"epsilon": 2.0, "users": 1_000_000, "rows": rows}


def exp_sketch(repeats):
    counts = data.zipf_counts(1_000_000, 16384, seed=4)
    rows = []
    for m in (64, 256, 1024, 4096):
        for k in (4, 16, 64, 256):
            r, _ = measure("cms", counts, 4.0, max(4, repeats // 4), k=k, m=m)
            rows.append(dict(r, k=k, m=m))
    exact, _ = measure("oue", counts, 4.0, max(4, repeats // 4))
    return {"epsilon": 4.0, "users": 1_000_000, "items": 16384, "rows": rows, "unary_encoding": exact}
