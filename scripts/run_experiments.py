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


def exp_words(repeats):
    counts, words = data.word_counts(1_000_000, d=4096, seed=5)
    truth = set(np.argsort(-counts)[:20].tolist())
    rows = []
    for eps in (0.5, 1, 2, 4, 8):
        for name in ("rr", "oue", "cms", "hcms"):
            r, runs = measure(name, counts, eps, max(4, repeats // 2))
            found = [len(truth & set(np.argsort(-est)[:20].tolist())) / 20 for est in runs]
            rows.append(dict(r, mechanism=name, epsilon=eps, top20_found=float(np.mean(found))))
    mech = build("hcms", 4096, 2.0, seed=0)
    est = mech.estimate(mech.collect(counts, np.random.default_rng(9)), int(counts.sum()))
    order = np.argsort(-counts)
    example = [{"word": words[i], "true": int(counts[i]), "estimated": float(est[i])} for i in order[:10].tolist() + order[[100, 500, 2000]].tolist()]
    return {"users": 1_000_000, "items": 4096, "rows": rows, "example_epsilon": 2.0, "example_mechanism": "hcms", "example": example}


def exp_postprocess(repeats):
    """Estimates can be negative. What does clipping them at zero do?"""
    counts = data.zipf_counts(1_000_000, 4096, seed=6)
    n = int(counts.sum())
    rows = []
    for eps in (0.5, 1, 2, 4):
        _, runs = measure("oue", counts, eps, repeats)
        clipped = np.maximum(runs, 0)
        tail = counts < np.median(counts)
        rows.append({"epsilon": eps, "negative_percent": float(100 * np.mean(runs < 0)),
                     "rmse_raw": float(np.sqrt(np.mean((runs - counts) ** 2))), "rmse_clipped": float(np.sqrt(np.mean((clipped - counts) ** 2))),
                     "tail_bias_raw": float(np.mean(runs[:, tail] - counts[tail])), "tail_bias_clipped": float(np.mean(clipped[:, tail] - counts[tail])),
                     "total_raw_percent": float(100 * runs.sum(axis=1).mean() / n), "total_clipped_percent": float(100 * clipped.sum(axis=1).mean() / n)})
    return {"users": n, "items": 4096, "mechanism": "oue", "rows": rows}


def exp_privacy(_):
    rows = []
    for eps in (0.5, 1, 2, 4, 8):
        for name in M.NAMES:
            mech = build(name, 1024, eps)
            rows.append({"mechanism": name, "epsilon": eps, "worst_ratio": mech.worst_ratio(), "e_to_epsilon": math.exp(eps),
                         "probability_of_truthful_report": getattr(mech, "p", None), "flip_probability": getattr(mech, "flip", None)})
    return {"items": 1024, "rows": rows}


EXPERIMENTS = {"privacy": exp_privacy, "epsilon": exp_epsilon, "users": exp_users, "domain": exp_domain,
               "sketch": exp_sketch, "words": exp_words, "postprocess": exp_postprocess}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    results = json.loads(out.read_text()) if out.exists() and args.only else {}
    for name, fn in EXPERIMENTS.items():
        if args.only and name not in args.only.split(","):
            continue
        t = time.time()
        results[name] = fn(args.repeats)
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    results["labels"], results["repeats"] = LABEL, args.repeats
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
