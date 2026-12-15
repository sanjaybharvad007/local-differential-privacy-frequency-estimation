"""Simulate a population reporting words privately and show what the
server learns.

    python3 scripts/demo.py --mechanism hcms --epsilon 2 --users 1000000
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ldp import data, mechanisms as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mechanism", default="hcms", choices=M.NAMES)
ap.add_argument("--epsilon", type=float, default=2.0)
ap.add_argument("--users", type=int, default=1_000_000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

counts, words = data.word_counts(args.users, d=4096, seed=args.seed)
mech = M.make(args.mechanism, len(counts), args.epsilon, **({"k": 64, "m": 1024} if args.mechanism in ("cms", "hcms") else {}))
est = mech.estimate(mech.collect(counts, np.random.default_rng(args.seed)), args.users)
print(f"{mech.name}: epsilon {args.epsilon}, {args.users:,} users, {mech.bits():,} bits per report")
print(f"any report is at most {mech.worst_ratio():.2f} times likelier under one word than another\n")
print(f"{'estimated rank':>14}  {'word':<16}{'estimate':>12}{'true count':>12}{'true rank':>11}")
true_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-counts))}
for r, i in enumerate(np.argsort(-est)[:15]):
    print(f"{r + 1:>14}  {words[i]:<16}{est[i]:>12,.0f}{counts[i]:>12,}{true_rank[int(i)]:>11}")
