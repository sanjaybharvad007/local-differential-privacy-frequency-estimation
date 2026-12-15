"""Five ways for n users, each holding one item out of d, to tell a server
how popular each item is without any of them revealing their own.

Every mechanism has the same three parts:

  encode(item, rng)   what one user's device sends: a randomized report
  aggregate(...)      what the server holds after all reports arrive
  estimate(...)       an unbiased estimate of each item's count

`collect(counts, rng)` simulates all users at once. Where a report's parts
are independent it samples the server's totals directly from the right
binomial distributions, which is exact and lets a million users be
simulated in milliseconds; tests check it against encoding users one by one.

A mechanism is epsilon-locally-differentially-private if, for any two items
and any report, the report is at most e^epsilon times likelier under one
item than the other. `worst_ratio()` computes that ratio from the
mechanism's own probabilities.
"""
import math

import numpy as np

PRIME = (1 << 31) - 1


class RandomizedResponse:
    """Report the true item with probability p, otherwise one of the other
    d - 1 items uniformly. One report is log2(d) bits."""

    name = "randomized response"

    def __init__(self, d, epsilon):
        self.d, self.epsilon = d, epsilon
        self.p = math.exp(epsilon) / (math.exp(epsilon) + d - 1)
        self.q = 1.0 / (math.exp(epsilon) + d - 1)

    def bits(self):
        return math.ceil(math.log2(self.d))

    def worst_ratio(self):
        return self.p / self.q

    def encode(self, item, rng):
        if rng.random() < self.p:
            return item
        other = int(rng.integers(self.d - 1))
        return other + (other >= item)

    def aggregate(self, reports):
        return np.bincount(reports, minlength=self.d).astype(np.float64)

    def collect(self, counts, rng):
        counts = np.asarray(counts)
        kept = rng.binomial(counts, self.p)
        moved = counts - kept
        # A user who does not keep item i reports one of the other d - 1
        # items uniformly: item i plus a random offset from 1 to d - 1.
        origin = np.repeat(np.arange(self.d), moved)
        target = (origin + rng.integers(1, self.d, size=len(origin))) % self.d
        landed = np.bincount(target, minlength=self.d)
        out = kept.astype(np.float64)
        return out + landed

    def estimate(self, observed, n):
        return (observed - n * self.q) / (self.p - self.q)

    def variance(self, counts):
        """Variance of each estimate, from the binomial counts behind it."""
        counts = np.asarray(counts, np.float64)
        n = counts.sum()
        return (counts * self.p * (1 - self.p) + (n - counts) * self.q * (1 - self.q)) / (self.p - self.q) ** 2


class UnaryEncoding:
    """Write the item as d bits with a single one, then flip bits: a one
    stays one with probability p, a zero becomes one with probability q.
    One report is d bits.

    symmetric: p = e^(eps/2) / (e^(eps/2) + 1), q = 1 - p   (basic RAPPOR)
    optimized: p = 1/2, q = 1 / (e^eps + 1)                 (least variance)
    """

    def __init__(self, d, epsilon, optimized=True):
        self.d, self.epsilon, self.optimized = d, epsilon, optimized
        self.name = "optimized unary encoding" if optimized else "symmetric unary encoding"
        if optimized:
            self.p, self.q = 0.5, 1.0 / (math.exp(epsilon) + 1)
        else:
            self.p = math.exp(epsilon / 2) / (math.exp(epsilon / 2) + 1)
            self.q = 1 - self.p

    def bits(self):
        return self.d

    def worst_ratio(self):
        # Two items differ in two bit positions; the worst report has the
        # one where the first item has it and a zero where the second does.
        return (self.p / self.q) * ((1 - self.q) / (1 - self.p))

    def encode(self, item, rng):
        bits = rng.random(self.d) < self.q
        bits[item] = rng.random() < self.p
        return bits

    def aggregate(self, reports):
        return np.sum(reports, axis=0).astype(np.float64)

    def collect(self, counts, rng):
        counts = np.asarray(counts)
        n = int(counts.sum())
        return (rng.binomial(counts, self.p) + rng.binomial(n - counts, self.q)).astype(np.float64)

    def estimate(self, observed, n):
        return (observed - n * self.q) / (self.p - self.q)

    def variance(self, counts):
        counts = np.asarray(counts, np.float64)
        n = counts.sum()
        return (counts * self.p * (1 - self.p) + (n - counts) * self.q * (1 - self.q)) / (self.p - self.q) ** 2
