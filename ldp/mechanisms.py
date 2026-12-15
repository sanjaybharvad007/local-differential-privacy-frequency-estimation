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


class _Sketch:
    """Shared by the two sketch mechanisms: k hash functions onto m buckets."""

    def __init__(self, d, epsilon, k, m, seed):
        self.d, self.epsilon, self.k, self.m = d, epsilon, k, m
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, k, dtype=np.int64)
        self.b = rng.integers(0, PRIME, k, dtype=np.int64)
        items = np.arange(d, dtype=np.int64)
        self.h = ((self.a[:, None] * items[None, :] + self.b[:, None]) % PRIME % m).astype(np.int64)   # [k, d]

    def estimate(self, sketch, n):
        """Average the item's bucket over the k rows and remove the share
        that other items contribute by colliding with it."""
        rows = np.arange(self.k)[:, None]
        mean = sketch[rows, self.h].mean(axis=0)
        return (self.m / (self.m - 1)) * (mean - n / self.m)


class CountMeanSketch(_Sketch):
    """Apple's count mean sketch. A device picks one of k hash functions at
    random, writes its item's bucket as a vector of m entries (+1 in the
    bucket, -1 elsewhere), flips each entry with probability
    1 / (e^(eps/2) + 1), and sends the vector with the function's index.
    One report is m bits, however large the domain."""

    name = "count mean sketch"

    def __init__(self, d, epsilon, k=64, m=1024, seed=0):
        super().__init__(d, epsilon, k, m, seed)
        self.flip = 1.0 / (math.exp(epsilon / 2) + 1)
        self.c = (math.exp(epsilon / 2) + 1) / (math.exp(epsilon / 2) - 1)

    def bits(self):
        return self.m + math.ceil(math.log2(self.k))

    def worst_ratio(self):
        return ((1 - self.flip) / self.flip) ** 2   # two items differ in two entries

    def encode(self, item, rng):
        j = int(rng.integers(self.k))
        v = -np.ones(self.m)
        v[self.h[j, item]] = 1
        v[rng.random(self.m) < self.flip] *= -1
        return j, v

    def aggregate(self, reports):
        sketch = np.zeros((self.k, self.m))
        for j, v in reports:
            sketch[j] += self.k * (self.c / 2 * v + 0.5)
        return sketch

    def collect(self, counts, rng):
        counts = np.asarray(counts)
        sketch = np.zeros((self.k, self.m))
        per_row = rng.multinomial(counts, np.full(self.k, 1.0 / self.k))   # [d, k]: users of each item per hash function
        for j in range(self.k):
            in_bucket = np.bincount(self.h[j], weights=per_row[:, j], minlength=self.m).astype(np.int64)
            users = int(in_bucket.sum())
            plus = rng.binomial(in_bucket, 1 - self.flip) + rng.binomial(users - in_bucket, self.flip)
            total = 2 * plus - users   # sum over users of the +-1 entry
            sketch[j] = self.k * (self.c / 2 * total + users / 2)
        return sketch


class HadamardSketch(_Sketch):
    """Apple's Hadamard count mean sketch: the same sketch from one bit per
    device. The device takes the Hadamard transform of its bucket's one-hot
    vector, samples a single coordinate, and flips it with probability
    1 / (e^eps + 1). m must be a power of two."""

    name = "Hadamard sketch (1 bit)"

    def __init__(self, d, epsilon, k=64, m=1024, seed=0):
        if m & (m - 1):
            raise ValueError("m must be a power of two")
        super().__init__(d, epsilon, k, m, seed)
        self.flip = 1.0 / (math.exp(epsilon) + 1)
        self.c = (math.exp(epsilon) + 1) / (math.exp(epsilon) - 1)

    def bits(self):
        return 1 + math.ceil(math.log2(self.k)) + math.ceil(math.log2(self.m))

    def worst_ratio(self):
        return (1 - self.flip) / self.flip

    @staticmethod
    def hadamard(rows, cols):
        """Entry of the +-1 Hadamard matrix: (-1)^(number of shared one bits)."""
        x = np.bitwise_and(rows, cols)
        parity = np.zeros_like(x)
        while np.any(x):
            parity ^= x & 1
            x = x >> 1
        return 1 - 2 * parity

    def encode(self, item, rng):
        j, l = int(rng.integers(self.k)), int(rng.integers(self.m))
        w = int(self.hadamard(np.array(self.h[j, item]), np.array(l)))
        if rng.random() < self.flip:
            w = -w
        return j, l, w

    def _finish(self, raw):
        cols = np.arange(self.m)
        return raw @ self.hadamard(cols[:, None], cols[None, :])   # back from the Hadamard basis

    def aggregate(self, reports):
        raw = np.zeros((self.k, self.m))
        for j, l, w in reports:
            raw[j, l] += self.k * self.c * w
        return self._finish(raw)

    def collect(self, counts, rng):
        items = np.repeat(np.arange(self.d), np.asarray(counts))
        n = len(items)
        j = rng.integers(self.k, size=n)
        l = rng.integers(self.m, size=n)
        w = self.hadamard(self.h[j, items], l)
        w = np.where(rng.random(n) < self.flip, -w, w)
        raw = np.zeros(self.k * self.m)
        np.add.at(raw, j * self.m + l, self.k * self.c * w)
        return self._finish(raw.reshape(self.k, self.m))


class CentralLaplace:
    """Not local: a trusted server sees the true counts and adds Laplace
    noise before publishing. The baseline for what trusting the server buys."""

    name = "central model (trusted server)"

    def __init__(self, d, epsilon):
        self.d, self.epsilon = d, epsilon

    def bits(self):
        return math.ceil(math.log2(self.d))

    def collect(self, counts, rng):
        # changing one user's item moves two counts by one: sensitivity 2
        return np.asarray(counts, np.float64) + rng.laplace(0, 2.0 / self.epsilon, self.d)

    def estimate(self, observed, n):
        return observed

    def variance(self, counts):
        return np.full(self.d, 2 * (2.0 / self.epsilon) ** 2)


def make(name, d, epsilon, **kw):
    if name == "rr":
        return RandomizedResponse(d, epsilon)
    if name == "sue":
        return UnaryEncoding(d, epsilon, optimized=False)
    if name == "oue":
        return UnaryEncoding(d, epsilon, optimized=True)
    if name == "cms":
        return CountMeanSketch(d, epsilon, **kw)
    if name == "hcms":
        return HadamardSketch(d, epsilon, **kw)
    if name == "central":
        return CentralLaplace(d, epsilon)
    raise ValueError(name)


NAMES = ("rr", "sue", "oue", "cms", "hcms")
