# Design

## The common shape

A mechanism is three functions and a simulator.

- `encode(item, rng)`: one device's randomized report.
- `aggregate(reports)`: the server's running totals.
- `estimate(totals, n)`: unbiased counts for every item.
- `collect(counts, rng)`: the totals for a whole population in one step.

## Debiasing

Every direct mechanism reduces to: an observed total c for an item is the sum of "holders who sent a one" (probability p each) and "non-holders who sent a one" (probability q each). So E[c] = p·n_i + q·(n − n_i), and (c − q·n) / (p − q) has expectation n_i. Its variance is [n_i·p(1−p) + (n − n_i)·q(1−q)] / (p − q)², which is what `variance()` returns and what the experiments compare against.

| Mechanism | p | q |
|---|---|---|
| Randomized response | e^ε / (e^ε + d − 1) | 1 / (e^ε + d − 1) |
| Symmetric unary | e^(ε/2) / (e^(ε/2) + 1) | 1 − p |
| Optimized unary | 1/2 | 1 / (e^ε + 1) |

The optimized encoding comes from minimising that variance for rare items subject to the privacy constraint: it accepts a noisier "one" in exchange for a much quieter "zero", which matters because almost every bit is a zero.
