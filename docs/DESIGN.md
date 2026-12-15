# Design

## The common shape

A mechanism is three functions and a simulator.

- `encode(item, rng)`: one device's randomized report.
- `aggregate(reports)`: the server's running totals.
- `estimate(totals, n)`: unbiased counts for every item.
- `collect(counts, rng)`: the totals for a whole population in one step.
