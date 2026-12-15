# Experiment log

## 1. First check of all five mechanisms

64 items, 20,000 users, ε = 2, 200 runs each. Worst-case ratio: 7.3891 for all five, equal to e². Largest bias across items against its standard error:

| Mechanism | Largest bias | Standard error | Spread | Formula |
|---|---:|---:|---:|---:|
| randomized response | 32.6 | 13.5 | 191.5 | 192.4 |
| symmetric unary | 33.3 | 9.5 | 134.9 | 135.7 |
| optimized unary | 29.8 | 8.6 | 121.6 | 121.6 |
| count mean sketch | 557.1 | 9.7 | 137.5 | |
| Hadamard sketch | 580.6 | 13.2 | 187.1 | |

The sketches' bias was 40 to 60 standard errors.

## 2. Not a bug: fixed hash functions

With one set of hash functions an item colliding with a popular item in several rows is over-estimated in every run. Averaging over 150 sets of hash functions the bias disappears. The test was changed to do that, and the README states that in deployment this is a fixed per-item error.

## 3. Randomized response simulation

The bulk simulator for large domains scattered non-truthful reports over all d items, including the true one. Replaced with "true item plus a uniform offset in 1..d−1", exact for any d.

## 4. Tests

36 tests passed after those two changes, including enumeration of every possible report on four-item domains.
