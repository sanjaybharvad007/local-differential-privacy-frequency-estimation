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

## Count mean sketch

Client: choose j uniformly from k hash functions; v = −1 everywhere except +1 at h_j(item); flip each entry with probability 1 / (e^(ε/2) + 1); send (j, v).

Server: with c = (e^(ε/2) + 1) / (e^(ε/2) − 1), add k·(c/2·v + 1/2) to row j. The scaling turns each entry back into an unbiased 0-or-1 indicator of "this device's item is in this bucket", times k because only one row in k is used per device.

Estimate: average the item's bucket over the k rows, subtract n/m (the expected contribution of other items landing there by chance), and multiply by m/(m−1).

Two items differ in at most two entries of v, each contributing a ratio of (1−f)/f with f the flip probability, hence the ε/2.

## Hadamard sketch

The one-hot bucket vector's Hadamard transform is a row of the ±1 Hadamard matrix. The client samples one coordinate l of it and flips it with probability 1 / (e^ε + 1): one bit. The server accumulates k·c·w at [j, l] with c = (e^ε + 1) / (e^ε − 1), and at the end multiplies the whole matrix by the Hadamard matrix to return to bucket space; the estimate is then the same as for the count mean sketch. Sampling one coordinate out of m costs variance; it is what buys the single bit.

Hadamard entries are computed as (−1) to the number of one bits shared by the row and column indices, so no m×m matrix is needed on the client.

## Bulk simulation

For unary encoding, bits are independent across positions and users, so a position's total is Binomial(n_i, p) + Binomial(n − n_i, q). For randomized response, holders who keep their item are Binomial(n_i, p) and the rest are scattered by adding a uniform non-zero offset. For the count mean sketch, users are split multinomially across hash functions and each row's bucket totals are binomial in the same way. The Hadamard sketch is simulated per user with vectorised arrays, because its sampled coordinate couples everything.

## Exact privacy check

`privacy.exact_worst_ratio` builds, for a tiny configuration, the full table of P(report | item) by enumerating reports (all 2^d bit vectors for unary encoding, all (j, v) for the sketch, and so on), checks each row sums to one, and returns the largest ratio between any two rows in any column. It shares no code with `worst_ratio()`.
