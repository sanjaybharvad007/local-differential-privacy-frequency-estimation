# Local Differential Privacy: Frequency Estimation

**Five mechanisms that let a server learn how popular each item is across a million users without learning what any one user has, implemented from scratch, with the privacy guarantee verified by enumeration and the accuracy measured against theory. Among them are the count mean sketch and Hadamard count mean sketch that Apple described for learning popular emoji and new words from iPhones.**

![Accuracy against privacy](results/figures/fig1_epsilon.png)

In *local* differential privacy each device adds noise to its own report before it leaves the device. The server never holds anything true about an individual; it can only average the noise away over many users. This repository implements the standard mechanisms and measures what that costs.

| Question | Measured answer |
|---|---|
| Is the guarantee real? | For every mechanism, enumerating all possible reports on small domains gives a worst-case likelihood ratio of exactly e^ε. |
| How accurate is it? | With a million users and ε = 2, an item's share is estimated to within 0.09 percentage points by the best mechanism. |
| What does not trusting the server cost? | About 600 times the error of the central model at the same ε. |
| Can one bit per user be enough? | Yes: the Hadamard sketch sends 17 bits including two indices, and finds 89% of the 20 most common words at ε = 2. |
| What limits the sketches? | Hash collisions. Their error stops improving beyond ε ≈ 4 and beyond about a million users. |
| Can rare items be measured? | No. A word used by 56 of a million users came back as −2,305. |

All data is simulated: the populations are synthetic or drawn from word frequencies in the Python standard library's source. No real user data is involved.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How it works](#2-how-it-works)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **Measured error matches the variance formulas to within 1%** for randomized response, both unary encodings and the central model, at every ε tested. | §4.2 |
| 2 | **No mechanism is best everywhere.** Plain randomized response is the worst by 10× at ε ≤ 2 and the best at ε = 8. Optimized unary encoding is best in between. | §4.2 |
| 3 | **Local privacy is expensive.** At ε = 1 the best local mechanism's error is 0.19 percentage points; a trusted server adding Laplace noise gets 0.0003. | §4.2 |
| 4 | **Error falls as one over the square root of the number of users**, exactly, for the direct mechanisms: 1,000 times the users, 31.9 times less error. | §4.3 |
| 5 | **Randomized response breaks down as the domain grows**: error doubles every time the number of items quadruples. Unary encoding stays flat but its reports grow to 65,536 bits. The sketches stay flat at 1,030 bits or 17. | §4.4 |
| 6 | **Sketches have an error floor.** Items that hash to the same bucket cannot be told apart, and no amount of privacy budget or users fixes that; only a larger sketch does. | §4.2, §4.5 |
| 7 | **One bit per user costs about 20% more error than 1,024 bits** (Hadamard sketch against count mean sketch at ε = 2). | §4.2 |
| 8 | **Clipping negative estimates looks like an improvement and is a trap.** It lowers error by 28% and inflates the total count to 223% of the users, turning unbiased noise into systematic over-counting of rare items. | §4.7 |

---

## 2. How it works

Each of n users holds one item out of d. A mechanism is ε-locally-differentially-private if for any two items and any report, the report is at most e^ε times more likely under one item than the other. Whoever sees a report can therefore never be confident which item produced it.

| Mechanism | What a device sends | Bits |
|---|---|---:|
| Randomized response | Its true item with probability e^ε / (e^ε + d − 1); otherwise a different item chosen uniformly | log₂ d |
| Symmetric unary encoding (basic RAPPOR) | d bits with a one at its item, each bit flipped with probability 1 / (e^(ε/2) + 1) | d |
| Optimized unary encoding | The same, but the one stays with probability ½ and each zero becomes one with probability 1 / (e^ε + 1) | d |
| Count mean sketch | Picks one of k hash functions, writes its item's bucket as m entries of ±1, flips each with probability 1 / (e^(ε/2) + 1) | m |
| Hadamard sketch | Takes the Hadamard transform of that bucket vector, sends one randomly chosen coordinate, flipped with probability 1 / (e^ε + 1) | 1 + indices |
| Central model (baseline) | The true item, to a server trusted to add Laplace noise before publishing | log₂ d |

In every case the server knows the flip probabilities, so it can subtract the expected noise: if a bit is one with probability p for holders and q for everyone else, and c of n reports had it set, then (c − nq) / (p − q) is an unbiased estimate of the number of holders.

The sketches trade exactness for size. An item is identified only by its bucket under each of k hash functions; the server averages the item's k buckets and subtracts the share other items are expected to contribute by collision.

Code: [`ldp/mechanisms.py`](ldp/mechanisms.py). Each mechanism has `encode` (one device), `aggregate` and `estimate` (the server), and `collect`, which simulates all users at once.

---

## 3. Setup

- **Populations**: n users over d items with Zipf-distributed popularity (exponent 1.1); and for the word experiment, 1,000,000 users each holding one word drawn from the frequencies of the 4,096 most common words in the Python standard library's source.
- **Defaults**: 1,000,000 users, 1,024 items, sketches with 64 hash functions and 1,024 buckets.
- **Error** is the root-mean-square error of an item's estimated count over all items, as a percentage of the number of users: the typical error in an item's estimated share, in percentage points.
- **Repeats**: up to 20 runs per setting with fresh randomness and, for sketches, fresh hash functions.
- **Simulation**: where the parts of a report are independent, the server's totals are sampled directly from the corresponding binomial distributions instead of generating a million reports. This is exact, and a test compares it with encoding every user individually.

---

## 4. Results

Full tables: [`results/tables.md`](results/tables.md).

### 4.1 The guarantee

Worst-case likelihood ratio at 1,024 items, from each mechanism's own probabilities:

| ε | e^ε | All five mechanisms |
|---:|---:|---:|
| 0.5 | 1.6487 | 1.6487 |
| 2 | 7.3891 | 7.3891 |
| 8 | 2980.96 | 2980.96 |

Separately, a brute-force check lists every possible report on a four-item domain, computes its exact probability under each item, and takes the largest ratio over all pairs. For all five mechanisms it never exceeds e^ε.

It is worth reading the middle row plainly: at ε = 2 a report can be 7.4 times likelier under one item than another. At ε = 8, nearly 3,000 times: with 1,024 items, randomized response then tells the truth 74% of the time. Large ε is weak privacy.

### 4.2 Accuracy against privacy

The figure at the top. Error in percentage points, 1,000,000 users, 1,024 items:

| ε | Randomized response | Symmetric unary | Optimized unary | Count mean sketch | Hadamard sketch | Central |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 4.94 | 0.398 | 0.395 | 0.407 | 0.417 | 0.0006 |
| 1 | 1.88 | 0.198 | 0.192 | 0.221 | 0.236 | 0.0003 |
| 2 | 0.501 | 0.096 | 0.085 | 0.136 | 0.163 | 0.0001 |
| 4 | 0.063 | 0.042 | 0.028 | 0.104 | 0.142 | 0.0001 |
| 8 | 0.0028 | 0.014 | 0.0048 | 0.096 | 0.139 | 0.00003 |

- **Theory holds.** Measured error divided by the formula's prediction is between 0.99 and 1.01 in every cell for the four mechanisms that have a closed form.
- **Randomized response** spreads its lies over 1,023 other items, so at small ε nearly every report is a lie and the signal drowns. At ε = 8 most reports are true and it wins.
- **The two sketches flatten** from ε = 4: 0.104 to 0.096, and 0.142 to 0.139. What remains is collision error, which is not privacy noise (§4.5).
- **The central model is in another league**, 600 to 700 times more accurate at ε ≤ 2. That gap is the price of not having to trust the server.

For scale: the most common item here holds about 18% of users and the hundredth about 0.11%. An error of 0.09 points measures the first to within 1% of its value and is nearly as large as the hundredth item's entire share.

### 4.3 More users

![Users](results/figures/fig2_users.png)

| Users | Randomized response | Optimized unary | Count mean sketch | Hadamard sketch |
|---:|---:|---:|---:|---:|
| 1,000 | 15.96 | 2.69 | 3.05 | 4.15 |
| 100,000 | 1.59 | 0.267 | 0.316 | 0.423 |
| 1,000,000 | 0.501 | 0.085 | 0.133 | 0.159 |
| 3,000,000 | 0.291 | 0.049 | 0.108 | 0.118 |

For the direct mechanisms each 100-fold increase in users cuts error 10-fold. This is the whole reason the method works at all, and the reason it only works at scale: with a thousand users nothing can be learned. The sketches follow the same line until collisions take over around a million users.

### 4.4 More items

![Domain](results/figures/fig3_domain.png)

| Items | Randomized response | Optimized unary | Count mean sketch | Hadamard sketch |
|---:|---|---|---|---|
| 16 | 0.081 (4 bits) | 0.081 (16 bits) | 0.201 (1,030 bits) | 0.229 (17 bits) |
| 1,024 | 0.502 (10) | 0.086 (1,024) | 0.130 (1,030) | 0.157 (17) |
| 65,536 | 4.00 (16) | 0.085 (65,536) | 0.116 (1,030) | 0.147 (17) |

This is why sketches exist. For a domain like "any word someone might type", randomized response is useless and unary encoding would send megabytes. A sketch's report size and error do not depend on the domain at all.

### 4.5 Sketch size

Count mean sketch, ε = 4, 16,384 items. Optimized unary encoding on the same data: 0.028 with 16,384 bits per report.

| Buckets | 4 hash functions | 16 | 64 | 256 |
|---:|---:|---:|---:|---:|
| 64 | 1.097 | 0.560 | 0.285 | 0.148 |
| 256 | 0.552 | 0.283 | 0.148 | 0.083 |
| 1,024 | 0.280 | 0.149 | 0.083 | 0.055 |
| 4,096 | 0.140 | 0.085 | 0.057 | 0.046 |

Error roughly halves for each fourfold increase in either dimension until privacy noise becomes the limit. More hash functions cost the device nothing (it still uses one); more buckets cost bits per report.

### 4.6 Finding the most common words

![Words](results/figures/fig4_words.png)

Share of the true top 20 that appear in the estimated top 20:

| ε | Randomized response | Optimized unary | Count mean sketch | Hadamard sketch |
|---:|---:|---:|---:|---:|
| 0.5 | 1% | 47% | 48% | 47% |
| 1 | 3% | 78% | 78% | 78% |
| 2 | 15% | 90% | 90% | 89% |
| 4 | 85% | 98% | 94% | 92% |
| 8 | 100% | 100% | 99% | 92% |

One run of the Hadamard sketch at ε = 2:

| Word | True count | Estimate |
|---|---:|---:|
| self | 45,243 | 46,099 |
| the | 27,735 | 26,284 |
| return | 17,550 | 17,654 |
| and | 10,773 | 7,539 |
| stack | 1,530 | 1,762 |
| tarfile | 314 | 1,026 |
| argumentparser | 56 | −2,305 |

Common words come back within a few percent, with the occasional large miss (`and` is 30% low in this run). Below about a thousand users the estimate is noise.

### 4.7 Negative estimates

Unbiased estimates of small counts are negative about half the time. Setting them to zero is the obvious repair. Optimized unary encoding, 4,096 items:

| ε | Estimates below zero | Error, raw | Error, clipped | Sum of all estimates, raw | Clipped |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 49% | 3,965 | 2,827 | 104% of users | 725% |
| 2 | 45% | 852 | 617 | 101% | 223% |
| 4 | 40% | 276 | 207 | 100% | 133% |

Per-item error does fall by about 28%. But the raw estimates' errors cancel in aggregate and the clipped ones' do not: at ε = 2 the clipped estimates claim 2.2 times as many users as exist, and every rare item is over-counted by 330 on average. Any downstream sum, ratio or ranking of rare items inherits that bias.

---

## 5. What did not work

- **The sketches looked biased.** In the first check their largest error was 40 times what sampling noise allowed, while the three direct mechanisms were fine. The estimator is unbiased over the random choice of hash functions, and the check had used one fixed set: an item that shares buckets with a very popular one is over-estimated every time. The test now averages over hash seeds and passes. In a deployment the hash functions are fixed, so this "variance" behaves like a fixed error per item.
- **The first bulk simulation of randomized response was wrong for large domains.** It scattered liars uniformly over all items including their own. Replaced by a uniform non-zero offset from the true item, which is exact.
- **I expected the sketches to track unary encoding as ε grew.** They stop improving (§4.2).
- **I expected clipping to be harmless.** It is not (§4.7).
- **A realistic "rare item" simply cannot be estimated** at these settings (§4.6). No mechanism here changes that; it is what the privacy guarantee means.

---

## 6. Limitations

- **Simulated populations only.** Synthetic Zipf data and word frequencies from source code. No real telemetry, and nothing about how real populations differ.
- **One report per user.** Real systems collect repeatedly, and privacy loss accumulates across reports. Nothing here handles that (no budget accounting, no memoization as in RAPPOR).
- **A known, fixed domain.** The server must already have the list of candidate items. Discovering unknown strings (Apple's sequence fragment puzzle, or prefix trees) is not implemented.
- **The sketch estimators follow the published description**; they were validated here by unbiasedness and privacy checks, not against Apple's implementation, which is not public.
- **Bulk simulation** draws totals from binomial distributions for four of the five mechanisms. It is tested against per-user encoding on small populations, not at a million users.
- **ε is not interpreted.** The tables say what each ε costs in accuracy. They do not say which ε is acceptable; that is a policy question.
- **Hash functions** are simple multiply-add-modulo functions, adequate for simulation and not cryptographic.
- **No attack experiments.** The guarantee is checked mathematically; I did not build an adversary that tries to infer items from reports.
- **No heavy-hitter search over huge domains**, no numeric (mean) estimation, no shuffling or secure aggregation models.

---

## 7. Reproducing

Requirements: Python 3.10+, `pip install -r requirements.txt`.

```bash
make test                                              # 36 tests, about 6 seconds
python3 scripts/demo.py --mechanism hcms --epsilon 2   # what the server learns about word use
python3 scripts/demo.py --mechanism rr --epsilon 2     # the same with randomized response
python3 scripts/run_experiments.py                     # about 35 seconds
python3 scripts/report.py
```

Everything is seeded. The word experiment depends on the Python version whose standard library is read (3.13 here).

---

## 8. Repository layout

```
ldp/
  mechanisms.py   the five mechanisms and the central baseline
  privacy.py      exact worst-case ratio by enumerating every report
  data.py         Zipf and word-frequency populations
scripts/
  demo.py              simulate word reporting and print the server's view
  run_experiments.py   seven experiments -> results/results.json
  report.py            figures and tables
tests/           36 tests
results/         measurements, tables, figures
docs/
  DESIGN.md          estimators and simulation
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **Guarantee, from parameters**: each mechanism's worst-case ratio equals e^ε at three values of ε.
- **Guarantee, by enumeration**: on a four-item domain every possible report is listed with its exact probability under each item; the largest ratio never exceeds e^ε. This does not use the formula above.
- **Unbiasedness and variance**: the direct mechanisms' estimates average to the truth within sampling error, and their spread matches the variance formula within 20%.
- **Sketches** are unbiased when averaged over 150 sets of hash functions.
- **Bulk simulation equals per-user encoding** in mean and spread for all five mechanisms.
- **Monotonicity**: more privacy gives more error; more users give less.
- **Randomized response** keeps the truth with probability p and lies uniformly.
- **Hadamard matrix** is orthogonal with ±1 entries; hash buckets are evenly loaded; report sizes are as stated.
- **Central model** is at least 20 times more accurate than the best local one.

---

## 10. References

- Warner. *Randomized Response: A Survey Technique for Eliminating Evasive Answer Bias.* Journal of the American Statistical Association, 1965.
- Dwork, McSherry, Nissim, Smith. *Calibrating Noise to Sensitivity in Private Data Analysis.* TCC 2006.
- Kasiviswanathan, Lee, Nissim, Raskhodnikova, Smith. *What Can We Learn Privately?* FOCS 2008. (The local model.)
- Erlingsson, Pihur, Korolova. *RAPPOR: Randomized Aggregatable Privacy-Preserving Ordinal Response.* CCS 2014.
- Wang, Blocki, Li, Jha. *Locally Differentially Private Protocols for Frequency Estimation.* USENIX Security 2017. (Optimized unary encoding and the variance analysis.)
- Apple Differential Privacy Team. *Learning with Privacy at Scale.* Apple Machine Learning Journal, 2017. (Count mean sketch and Hadamard count mean sketch.)
- Tang, Korolova, Bai, Wang, Wang. *Privacy Loss in Apple's Implementation of Differential Privacy on MacOS 10.12.* 2017. [arXiv:1709.02753](https://arxiv.org/abs/1709.02753)

## Licence

MIT. See [LICENSE](LICENSE).
