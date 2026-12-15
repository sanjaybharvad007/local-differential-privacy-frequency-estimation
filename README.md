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
