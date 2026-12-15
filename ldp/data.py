"""Populations: which item each user holds."""
import pathlib
import re
import sysconfig

import numpy as np


def zipf_counts(n, d, exponent=1.1, seed=0):
    """n users over d items with popularity falling off as rank^-exponent."""
    rng = np.random.default_rng(seed)
    p = np.arange(1, d + 1, dtype=np.float64) ** -exponent
    return rng.multinomial(n, p / p.sum())
