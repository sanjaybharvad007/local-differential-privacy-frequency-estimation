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


def word_counts(n, d=4096, seed=0, limit=4_000_000):
    """n users each holding one word, drawn from how often words occur in
    the Python standard library's source on this machine. Returns (counts,
    words) for the d most common words; nothing is downloaded or stored."""
    root = pathlib.Path(sysconfig.get_paths()["stdlib"])
    freq, size = {}, 0
    for path in sorted(root.glob("*.py")):
        try:
            text = path.read_text(encoding="ascii")
        except (UnicodeDecodeError, OSError):
            continue
        for w in re.findall(r"[a-z]{2,}", text.lower()):
            freq[w] = freq.get(w, 0) + 1
        size += len(text)
        if size > limit:
            break
    top = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:d]
    words = [w for w, _ in top]
    p = np.array([c for _, c in top], np.float64)
    return np.random.default_rng(seed).multinomial(n, p / p.sum()), words
