"""Resampling generators: no model at all, only the training history reshuffled.

* HistoricalWindows: pick a random stretch of `length` days from the history. This is
  "historical simulation". Every output is a verbatim copy of the data, so it is the
  natural reference for memorisation: a learned generator that does no better than this
  has learned nothing that the raw data did not already contain.
* IIDBootstrap: draw days independently with replacement. Keeps the one-day
  distribution exactly, destroys every dependence (volatility clustering, leverage).
* StationaryBootstrap (Politis & Romano, 1994): glue together blocks that start at
  random days and have geometric lengths with mean `mean_block`, wrapping around the end
  of the sample. Keeps dependence up to roughly the block length.
"""
from __future__ import annotations

import numpy as np

from ..market import windows


class HistoricalWindows:
    name = "historical"

    def __init__(self, length=64):
        self.length = length

    def fit(self, series, seed=0):
        self.w = windows(series, self.length)
        return self

    def sample(self, n, rng):
        return self.w[rng.integers(0, len(self.w), n)].copy()


class IIDBootstrap:
    name = "iid"

    def __init__(self, length=64):
        self.length = length

    def fit(self, series, seed=0):
        self.x = np.asarray(series, dtype=float)
        return self

    def sample(self, n, rng):
        return self.x[rng.integers(0, len(self.x), (n, self.length))]


class StationaryBootstrap:
    name = "block"

    def __init__(self, length=64, mean_block=20):
        self.length = length
        self.mean_block = mean_block

    def fit(self, series, seed=0):
        self.x = np.asarray(series, dtype=float)
        return self

    def indices(self, n, rng):
        N, L = len(self.x), self.length
        idx = np.empty((n, L), dtype=np.int64)
        idx[:, 0] = rng.integers(0, N, n)
        restart = rng.random((n, L)) < 1.0 / self.mean_block
        fresh = rng.integers(0, N, (n, L))
        for t in range(1, L):
            idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % N)
        return idx

    def sample(self, n, rng):
        return self.x[self.indices(n, rng)]
