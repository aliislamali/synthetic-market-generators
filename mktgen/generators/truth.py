"""The true process as a 'generator': the floor every score is compared with."""
from __future__ import annotations

from ..market import TrueMarket


class TrueModel:
    name = "truth"

    def __init__(self, length=64, market=None):
        self.length = length
        self.market = market or TrueMarket()

    def fit(self, series, seed=0):
        return self

    def sample(self, n, rng):
        return self.market.reference_windows(n, self.length, rng)
