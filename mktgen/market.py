"""The 'true' market: a regime-switching GJR-GARCH model with Student-t shocks.

Real returns are never available in unlimited supply, so we cannot tell whether a
generator learned the market or just the sample it was shown. Here the market is a
known stochastic process. A generator only ever sees one finite history (5 or 20
years of daily returns), but we can draw as many fresh windows from the true process
as we like and score the generator against them.

The process has the stylised facts that a market generator is supposed to reproduce:

* fat tails (Student-t shocks, plus volatility clustering on top of them);
* volatility clustering (GARCH persistence: |r| is autocorrelated for weeks);
* the leverage effect (GJR term: falls raise future volatility more than rises);
* calm and stressed regimes (a hidden Markov chain switches the GARCH parameters,
  the drift and the shock distribution); stress episodes are rare and last about
  a month and a half, so a short history may contain none at all;
* almost no linear autocorrelation of returns.

Recursion (s_t is the regime, z_t a unit-variance Student-t):

    r_t = mu_{s_t} + sqrt(h_t) z_t
    h_t = omega_{s_t} + (alpha_{s_t} + gamma_{s_t} 1[e_{t-1} < 0]) e_{t-1}^2 + beta_{s_t} h_{t-1}

with e_t = r_t - mu_{s_t}.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TRADING_DAYS = 252


def unit_t(rng, df, size):
    """Student-t draws rescaled to unit variance (df > 2)."""
    return rng.standard_t(df, size) * np.sqrt((df - 2.0) / df)


@dataclass(frozen=True)
class Regime:
    mu: float       # daily drift
    omega: float
    alpha: float
    gamma: float
    beta: float
    df: float

    @property
    def persistence(self):
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def uncond_var(self):
        return self.omega / (1.0 - self.persistence)


@dataclass(frozen=True)
class TrueMarket:
    calm: Regime = field(default_factory=lambda: Regime(
        mu=0.0005, omega=2.4e-6, alpha=0.03, gamma=0.06, beta=0.91, df=7.0))
    stress: Regime = field(default_factory=lambda: Regime(
        mu=-0.0015, omega=2.0e-5, alpha=0.05, gamma=0.10, beta=0.87, df=5.0))
    p_calm_stay: float = 0.998     # mean calm spell 500 days
    p_stress_stay: float = 0.98    # mean stress spell 50 days

    @property
    def stress_fraction(self):
        a, b = 1 - self.p_calm_stay, 1 - self.p_stress_stay
        return a / (a + b)

    def simulate(self, n, rng, burn=500, return_states=False):
        """One path of n daily log-returns (after `burn` days of burn-in).

        Vectorised over nothing on purpose: this is the reference implementation.
        Use `simulate_many` for large numbers of independent paths.
        """
        r, s = self.simulate_many(1, n, rng, burn=burn)
        return (r[0], s[0]) if return_states else r[0]

    def simulate_many(self, m, n, rng, burn=500):
        """m independent paths of length n, shape (m, n); also the regime paths."""
        R = (self.calm, self.stress)
        mu = np.array([g.mu for g in R])
        om = np.array([g.omega for g in R])
        al = np.array([g.alpha for g in R])
        ga = np.array([g.gamma for g in R])
        be = np.array([g.beta for g in R])
        df = np.array([g.df for g in R])
        stay = np.array([self.p_calm_stay, self.p_stress_stay])
        total = n + burn
        s = (rng.random(m) < self.stress_fraction).astype(int)
        h = np.array([R[k].uncond_var for k in s])
        e_prev = np.zeros(m)
        out = np.empty((m, total))
        states = np.empty((m, total), dtype=np.int8)
        u_switch = rng.random((m, total))
        z_calm = unit_t(rng, df[0], (m, total))
        z_str = unit_t(rng, df[1], (m, total))
        for t in range(total):
            if t > 0:
                s = np.where(u_switch[:, t] < stay[s], s, 1 - s)
            h = om[s] + (al[s] + ga[s] * (e_prev < 0)) * e_prev ** 2 + be[s] * h
            z = np.where(s == 0, z_calm[:, t], z_str[:, t])
            e = np.sqrt(h) * z
            out[:, t] = mu[s] + e
            states[:, t] = s
            e_prev = e
        return out[:, burn:], states[:, burn:]

    def reference_windows(self, n_windows, length, rng, per_path=1):
        """Independent windows drawn from the stationary process, shape (n, length).

        `per_path` > 1 takes several non-overlapping windows from each simulated path
        (they are then only approximately independent; 1 is exact).
        """
        m = int(np.ceil(n_windows / per_path))
        r, _ = self.simulate_many(m, length * per_path, rng)
        return r.reshape(m * per_path, length)[:n_windows]


def windows(series, length, stride=1):
    """All (overlapping) windows of a 1-d series, shape (n_windows, length)."""
    series = np.asarray(series)
    idx = np.arange(0, len(series) - length + 1, stride)[:, None] + np.arange(length)
    return series[idx]
