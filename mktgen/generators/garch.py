"""GJR-GARCH(1,1) with Student-t shocks, fitted by maximum likelihood.

The classical econometric generator. It is close to the true process but misspecified:
one regime instead of two, one shock distribution, one drift. Fitting:

    r_t = mu + e_t,   e_t = sqrt(h_t) z_t,   z_t ~ unit-variance Student-t(nu)
    h_t = omega + (alpha + gamma 1[e_{t-1} < 0]) e_{t-1}^2 + beta h_{t-1}

with h_1 set to the sample variance (the same convention as the `arch` package's
backcast is close enough for our sample sizes; the tests compare with `arch`).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special

from ..market import unit_t


def gjr_variance(e, omega, alpha, gamma, beta, h0):
    h = np.empty_like(e)
    h[0] = h0
    for t in range(1, len(e)):
        h[t] = omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * h[t - 1]
    return h


def t_loglik(e, h, nu):
    """Log-density of e_t given h_t under unit-variance Student-t(nu) shocks."""
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return c - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(e ** 2 / (h * (nu - 2)))


def fit_gjr_garch_t(r, h0=None):
    """MLE of (mu, omega, alpha, gamma, beta, nu). Returns (params dict, log-likelihood)."""
    r = np.asarray(r, dtype=float)
    s2 = r.var()
    h0 = s2 if h0 is None else h0

    def unpack(th):
        mu = th[0] * np.sqrt(s2)
        omega = np.exp(th[1]) * s2
        alpha, gamma, beta = th[2], th[3], th[4]
        nu = 2.05 + np.exp(th[5])
        return mu, omega, alpha, gamma, beta, nu

    def nll(th):
        mu, omega, alpha, gamma, beta, nu = unpack(th)
        if alpha < 0 or gamma < -alpha or beta < 0 or alpha + 0.5 * gamma + beta >= 0.9999:
            return 1e10
        e = r - mu
        h = gjr_variance(e, omega, alpha, gamma, beta, h0)
        return -np.sum(t_loglik(e, h, nu))

    best = None
    for start in ([0.0, np.log(0.02), 0.03, 0.08, 0.88, np.log(6.0)],
                  [0.0, np.log(0.10), 0.08, 0.05, 0.80, np.log(10.0)]):
        res = optimize.minimize(nll, start, method="Nelder-Mead",
                                options=dict(maxiter=6000, maxfev=6000, xatol=1e-7, fatol=1e-7))
        res = optimize.minimize(nll, res.x, method="Powell", options=dict(xtol=1e-7, ftol=1e-10))
        if best is None or res.fun < best.fun:
            best = res
    mu, omega, alpha, gamma, beta, nu = unpack(best.x)
    return dict(mu=mu, omega=omega, alpha=alpha, gamma=gamma, beta=beta, nu=nu), -best.fun


def simulate_gjr(p, n_paths, length, rng, burn=500):
    """Independent stationary windows from fitted parameters."""
    total = length + burn
    pers = p["alpha"] + 0.5 * p["gamma"] + p["beta"]
    h = np.full(n_paths, p["omega"] / (1 - pers))
    e = np.zeros(n_paths)
    z = unit_t(rng, p["nu"], (n_paths, total))
    out = np.empty((n_paths, total))
    for t in range(total):
        h = p["omega"] + (p["alpha"] + p["gamma"] * (e < 0)) * e ** 2 + p["beta"] * h
        e = np.sqrt(h) * z[:, t]
        out[:, t] = p["mu"] + e
    return out[:, burn:]


class GJRGarchT:
    name = "garch"

    def __init__(self, length=64):
        self.length = length

    def fit(self, series, seed=0):
        self.params, self.loglik = fit_gjr_garch_t(series)
        return self

    def sample(self, n, rng):
        return simulate_gjr(self.params, n, self.length, rng)
