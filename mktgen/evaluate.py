"""Scores for a sample of generated windows, against the true process.

Every score is computed the same way for every generator, including the true process
itself ("truth"), whose scores show how much of each number is just sampling noise.

Groups of scores:

stylised facts   vol ratio, Wasserstein-1 distance of the one-day return distribution,
                 0.5% quantile ratio, autocorrelation of |r| (volatility clustering),
                 return-squared-return correlation (leverage), autocorrelation of r.
risk             64-day VaR 99% and ES 97.5% of the cumulative return, 95% quantile of
                 the maximum drawdown, distribution of realised volatility.
whole-path       signature MMD with a permutation p-value, and the test AUC of a
                 classifier trained to tell generated from true windows (0.5 = cannot).
memorisation     how often a generated window is (almost) a copy of a training window.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import mmd as mmdlib
from .signature import np_window_features

ACF_LAGS = np.arange(1, 21)
LEV_LAGS = np.arange(1, 11)
RET_LAGS = np.arange(1, 6)
PROBS = (np.arange(2000) + 0.5) / 2000


# ----------------------------------------------------------------------------- statistics
def pooled_corr(a, b, lags):
    """corr(a_t, b_{t+k}) for windows (n, L), pooling all pairs inside the windows.

    Means and variances are pooled over all entries, so short windows do not bias the
    estimate towards zero the way per-window demeaning would.
    """
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    return np.array([np.mean(a[:, :-k] * b[:, k:]) for k in lags])


def acf_abs(x, lags=ACF_LAGS):
    return pooled_corr(np.abs(x), np.abs(x), lags)


def leverage(x, lags=LEV_LAGS):
    return pooled_corr(x, x ** 2, lags)


def acf(x, lags=RET_LAGS):
    return pooled_corr(x, x, lags)


def max_drawdown(x):
    """Largest peak-to-trough fall of the cumulative log-price over each window."""
    c = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, 1)], 1)
    return np.max(np.maximum.accumulate(c, 1) - c, 1)


def var_es(loss, var_level=0.99, es_level=0.975):
    var = np.quantile(loss, var_level)
    q = np.quantile(loss, es_level)
    return float(var), float(loss[loss >= q].mean())


def window_stats(x):
    loss = -x.sum(1)
    var99, es975 = var_es(loss)
    return dict(var99=var99, es975=es975, mdd95=float(np.quantile(max_drawdown(x), 0.95)),
                rv=np.sqrt(252 * np.mean(x ** 2, 1)))


# ----------------------------------------------------------------------------- reference
@dataclass
class Reference:
    """Statistics of the true process from a very large sample of windows."""
    std: float
    q_daily: np.ndarray
    acf_abs: np.ndarray
    leverage: np.ndarray
    acf: np.ndarray
    var99: float
    es975: float
    mdd95: float
    rv_q: np.ndarray
    bw: list

    @classmethod
    def from_windows(cls, X, rng):
        ws = window_stats(X)
        F = np_window_features(X, X.std() * np.sqrt(X.shape[1]))
        med = mmdlib.median_bandwidth(F, rng=rng)
        return cls(std=float(X.std()), q_daily=np.quantile(X.ravel(), PROBS), acf_abs=acf_abs(X),
                   leverage=leverage(X), acf=acf(X), var99=ws["var99"], es975=ws["es975"],
                   mdd95=ws["mdd95"], rv_q=np.quantile(ws["rv"], PROBS), bw=[0.25 * med, med, 4 * med])

    @property
    def feat_scale(self):
        return self.std * np.sqrt(64)


def w1_quantiles(x, q_ref):
    """Wasserstein-1 distance between a sample and a law given by its quantiles at PROBS."""
    return float(np.mean(np.abs(np.quantile(x, PROBS) - q_ref)))


# ----------------------------------------------------------------------------- memorisation
def nn_relative_distance(G, W, chunk=1000):
    """For each row g of G: min over training windows w of |g - w|^2 / (|g|^2 + |w|^2).

    About 1 for a window unrelated to all training windows (whatever its volatility),
    0 for an exact copy, so loud and quiet windows are judged on the same scale.
    """
    W2 = (W * W).sum(1)
    out = np.empty(len(G))
    for i in range(0, len(G), chunk):
        g = G[i:i + chunk]
        g2 = (g * g).sum(1)[:, None]
        tot = g2 + W2[None, :]
        out[i:i + chunk] = np.min((tot - 2 * g @ W.T) / tot, axis=1)
    return out


def memorisation(G, T, W):
    """Copy rate and median nearest-neighbour ratio.

    G generated windows, T fresh true windows, W training windows (all same units).
    A generated window counts as a copy when its normalised distance to the nearest
    training window is below the 1% quantile of the same distance for fresh true
    windows, so a generator that does not copy has a copy rate of about 1%.
    """
    dG, dT = nn_relative_distance(G, W), nn_relative_distance(T, W)
    thr = np.quantile(dT, 0.01)
    return dict(copy_rate=float(np.mean(dG < thr)), nn_ratio=float(np.median(dG) / np.median(dT)),
                nn_gen=dG, nn_true=dT)


# ----------------------------------------------------------------------------- discriminator
def _disc_features(X, scale):
    F = np_window_features(X, scale)
    a = np.abs(X)
    extra = np.stack([X.std(1), a.max(1), np.mean(a[:, 1:] * a[:, :-1], 1), np.mean(X ** 4, 1)], 1)
    return np.concatenate([F, extra / scale], 1)


def discriminative_auc(G, T, scale, seed=0):
    """Test AUC of a gradient-boosting classifier telling generated (G) from true (T)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits

    n = min(len(G), len(T))
    n_tr = int(0.6 * n)
    Xg, Xt = _disc_features(G[:n], scale), _disc_features(T[:n], scale)
    Xtr = np.concatenate([Xg[:n_tr], Xt[:n_tr]])
    ytr = np.r_[np.ones(n_tr), np.zeros(n_tr)]
    Xte = np.concatenate([Xg[n_tr:], Xt[n_tr:]])
    yte = np.r_[np.ones(n - n_tr), np.zeros(n - n_tr)]
    with threadpool_limits(1):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=True,
                                             validation_fraction=0.2, random_state=seed)
        clf.fit(Xtr, ytr)
        return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


# ----------------------------------------------------------------------------- everything
def score(G, ref: Reference, T, W_train, rng, n_mmd=1000, n_perm=100):
    """All scores of generated windows G. T: fresh true windows (test), W_train: the
    training windows the generator saw. Returns (scalar scores, curves for plots)."""
    G = np.asarray(G, dtype=float)
    s = ref.std
    ws = window_stats(G)
    a, l, c = acf_abs(G), leverage(G), acf(G)
    out = dict(
        vol_ratio=float(G.std() / s),
        w1_daily=w1_quantiles(G.ravel(), ref.q_daily) / s,
        q005_ratio=float(np.quantile(G.ravel(), 0.005) / np.interp(0.005, PROBS, ref.q_daily)),
        acf_abs_rmse=float(np.sqrt(np.mean((a - ref.acf_abs) ** 2))),
        leverage_rmse=float(np.sqrt(np.mean((l - ref.leverage) ** 2))),
        acf_rmse=float(np.sqrt(np.mean((c - ref.acf) ** 2))),
        var99_err=ws["var99"] / ref.var99 - 1,
        es975_err=ws["es975"] / ref.es975 - 1,
        mdd95_err=ws["mdd95"] / ref.mdd95 - 1,
        rv_w1=float(np.mean(np.abs(np.quantile(ws["rv"], PROBS) - ref.rv_q)) / np.mean(ref.rv_q)),
    )
    FG = np_window_features(G[:2 * n_mmd], ref.feat_scale)
    FT = np_window_features(T[:2 * n_mmd], ref.feat_scale)
    out["sig_mmd"] = mmdlib.mmd2(FG, FT, ref.bw)
    _, out["mmd_pvalue"] = mmdlib.permutation_test(FG[:n_mmd], FT[:n_mmd], ref.bw, n_perm=n_perm, rng=rng)
    out["disc_auc"] = discriminative_auc(G, T, ref.feat_scale, seed=int(rng.integers(1000)))
    mem = memorisation(G[:2000] / s, T[:2000] / s, W_train / s)
    out["copy_rate"], out["nn_ratio"] = mem["copy_rate"], mem["nn_ratio"]
    curves = dict(acf_abs=a.tolist(), leverage=l.tolist(), acf=c.tolist(),
                  q_daily=np.quantile(G.ravel(), PROBS[::20]).tolist(),
                  nn_gen=np.quantile(mem["nn_gen"], np.linspace(0, 1, 101)).tolist(),
                  nn_true=np.quantile(mem["nn_true"], np.linspace(0, 1, 101)).tolist())
    return out, curves
