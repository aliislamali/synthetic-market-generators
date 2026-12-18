"""Maximum mean discrepancy (MMD) with a Gaussian kernel on signature features.

MMD^2(P, Q) = E k(X, X') + E k(Y, Y') - 2 E k(X, Y), for X, X' ~ P and Y, Y' ~ Q.
With a characteristic kernel it is zero if and only if P = Q. Here X and Y are
*whole windows* (paths), embedded by their signature, so MMD compares distributions of
paths, not just of one-day returns. This is the "signature MMD" used both to train a
generator and as one of the scores.
"""
from __future__ import annotations

import numpy as np
import torch


def _sqdist(A, B):
    return (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T


def median_bandwidth(X, max_n=2000, rng=None):
    """Median heuristic: the median squared pairwise distance (numpy array input)."""
    X = np.asarray(X)
    if len(X) > max_n:
        rng = rng or np.random.default_rng(0)
        X = X[rng.choice(len(X), max_n, replace=False)]
    D = _sqdist(X, X)
    return float(np.median(D[np.triu_indices(len(X), 1)]))


def mmd2(X, Y, bw, unbiased=True):
    """Gaussian-kernel MMD^2 between samples X (n, p) and Y (m, p); torch or numpy.

    bw is the squared bandwidth (the kernel is exp(-|x-y|^2 / bw)). Can be a list, in
    which case the kernels are summed (a mixture of bandwidths).
    """
    is_np = isinstance(X, np.ndarray)
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    bws = bw if isinstance(bw, (list, tuple)) else [bw]
    Dxx, Dyy, Dxy = _sqdist(X, X), _sqdist(Y, Y), _sqdist(X, Y)
    Kxx = sum(torch.exp(-Dxx / b) for b in bws)
    Kyy = sum(torch.exp(-Dyy / b) for b in bws)
    Kxy = sum(torch.exp(-Dxy / b) for b in bws)
    n, m = X.shape[0], Y.shape[0]
    if unbiased:
        sxx = (Kxx.sum() - Kxx.diagonal().sum()) / (n * (n - 1))
        syy = (Kyy.sum() - Kyy.diagonal().sum()) / (m * (m - 1))
    else:
        sxx, syy = Kxx.mean(), Kyy.mean()
    out = sxx + syy - 2.0 * Kxy.mean()
    return float(out) if is_np else out


def permutation_test(X, Y, bw, n_perm=200, rng=None):
    """MMD^2 and its permutation p-value for H0: X and Y come from the same law."""
    rng = rng or np.random.default_rng(0)
    X, Y = np.asarray(X), np.asarray(Y)
    Z = np.concatenate([X, Y])
    n = len(X)
    # one kernel matrix, re-indexed for every permutation
    K = sum(np.exp(-_sqdist(Z, Z) / b) for b in (bw if isinstance(bw, (list, tuple)) else [bw]))
    np.fill_diagonal(K, np.nan)

    def stat(idx):
        a, b = idx[:n], idx[n:]
        return (np.nanmean(K[np.ix_(a, a)]) + np.nanmean(K[np.ix_(b, b)])
                - 2.0 * np.mean(K[np.ix_(a, b)]))

    base = np.arange(len(Z))
    obs = stat(base)
    null = np.array([stat(rng.permutation(len(Z))) for _ in range(n_perm)])
    return float(obs), float((1 + np.sum(null >= obs)) / (1 + n_perm))
