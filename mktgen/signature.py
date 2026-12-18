"""Path signatures, from scratch, in torch (so they can be differentiated through).

The signature of a path X: [0, T] -> R^d is the sequence of iterated integrals

    S(X)^{i1..ik} = int_{0<t1<...<tk<T} dX^{i1}_{t1} ... dX^{ik}_{tk},   k = 0, 1, 2, ...

Level 1 is the total increment, level 2 contains the signed (Levy) areas, higher levels
describe the order in which things happened. Two facts make signatures useful here:

* a path is determined by its signature (up to "tree-like" detours, removed by adding
  time as a channel), so the *expected* signature characterises the law of a random
  path -- comparing expected signatures compares distributions of whole paths;
* any continuous function of a path is approximately linear in its signature, the
  "universal non-linearity" -- so signatures are good generic features.

For a piecewise-linear path the signature is computed exactly with Chen's identity:
the signature of a concatenation is the tensor product of the signatures, and one
straight segment with increment D has signature exp(D) = (1, D, D^2/2!, D^3/3!, ...).
"""
from __future__ import annotations

import math

import numpy as np
import torch


def sig_dim(d, depth):
    """Number of signature terms of levels 1..depth for a d-dimensional path."""
    return sum(d ** k for k in range(1, depth + 1))


def _segment_exp(D, depth):
    """Levels 1..depth of exp(D) for increments D of shape (B, d)."""
    B = D.shape[0]
    out = [D]
    for k in range(2, depth + 1):
        out.append((out[-1][:, :, None] * D[:, None, :]).reshape(B, -1) / k)
    return out


def _chen(S, E, depth):
    """Tensor product of two truncated signatures given as lists of levels 1..depth."""
    B = S[0].shape[0]
    new = []
    for k in range(1, depth + 1):
        acc = S[k - 1] + E[k - 1]
        for j in range(1, k):
            acc = acc + (S[j - 1][:, :, None] * E[k - j - 1][:, None, :]).reshape(B, -1)
        new.append(acc)
    return new


def signature(path, depth):
    """Truncated signature (levels 1..depth, concatenated) of piecewise-linear paths.

    path: tensor (B, L, d) of L points. Returns (B, sig_dim(d, depth)).
    """
    path = torch.as_tensor(path)
    dX = path[:, 1:] - path[:, :-1]
    S = _segment_exp(dX[:, 0], depth)
    for t in range(1, dX.shape[1]):
        S = _chen(S, _segment_exp(dX[:, t], depth), depth)
    return torch.cat(S, dim=1)


def signature_levels(sig, d, depth):
    """Split a concatenated signature back into its levels."""
    out, i = [], 0
    for k in range(1, depth + 1):
        out.append(sig[..., i:i + d ** k])
        i += d ** k
    return out


def time_augment(path):
    """Add a time channel running from 0 to 1: (B, L, d) -> (B, L, d+1)."""
    B, L, _ = path.shape
    t = torch.linspace(0, 1, L, dtype=path.dtype, device=path.device)
    return torch.cat([t.expand(B, L)[..., None], path], dim=-1)


def lead_lag(path):
    """Lead-lag transform (B, L, d) -> (B, 2L-1, 2d).

    The lead component moves first, then the lag catches up. The level-2 area between
    lead and lag equals half the quadratic variation of the path, so the signature of
    the lead-lag path "sees" realised volatility, which a plain signature does not.
    """
    rep = torch.repeat_interleave(path, 2, dim=1)
    lead = rep[:, 1:]
    lag = rep[:, :-1]
    return torch.cat([lead, lag], dim=-1)


def returns_to_path(r, scale):
    """Windows of returns (B, L) -> cumulative log-price paths (B, L+1, 1) from 0,
    divided by `scale` (use the return standard deviation times sqrt(L))."""
    r = torch.as_tensor(r)
    z = torch.zeros(r.shape[0], 1, dtype=r.dtype, device=r.device)
    return (torch.cat([z, torch.cumsum(r, dim=1)], dim=1) / scale)[..., None]


def window_features(r, scale, depth=4):
    """The feature map used throughout: signature of time + lead-lag log-price path.

    3 channels, so depth 4 gives 3 + 9 + 27 + 81 = 120 features.
    """
    p = lead_lag(returns_to_path(r, scale))
    return signature(time_augment(p), depth)


def np_window_features(r, scale, depth=4, batch=4096):
    """numpy convenience wrapper around `window_features` (float64)."""
    r = np.asarray(r, dtype=np.float64)
    with torch.no_grad():
        out = [window_features(torch.from_numpy(r[i:i + batch]), scale, depth).numpy()
               for i in range(0, len(r), batch)]
    return np.concatenate(out) if out else np.zeros((0, sig_dim(3, depth)))


def exp_tensor_levels(D, depth):
    """exp(D) levels for a single vector D (numpy), used in tests."""
    D = np.asarray(D, dtype=float)
    out, cur = [], np.ones(())
    for k in range(1, depth + 1):
        cur = np.multiply.outer(cur, D)
        out.append(cur.ravel() / math.factorial(k))
    return out
