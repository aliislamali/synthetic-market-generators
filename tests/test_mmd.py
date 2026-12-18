import numpy as np

from mktgen import mmd


def test_unbiased_mmd_is_centred_under_null():
    rng = np.random.default_rng(0)
    vals = [mmd.mmd2(rng.normal(size=(100, 3)), rng.normal(size=(100, 3)), 3.0) for _ in range(200)]
    assert abs(np.mean(vals)) < 3 * np.std(vals) / np.sqrt(200)


def test_mmd_detects_a_variance_change():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(300, 2)), 1.5 * rng.normal(size=(300, 2))
    bw = mmd.median_bandwidth(X)
    stat, p = mmd.permutation_test(X, Y, bw, n_perm=100, rng=rng)
    assert stat > 0 and p < 0.05


def test_permutation_pvalue_not_small_under_null():
    rng = np.random.default_rng(2)
    ps = [mmd.permutation_test(rng.normal(size=(60, 2)), rng.normal(size=(60, 2)), 2.0, n_perm=50,
                               rng=rng)[1] for _ in range(40)]
    # p-values are roughly uniform: few rejections, mean near one half
    assert np.mean(np.array(ps) < 0.05) <= 0.15
    assert 0.3 < np.mean(ps) < 0.7


def test_torch_and_numpy_agree():
    import torch

    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(50, 4)), rng.normal(size=(40, 4)) + 0.3
    a = mmd.mmd2(X, Y, [1.0, 4.0])
    b = float(mmd.mmd2(torch.tensor(X), torch.tensor(Y), [1.0, 4.0]))
    assert abs(a - b) < 1e-12
