import numpy as np
import pytest
import torch

from mktgen.signature import (exp_tensor_levels, lead_lag, np_window_features, sig_dim, signature,
                              signature_levels, time_augment)



@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_straight_line_is_tensor_exponential():
    D = np.array([0.3, -1.2, 0.7])
    path = torch.tensor(np.stack([np.zeros(3), D]))[None]
    s = signature(path, 4)[0].numpy()
    np.testing.assert_allclose(s, np.concatenate(exp_tensor_levels(D, 4)), atol=1e-12)


def test_reparametrisation_invariance():
    # splitting a straight segment into pieces does not change the signature
    D = torch.tensor([0.5, 2.0])
    p1 = torch.stack([torch.zeros(2), D])[None]
    p2 = torch.stack([torch.zeros(2), 0.2 * D, 0.7 * D, D])[None]
    torch.testing.assert_close(signature(p1, 4), signature(p2, 4))


def test_chen_identity():
    rng = np.random.default_rng(0)
    p = torch.tensor(np.cumsum(rng.normal(size=(1, 9, 2)), 1))
    d, depth = 2, 3
    a = signature_levels(signature(p[:, :5], depth)[0], d, depth)
    b = signature_levels(signature(p[:, 4:], depth)[0], d, depth)
    whole = signature_levels(signature(p, depth)[0], d, depth)
    # level 2 of the concatenation: a2 + a1 (x) b1 + b2
    np.testing.assert_allclose(whole[1], a[1] + torch.outer(a[0], b[0]).ravel() + b[1], atol=1e-12)
    np.testing.assert_allclose(whole[0], a[0] + b[0], atol=1e-12)


def test_level_two_antisymmetric_part_is_levy_area():
    # unit square traversed anticlockwise: signed area 1
    sq = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]])[None]
    s2 = signature_levels(signature(sq, 2)[0], 2, 2)[1].reshape(2, 2)
    assert abs(0.5 * (s2[0, 1] - s2[1, 0]) - 1.0) < 1e-12


def test_lead_lag_area_is_half_quadratic_variation():
    rng = np.random.default_rng(1)
    x = torch.tensor(np.cumsum(rng.normal(size=40)))[None, :, None]
    s2 = signature_levels(signature(lead_lag(x), 2)[0], 2, 2)[1].reshape(2, 2)
    qv = float(((x[0, 1:] - x[0, :-1]) ** 2).sum())
    assert abs(float(s2[0, 1] - s2[1, 0]) / 2 - qv / 2) < 1e-9


def test_matches_iisignature():
    iisig = pytest.importorskip("iisignature")
    rng = np.random.default_rng(2)
    p = rng.normal(size=(4, 15, 3))
    ours = signature(torch.tensor(p), 4).numpy()
    ref = np.stack([iisig.sig(x, 4) for x in p])
    np.testing.assert_allclose(ours, ref, rtol=1e-10, atol=1e-12)


def test_feature_map_shape_and_gradients():
    r = torch.randn(5, 64, requires_grad=True)
    from mktgen.signature import window_features

    f = window_features(r, 8.0)
    assert f.shape == (5, sig_dim(3, 4)) == (5, 120)
    f.sum().backward()
    assert torch.isfinite(r.grad).all() and r.grad.abs().sum() > 0
    assert np_window_features(np.zeros((2, 64)), 1.0).shape == (2, 120)
    assert time_augment(torch.zeros(2, 7, 1)).shape == (2, 7, 2)
