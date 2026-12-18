import numpy as np
import pytest
import torch

from mktgen.generators import NAMES, make
from mktgen.generators.bootstrap import StationaryBootstrap
from mktgen.generators.ddpm import DDPM, Denoiser
from mktgen.generators.garch import fit_gjr_garch_t, simulate_gjr
from mktgen.market import TrueMarket


@pytest.fixture(scope="module")
def hist():
    return TrueMarket().simulate(1500, np.random.default_rng(0))


@pytest.mark.parametrize("name", ["truth", "historical", "iid", "block", "garch"])
def test_classic_generators_shapes(name, hist):
    g = make(name, length=32).fit(hist)
    x = g.sample(50, np.random.default_rng(1))
    assert x.shape == (50, 32) and np.isfinite(x).all()


def test_historical_windows_are_verbatim(hist):
    x = make("historical", length=16).fit(hist).sample(5, np.random.default_rng(2))
    for w in x:
        i = np.where(hist == w[0])[0][0]
        np.testing.assert_array_equal(hist[i:i + 16], w)


def test_stationary_bootstrap_blocks():
    g = StationaryBootstrap(length=200, mean_block=10).fit(np.arange(1000.0))
    idx = g.indices(400, np.random.default_rng(3))
    jumps = np.diff(idx, axis=1) != 1
    # restarts happen with probability 1/mean_block (wrap-around 999 -> 0 is a step of -999)
    assert abs(jumps.mean() - 0.1) < 0.01


def test_garch_recovers_parameters():
    p = dict(mu=3e-4, omega=2e-6, alpha=0.04, gamma=0.08, beta=0.88, nu=6.0)
    r = simulate_gjr(p, 1, 20000, np.random.default_rng(4))[0]
    q, _ = fit_gjr_garch_t(r)
    assert abs(q["alpha"] + q["gamma"] / 2 + q["beta"] - 0.96) < 0.01
    assert abs(q["gamma"] - 0.08) < 0.03 and abs(q["nu"] - 6) < 1.2


def test_garch_matches_arch_package():
    arch = pytest.importorskip("arch")
    r = TrueMarket().simulate(3000, np.random.default_rng(5))
    q, _ = fit_gjr_garch_t(r)
    a = arch.arch_model(100 * r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t",
                        rescale=False).fit(disp="off").params
    assert abs(q["beta"] - a["beta[1]"]) < 0.01
    assert abs(q["gamma"] - a["gamma[1]"]) < 0.01
    assert abs(q["nu"] - a["nu"]) < 0.3
    assert abs(q["omega"] * 1e4 / a["omega"] - 1) < 0.1


def test_ddpm_sampler_is_right_with_the_exact_denoiser():
    """For Gaussian data N(0, s^2 I) the optimal noise predictor is known in closed form.
    With it, ancestral sampling must give back the right scale (up to the small
    under-dispersion of a 100-step sampler, which ignores the posterior variance of x_0)."""
    g = DDPM(K=100)
    g.mu, g.sd = 0.0, 1.0
    for s in (0.5, 2.0):
        class Exact(torch.nn.Module):
            def forward(self, x, k):
                ab = g.abar[k][:, None]
                return (1 - ab).sqrt() * x / (ab * s * s + 1 - ab)

        x = g.sample(3000, np.random.default_rng(6), net=Exact())
        assert abs(x.std() / s - 1) < 0.05
        assert abs(x.mean()) < 0.05 * s


def test_group_norm_erases_window_volatility():
    """Why the denoiser has no normalisation layers: GroupNorm maps a quiet window and
    the same window five times louder to identical features."""
    h = torch.randn(4, 16, 64)
    gn = Denoiser(16, (1,), norm="group").blocks[0].n1
    torch.testing.assert_close(gn(h), gn(5 * h), atol=1e-4, rtol=1e-4)
    net = Denoiser(16, (1, 2), norm="none")
    torch.nn.init.normal_(net.out[-1].weight, std=0.1)
    x, k = torch.randn(4, 64), torch.full((4,), 10)
    assert not torch.allclose(net(5 * x, k), 5 * net(x, k), atol=1e-3)
    assert (net(5 * x, k) - net(x, k)).abs().mean() > 1e-3


def test_ddpm_and_sigsde_train_and_sample(hist):
    for name, kw in (("ddpm", dict(steps=30, batch=32)), ("sigsde", dict(steps=15, batch=32))):
        g = make(name, length=32, **kw).fit(hist, seed=0)
        x = g.sample(40, np.random.default_rng(7))
        assert x.shape == (40, 32) and np.isfinite(x).all()
        assert len(g.losses) == kw["steps"]
    g = make("sigsde", length=32, steps=60, batch=64, lr=1e-2).fit(hist, seed=0)
    assert np.mean(g.losses[-10:]) < np.mean(g.losses[:10])


def test_all_names_constructible():
    for n in NAMES:
        assert make(n).length == 64
