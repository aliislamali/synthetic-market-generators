import numpy as np

from mktgen.market import TrueMarket, unit_t, windows


def test_unit_t_has_unit_variance():
    z = unit_t(np.random.default_rng(0), 5.0, 2_000_000)
    assert abs(z.var() - 1) < 0.02


def test_regime_frequency_and_volatility():
    m = TrueMarket()
    r, s = m.simulate_many(200, 2000, np.random.default_rng(1))
    assert abs(s.mean() - m.stress_fraction) < 0.02
    calm, stress = r[s == 0].std(), r[s == 1].std()
    assert stress > 2 * calm
    # annualised volatility in a sensible equity-like range
    assert 0.12 < r.std() * np.sqrt(252) < 0.25


def test_stylised_facts_present():
    r, _ = TrueMarket().simulate_many(100, 3000, np.random.default_rng(2))
    x = r - r.mean()
    a = np.abs(x) - np.abs(x).mean()
    acf_abs = np.mean(a[:, 1:] * a[:, :-1]) / a.var()
    acf_r = np.mean(x[:, 1:] * x[:, :-1]) / x.var()
    lev = np.mean(x[:, :-1] * (x[:, 1:] ** 2 - np.mean(x ** 2)))
    kurt = np.mean(x ** 4) / x.var() ** 2 - 3
    assert acf_abs > 0.15          # volatility clustering
    assert abs(acf_r) < 0.03       # (almost) no linear predictability
    assert lev < 0                 # falls raise future volatility
    assert kurt > 3                # fat tails


def test_reproducible_and_windows():
    m = TrueMarket()
    a = m.simulate(500, np.random.default_rng(3))
    b = m.simulate(500, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
    w = windows(a, 64)
    assert w.shape == (437, 64)
    np.testing.assert_array_equal(w[10], a[10:74])
    assert m.reference_windows(10, 64, np.random.default_rng(0)).shape == (10, 64)
