import numpy as np

from mktgen import evaluate as ev
from mktgen.market import TrueMarket, windows


def test_pooled_acf_zero_for_iid_and_positive_for_market():
    rng = np.random.default_rng(0)
    assert np.all(np.abs(ev.acf_abs(rng.standard_t(5, (2000, 64)))) < 0.02)
    X = TrueMarket().reference_windows(3000, 64, rng)
    a = ev.acf_abs(X)
    assert a[0] > 0.15 and a[-1] > 0.08
    assert ev.leverage(X)[0] < -0.05


def test_drawdown_and_var_es():
    x = np.array([[0.1, -0.3, 0.1, -0.2, 0.5]])
    # cumulative: 0, .1, -.2, -.1, -.3, .2 ; peak .1 -> trough -.3
    assert abs(ev.max_drawdown(x)[0] - 0.4) < 1e-12
    loss = np.arange(1000.0)
    var, es = ev.var_es(loss)
    assert abs(var - 989.01) < 1e-6
    assert abs(es - np.mean(loss[loss >= np.quantile(loss, 0.975)])) < 1e-12


def test_memorisation_flags_copies_only():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(500, 64))
    T = rng.normal(size=(500, 64))
    copies = W[rng.integers(0, 500, 300)] + 0.01 * rng.normal(size=(300, 64))
    fresh_loud = 3.0 * rng.normal(size=(300, 64))     # louder, but unrelated
    assert ev.memorisation(copies, T, W)["copy_rate"] == 1.0
    m = ev.memorisation(fresh_loud, T, W)
    assert m["copy_rate"] < 0.05 and m["nn_ratio"] > 0.9


def test_discriminator_auc_near_half_for_same_law():
    rng = np.random.default_rng(2)
    a = ev.discriminative_auc(rng.normal(size=(800, 64)), rng.normal(size=(800, 64)), 8.0)
    b = ev.discriminative_auc(1.5 * rng.normal(size=(800, 64)), rng.normal(size=(800, 64)), 8.0)
    assert abs(a - 0.5) < 0.08 and b > 0.9


def test_truth_scores_near_floor():
    m = TrueMarket()
    rng = np.random.default_rng(3)
    ref = ev.Reference.from_windows(m.reference_windows(20000, 64, rng), rng)
    T = m.reference_windows(1500, 64, rng)
    G = m.reference_windows(1500, 64, rng)
    W = windows(m.simulate(1260, rng), 64)
    s, _ = ev.score(G, ref, T, W, rng, n_mmd=500, n_perm=30)
    assert abs(s["vol_ratio"] - 1) < 0.15
    assert s["disc_auc"] < 0.6
    assert s["copy_rate"] < 0.05
