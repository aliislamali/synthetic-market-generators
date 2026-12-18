"""Market generators. Each one is fitted on a single history of daily returns and then
produces windows of `length` consecutive returns, shape (n, length).

    gen = make("ddpm", length=64)
    gen.fit(train_returns, seed=0)
    fake = gen.sample(4000, np.random.default_rng(1))
"""
from .bootstrap import HistoricalWindows, IIDBootstrap, StationaryBootstrap
from .garch import GJRGarchT
from .truth import TrueModel


def make(name, length=64, **kw):
    if name == "truth":
        return TrueModel(length=length, **kw)
    if name == "historical":
        return HistoricalWindows(length=length, **kw)
    if name == "iid":
        return IIDBootstrap(length=length, **kw)
    if name == "block":
        return StationaryBootstrap(length=length, **kw)
    if name == "garch":
        return GJRGarchT(length=length, **kw)
    if name == "ddpm":
        from .ddpm import DDPM

        return DDPM(length=length, **kw)
    if name == "sigsde":
        from .sigsde import SigMMDNeuralSDE

        return SigMMDNeuralSDE(length=length, **kw)
    raise ValueError(name)


NAMES = ["truth", "historical", "iid", "block", "garch", "ddpm", "sigsde"]
