"""A neural SDE market generator trained by signature-MMD
(in the spirit of Buehler et al., 2020, "A data-driven market simulator for small data
environments", and Kidger et al., 2021, "Neural SDEs as infinite-dimensional GANs").

Generator (standardised units, one step = one day, i.e. an Euler scheme with dt = 1):

    h_0 = tanh(A z_0),                          z_0 ~ N(0, I)       latent initial state
    r_t = mu(h_{t-1}) + sigma(h_{t-1}) eps_t,   eps_t ~ N(0, 1)     drift + diffusion
    h_t = GRU([r_t, xi_t], h_{t-1}),            xi_t ~ N(0, I)      hidden state, own noise

mu and sigma are small networks. The hidden state can carry "volatility" and feed past
returns back into it, so the class contains GARCH-like models, regime switching (through
xi) and much more. It is trained without a discriminator: the loss is the MMD between
the signatures of generated and real windows. Because the expected signature
characterises the law of a path, driving the MMD to zero matches whole-path
distributions, not just one-day returns. No adversarial game, so training is stable.

Caveat that the README discusses: this generator is trained on the same kind of statistic
(signature MMD) that is one of the scores, so the other scores matter more for it.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .. import mmd as mmdlib
from ..market import windows
from ..signature import window_features


class SDENet(nn.Module):
    def __init__(self, hidden=32, latent=8, noise=3):
        super().__init__()
        self.hidden, self.latent, self.noise = hidden, latent, noise
        self.init = nn.Linear(latent, hidden)
        self.cell = nn.GRUCell(1 + noise, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, n, length, gen=None):
        z0 = torch.randn(n, self.latent, generator=gen)
        eps = torch.randn(n, length, generator=gen)
        xi = torch.randn(n, length, self.noise, generator=gen)
        h = torch.tanh(self.init(z0))
        out = []
        for t in range(length):
            m, s = self.head(h).unbind(-1)
            r = m + torch.nn.functional.softplus(s + 0.5413) * eps[:, t]   # softplus(0.5413) = 1
            # bounded dynamics: a day beyond 25 standard deviations is clipped. Without this,
            # the feedback r -> h -> sigma can run away and training occasionally hits NaN.
            r = 25.0 * torch.tanh(r / 25.0)
            out.append(r)
            h = self.cell(torch.cat([r[:, None], xi[:, t]], 1), h)
        return torch.stack(out, 1)


class SigMMDNeuralSDE:
    name = "sigsde"

    def __init__(self, length=64, steps=1500, batch=256, lr=3e-3, depth=4, hidden=32):
        self.length, self.steps, self.batch, self.lr = length, steps, batch, lr
        self.depth, self.hidden = depth, hidden

    def fit(self, series, seed=0):
        """Fit on one history of returns (all its overlapping windows)."""
        x = np.asarray(series, dtype=float)
        return self.fit_windows(windows(x, self.length), seed, mu=x.mean(), sd=x.std())

    def fit_windows(self, W, seed=0, mu=None, sd=None):
        """Fit on an explicit set of windows (n, length) of raw returns."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        W = np.asarray(W, dtype=float)
        self.mu = float(W.mean() if mu is None else mu)
        self.sd = float(W.std() if sd is None else sd)
        W = torch.tensor((W - self.mu) / self.sd, dtype=torch.float32)
        scale = float(np.sqrt(self.length))
        with torch.no_grad():
            F = window_features(W[torch.from_numpy(rng.choice(len(W), min(2000, len(W)), replace=False))],
                                scale, self.depth)
        med = mmdlib.median_bandwidth(F.numpy())
        bws = [0.25 * med, med, 4.0 * med]
        self.net = SDENet(self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        self.losses = []
        for _ in range(self.steps):
            real = W[torch.from_numpy(rng.integers(0, len(W), self.batch))]
            fake = self.net(self.batch, self.length)
            loss = mmdlib.mmd2(window_features(fake, scale, self.depth),
                               window_features(real, scale, self.depth), bws)
            opt.zero_grad()
            if not torch.isfinite(loss):      # skip a bad batch rather than poison the weights
                self.losses.append(float("nan"))
                sched.step()
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            sched.step()
            self.losses.append(loss.item())
        return self

    @torch.no_grad()
    def sample(self, n, rng):
        gen = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        return self.net(n, self.length, gen).numpy().astype(float) * self.sd + self.mu
