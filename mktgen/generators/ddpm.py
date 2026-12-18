"""A denoising diffusion probabilistic model (DDPM; Ho, Jain & Abbeel, 2020) for windows
of daily returns.

Idea in one paragraph. Take a real window x_0 (64 standardised returns) and destroy it
step by step with Gaussian noise: x_k = sqrt(abar_k) x_0 + sqrt(1 - abar_k) eps, until
at k = K it is pure N(0, I) noise. A network eps_theta(x_k, k) is trained to guess the
noise that was added, by plain least squares. Because guessing the noise is the same as
estimating the score grad log p_k(x_k), the network can run the destruction backwards:
start from pure noise and denoise for K steps. The output is a new window.

Nothing in the method knows about finance. Everything it produces it learned from the
training windows, and with one history of a few thousand overlapping windows there is
not much to learn from. The experiments measure exactly that, including how close the
samples are to copies of training windows.

Network: a 1-d convolutional residual net with dilations 1, 2, 4, 8, 16 (receptive field
covers the whole window), the diffusion step injected through a sinusoidal embedding.
Training uses an exponential moving average of the weights; sampling uses the EMA net.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from ..market import windows


def cosine_schedule(K, s=0.008):
    """abar_k for k = 0..K (Nichol & Dhariwal, 2021), with betas clipped at 0.999."""
    k = torch.arange(K + 1, dtype=torch.float64)
    f = torch.cos((k / K + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    beta = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    abar = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - beta, 0)])
    return beta.float(), abar.float()


def step_embedding(k, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
    a = k.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


def _norm(kind, ch):
    # GroupNorm rescales every window to unit size, which deletes the one thing a
    # returns model most needs to know: how volatile this window is. Default: no norm.
    return nn.GroupNorm(8, ch) if kind == "group" else nn.Identity()


class ResBlock(nn.Module):
    def __init__(self, ch, dilation, emb, norm="none"):
        super().__init__()
        self.n1 = _norm(norm, ch)
        self.c1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.e = nn.Linear(emb, ch)
        self.n2 = _norm(norm, ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=1)

    def forward(self, x, e):
        h = self.c1(torch.nn.functional.silu(self.n1(x)))
        h = h + self.e(e)[:, :, None]
        h = self.c2(torch.nn.functional.silu(self.n2(h)))
        return (x + h) * 0.7071


class Denoiser(nn.Module):
    def __init__(self, ch=32, dilations=(1, 2, 4, 8, 16), emb=64, norm="none"):
        super().__init__()
        self.emb = emb
        self.inp = nn.Conv1d(1, ch, 3, padding=1)
        self.mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.blocks = nn.ModuleList([ResBlock(ch, d, emb, norm) for d in dilations])
        self.out = nn.Sequential(_norm(norm, ch), nn.SiLU(), nn.Conv1d(ch, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, k):
        e = self.mlp(step_embedding(k, self.emb))
        h = self.inp(x[:, None, :])
        for b in self.blocks:
            h = b(h, e)
        return self.out(h)[:, 0, :]


class DDPM:
    name = "ddpm"

    def __init__(self, length=64, K=100, steps=2500, batch=256, lr=1e-3, ema=0.999,
                 channels=32, checkpoints=(), pred="eps", transform=None, norm="none"):
        self.pred, self.transform, self.norm = pred, transform, norm
        self.length, self.K, self.steps, self.batch = length, K, steps, batch
        self.lr, self.ema_decay, self.channels = lr, ema, channels
        self.checkpoints = tuple(checkpoints)   # training steps at which to keep EMA copies
        self.beta, self.abar = cosine_schedule(K)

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
        W = torch.tensor(self._fwd((W - self.mu) / self.sd), dtype=torch.float32)
        net = Denoiser(self.channels, norm=self.norm)
        ema = copy.deepcopy(net).requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.steps,
                                                    pct_start=0.05)
        self.losses, self.snapshots = [], {}
        for it in range(1, self.steps + 1):
            x0 = W[torch.from_numpy(rng.integers(0, len(W), self.batch))]
            k = torch.randint(1, self.K + 1, (self.batch,))
            eps = torch.randn_like(x0)
            ab = self.abar[k][:, None]
            xk = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
            target = eps if self.pred == "eps" else ab.sqrt() * eps - (1 - ab).sqrt() * x0
            loss = ((net(xk, k) - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                d = min(self.ema_decay, (1 + it) / (10 + it))
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(d).add_(pn, alpha=1 - d)
            self.losses.append(loss.item())
            if it in self.checkpoints:
                self.snapshots[it] = copy.deepcopy(ema)
        self.net = ema
        return self

    @torch.no_grad()
    def _sample_std(self, net, n, gen):
        """Ancestral sampling, standardised units."""
        x = torch.randn(n, self.length, generator=gen)
        for k in range(self.K, 0, -1):
            kk = torch.full((n,), k, dtype=torch.long)
            b, ab, ab_prev = self.beta[k - 1], self.abar[k], self.abar[k - 1]
            out = net(x, kk)
            if self.pred == "eps":
                x0 = (x - (1 - ab).sqrt() * out) / ab.sqrt()
            else:   # v-prediction: v = sqrt(abar) eps - sqrt(1 - abar) x0
                x0 = ab.sqrt() * x - (1 - ab).sqrt() * out
            # posterior mean of x_{k-1} given x_k and the predicted x_0 (clipped for stability)
            x0 = x0.clamp(-20, 20)
            mean = (ab_prev.sqrt() * b / (1 - ab)) * x0 + ((1 - b).sqrt() * (1 - ab_prev) / (1 - ab)) * x
            if k > 1:
                var = b * (1 - ab_prev) / (1 - ab)
                x = mean + var.sqrt() * torch.randn(n, self.length, generator=gen)
            else:
                x = mean
        return x

    def sample(self, n, rng, net=None, chunk=2000):
        gen = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        net = net or self.net
        out = [self._sample_std(net, min(chunk, n - i), gen) for i in range(0, n, chunk)]
        return self._inv(torch.cat(out).numpy().astype(float)) * self.sd + self.mu

    def _fwd(self, z):
        return np.arcsinh(z) if self.transform == "asinh" else z

    def _inv(self, y):
        return np.sinh(y) if self.transform == "asinh" else y

    def sample_snapshot(self, step, n, rng):
        return self.sample(n, rng, net=self.snapshots[step])
