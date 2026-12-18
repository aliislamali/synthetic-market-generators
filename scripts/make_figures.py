"""Figures for the README, from results/results.json."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mktgen.report import LABEL  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
outdir = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(outdir, exist_ok=True)
res = json.load(open(src))
R = [r for r in res["results"] if r.get("kind") != "curve"]
curves = [r for r in res["results"] if r.get("kind") == "curve"]
ref = res["reference"]

C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac",
         green="#008a17", violet="#6a4ce2", ink="#191919", grey="#666666")
GEN_COL = dict(truth=C["ink"], historical=C["blue"], iid=C["orange"], block=C["aqua"], garch=C["yellow"],
               ddpm=C["magenta"], sigsde=C["green"])
SIZE_COL = {"5y": C["blue"], "20y": C["orange"], "inf": C["violet"]}
SIZE_NAME = {"5y": "5 years", "20y": "20 years", "inf": "unlimited data"}
GENS = ["truth", "historical", "iid", "block", "garch", "ddpm", "sigsde"]
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": C["ink"], "xtick.color": C["grey"],
                     "ytick.color": C["grey"], "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "legend.frameon": False, "figure.dpi": 130, "lines.linewidth": 2})


def get(gen, size, seed=None):
    out = [r for r in R if r["gen"] == gen and (r["size"] == size or gen == "truth" and r["size"] == "20y")]
    if seed is not None:
        out = [r for r in out if r["seed"] == seed]
    return out


def save(fig, name):
    fig.savefig(os.path.join(outdir, name), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 1. example paths
fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True, sharey=True)
for ax, g in zip(axes.ravel(), GENS + ["ddpm_inf"]):
    name, size = (g, "20y") if g != "ddpm_inf" else ("ddpm", "inf")
    rr = get(name, size, 0)
    if not rr or "examples" not in rr[0]:
        ax.set_visible(False)
        continue
    X = np.array(rr[0]["examples"])
    P = 100 * np.exp(np.concatenate([np.zeros((len(X), 1)), np.cumsum(X, 1)], 1))
    ax.plot(P.T, color=GEN_COL[name], lw=1.0, alpha=0.8)
    title = LABEL[name] + ("\n(unlimited data)" if size == "inf" else "")
    ax.set_title(title, fontsize=9.5, color=C["ink"])
for ax in axes[1]:
    ax.set_xlabel("trading day")
for ax in axes[:, 0]:
    ax.set_ylabel("price (start = 100)")
fig.suptitle("Twelve 64-day windows from each generator (fitted on one 20-year history, seed 0)",
             fontsize=11, color=C["ink"])
fig.tight_layout()
save(fig, "examples.png")

# ------------------------------------------------------------------ 2. stylised facts
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
lags_a, lags_l = np.arange(1, 21), np.arange(1, 11)
probs = ((np.arange(2000) + 0.5) / 2000)[::20]
for g in GENS[1:]:
    rr = get(g, "20y", 0)
    if not rr or "curves" not in rr[0]:
        continue
    cv = rr[0]["curves"]
    ls = "-" if g in ("ddpm", "sigsde", "garch") else "--"
    axes[0].plot(lags_a, cv["acf_abs"], color=GEN_COL[g], ls=ls, lw=1.6, label=LABEL[g])
    axes[1].plot(lags_l, cv["leverage"], color=GEN_COL[g], ls=ls, lw=1.6)
    q = np.array(cv["q_daily"]) / ref["std"]
    axes[2].plot(probs[probs < 0.2], q[probs < 0.2], color=GEN_COL[g], ls=ls, lw=1.6)
axes[0].plot(lags_a, ref["acf_abs"], color=C["ink"], lw=3, label="true process")
axes[1].plot(lags_l, ref["leverage"], color=C["ink"], lw=3)
qt = np.array(ref["q_daily"]) / ref["std"]
axes[2].plot(probs[probs < 0.2], qt[probs < 0.2], color=C["ink"], lw=3)
axes[0].set(title="volatility clustering: corr(|r_t|, |r_t+k|)", xlabel="lag k (days)")
axes[1].set(title="leverage: corr(r_t, r_t+k^2)", xlabel="lag k (days)")
axes[2].set(title="left tail of one-day returns", xlabel="probability", ylabel="quantile (true sd units)")
axes[2].set_xscale("log")
axes[0].axhline(0, color="#999999", lw=0.8)
axes[1].axhline(0, color="#999999", lw=0.8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
fig.suptitle("Stylised facts, 20-year history, seed 0 (dashed: resampling; solid: models)", fontsize=11)
fig.tight_layout()
save(fig, "stylised_facts.png")

# ------------------------------------------------------------------ 3. scorecard
metrics = [("acf_abs_rmse", "volatility-clustering error\n(RMSE of ACF of |r|, lags 1-20)"),
           ("disc_auc", "discriminator AUC\n(0.5 = indistinguishable)"),
           ("es975_err", "64-day ES 97.5% error\n(relative to truth)"),
           ("copy_rate", "copy rate\n(near-copies of training windows)")]
fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
ys = {g: i for i, g in enumerate(GENS[::-1])}
for ax, (m, title) in zip(axes, metrics):
    for k, size in enumerate(["5y", "20y", "inf"]):
        for g in GENS:
            rr = get(g, size)
            if not rr or (size == "inf" and g not in ("ddpm", "sigsde", "truth")):
                continue
            if g == "truth" and size != "20y":
                continue
            v = np.array([r["scores"][m] for r in rr])
            y = ys[g] + (k - 1) * 0.22
            col = C["ink"] if g == "truth" else SIZE_COL[size]
            ax.scatter(v, np.full(len(v), y), s=12, color=col, alpha=0.35, lw=0)
            ax.plot([v.mean()], [y], marker="o", ms=7, color=col, mec="white", mew=1.5,
                    label=SIZE_NAME[size] if (g == "ddpm" and m == metrics[0][0]) else None)
    ax.set_title(title, fontsize=9.5)
    if m == "disc_auc":
        ax.axvline(0.5, color="#999999", lw=0.8)
    if m == "es975_err":
        ax.axvline(0, color="#999999", lw=0.8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if m == "copy_rate":
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].set_yticks(list(ys.values()), [LABEL[g] for g in ys])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, title="training data", title_fontsize=9,
           bbox_to_anchor=(0.5, -0.13))
fig.suptitle("Scorecard: big dot = mean over seeds, small dots = seeds (black = the true process itself)",
             fontsize=11)
fig.tight_layout()
save(fig, "scorecard.png")

# ------------------------------------------------------------------ 4. luck of the history
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
for ax, size in zip(axes, ["5y", "20y"]):
    for g in GENS[1:]:
        rr = get(g, size)
        x = [r["train_vol_ratio"] for r in rr]
        y = [r["scores"]["es975_err"] for r in rr]
        ax.scatter(x, y, s=34, color=GEN_COL[g], label=LABEL[g], alpha=0.9, edgecolor="white", lw=0.8)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(1, color="#999999", lw=0.8)
    ax.set(xlabel="volatility of the training history / true volatility",
           title=f"{SIZE_NAME[size]} of history")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].set_ylabel("64-day ES 97.5% error")
axes[1].legend(fontsize=8, loc="upper left")
fig.suptitle("Generators inherit the luck of their one history (each dot: one generator on one seed)",
             fontsize=11)
fig.tight_layout()
save(fig, "history_luck.png")

# ------------------------------------------------------------------ 5. memorisation
if curves:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for c, col in zip(curves, [C["magenta"], C["violet"], C["aqua"]]):
        st = [r["step"] for r in c["rows"]]
        axes[0].semilogx(st, [r["copy_rate"] for r in c["rows"]], marker="o", ms=5, color=col,
                         label=f"seed {c['seed']}")
        axes[1].semilogx(st, [r["acf_abs_mean"] for r in c["rows"]], marker="o", ms=5, color=col)
        axes[1].axhline(c["train_acf_abs_mean"], color=col, ls=":", lw=1.2)
    axes[1].axhline(np.mean(ref["acf_abs"][:10]), color=C["ink"], lw=2, label="true process")
    axes[0].axhline(0.01, color="#999999", lw=0.8)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set(xlabel="training steps", title="diffusion model, 5 years: copy rate")
    axes[1].set(xlabel="training steps", title="mean ACF of |r|, lags 1-10\n(dotted: the training history)")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    for g in ["historical", "block", "garch", "ddpm", "sigsde"]:
        rr = get(g, "5y", 0)
        if rr and "curves" in rr[0]:
            q = np.array(rr[0]["curves"]["nn_gen"])
            axes[2].plot(q, np.linspace(0, 1, 101), color=GEN_COL[g], lw=1.6, label=LABEL[g])
    rr = get("truth", "5y", 0)
    if rr and "curves" in rr[0]:
        axes[2].plot(rr[0]["curves"]["nn_true"], np.linspace(0, 1, 101), color=C["ink"], lw=2.5,
                     label="fresh true windows")
    axes[2].set(xlabel="normalised distance to nearest training window", ylabel="cumulative fraction",
                title="how close is each sample to the training set? (5y, seed 0)", xlim=(0, 1.05))
    axes[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "memorisation.png")

# ------------------------------------------------------------------ 6. training losses
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, g in zip(axes, ["ddpm", "sigsde"]):
    for size in ["5y", "20y", "inf"]:
        rr = get(g, size, 0)
        if rr and "losses" in rr[0]:
            l = np.array(rr[0]["losses"])
            ax.plot(np.linspace(0, 1, len(l)), l, color=SIZE_COL[size], lw=1.2, label=SIZE_NAME[size])
    ax.set(title=f"{LABEL[g]}: training loss (seed 0)", xlabel="fraction of training")
    if g == "sigsde":
        ax.set_yscale("log")
    ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "training_losses.png")
print("figures written to", outdir)
