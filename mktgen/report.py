"""Tables (markdown) from results/results.json. Figures live in scripts/make_figures.py."""
from __future__ import annotations

import numpy as np

ORDER = ["truth", "historical", "iid", "block", "garch", "ddpm", "sigsde"]
LABEL = dict(truth="true process (floor)", historical="historical windows", iid="i.i.d. bootstrap",
             block="block bootstrap", garch="GJR-GARCH-t", ddpm="diffusion (DDPM)",
             sigsde="neural SDE (sig-MMD)")
SIZE_LABEL = {"5y": "5 years of history", "20y": "20 years of history",
              "inf": "unlimited data (200k fresh true windows)"}
COLS = [("vol_ratio", "vol ratio", "{:.2f}"), ("w1_daily", "W1 daily", "{:.3f}"),
        ("acf_abs_rmse", "ACF abs err", "{:.3f}"), ("leverage_rmse", "leverage err", "{:.3f}"),
        ("var99_err", "VaR99 err", "{:+.0%}"), ("es975_err", "ES97.5 err", "{:+.0%}"),
        ("sig_mmd", "sig-MMD", "{:.3f}"), ("reject", "MMD rejects", "{:.0%}"),
        ("disc_auc", "disc. AUC", "{:.2f}"), ("copy_rate", "copy rate", "{:.0%}")]


def table(results, size):
    rows = {}
    for r in results:
        if r.get("kind") == "curve":
            continue
        if r["size"] == size or (r["gen"] == "truth" and size == "inf" and r["size"] == "20y"):
            rows.setdefault(r["gen"], []).append(r["scores"])
    return rows


def agg(rows, key):
    if key == "reject":
        v = np.array([s["mmd_pvalue"] < 0.05 for s in rows], float)
    else:
        v = np.array([s[key] for s in rows], float)
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0


def summary_markdown(res):
    out = []
    results = res["results"]
    for size in ["5y", "20y", "inf"]:
        rows = table(results, size)
        if not rows:
            continue
        n = max(len(v) for v in rows.values())
        out.append(f"### {SIZE_LABEL[size]} ({n} seeds; mean, with the seed standard deviation for errors)\n")
        out.append("| generator | " + " | ".join(c[1] for c in COLS) + " |")
        out.append("|---|" + "---:|" * len(COLS))
        for g in ORDER:
            if g not in rows:
                continue
            cells = []
            for key, _, fmt in COLS:
                m, sd = agg(rows[g], key)
                cells.append(fmt.format(m))
            out.append(f"| {LABEL[g]} | " + " | ".join(cells) + " |")
        out.append("")
    curves = [r for r in results if r.get("kind") == "curve"]
    if curves:
        out.append("### Diffusion model on 5 years: snapshots during one long training run\n")
        out.append("| training steps | copy rate | NN distance ratio | vol ratio | mean ACF abs (lags 1-10) |")
        out.append("|---:|---:|---:|---:|---:|")
        steps = [row["step"] for row in curves[0]["rows"]]
        for i, st in enumerate(steps):
            vals = [np.mean([c["rows"][i][k] for c in curves]) for k in
                    ("copy_rate", "nn_ratio", "vol_ratio", "acf_abs_mean")]
            out.append(f"| {st} | {vals[0]:.1%} | {vals[1]:.2f} | {vals[2]:.2f} | {vals[3]:.3f} |")
        out.append(f"\nTraining data's own mean ACF abs: "
                   f"{np.mean([c['train_acf_abs_mean'] for c in curves]):.3f}; true process: "
                   f"{np.mean(res['reference']['acf_abs'][:10]):.3f}.\n")
    return "\n".join(out)
