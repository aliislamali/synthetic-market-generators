"""The experiments behind the README. Every number in results/ is produced here.

E1  scorecard: every generator, fitted on one history of 5 or 20 years, scored against
    the true process (stylised facts, tail risk, whole-path tests, memorisation).
E2  data or method? the two neural generators are also trained on 200,000 fresh windows
    from the true process ("unlimited data"), which separates what the method cannot do
    from what one history cannot teach it.
E3  memorisation over training time: the diffusion model on 5 years of data, with
    snapshots from 250 to 10,000 training steps.

Each task writes its result to a cache directory as soon as it finishes, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import evaluate as ev
from .generators import make
from .market import TrueMarket, windows

L = 64
SIZES = {"5y": 1260, "20y": 5040}
CLASSIC = ["historical", "iid", "block", "garch"]
NEURAL = ["ddpm", "sigsde"]
N_GEN = 4000
N_TEST = 4000
N_REF = 100_000
N_INF = 200_000
CURVE_STEPS = (250, 500, 1000, 2500, 5000, 10000)


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def history(seed, size):
    """The one history a generator is shown. 5y is the last 5 years of the 20y history."""
    r, s = TrueMarket().simulate(SIZES["20y"], np.random.default_rng(1000 + seed), return_states=True)
    n = SIZES[size]
    return r[-n:], s[-n:]


def test_windows(seed):
    return TrueMarket().reference_windows(N_TEST, L, np.random.default_rng(2000 + seed))


def reference(cache_dir):
    path = os.path.join(cache_dir, "reference.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    X = TrueMarket().reference_windows(N_REF, L, np.random.default_rng(99))
    ref = ev.Reference.from_windows(X, np.random.default_rng(0))
    with open(path, "wb") as f:
        pickle.dump(ref, f)
    return ref


def _gen_kwargs(name, quick):
    if not quick:
        return {}
    return dict(ddpm=dict(steps=60), sigsde=dict(steps=10)).get(name, {})


def task_score(args):
    """E1/E2: fit one generator on one history (or on unlimited data), score it."""
    gen_name, size, seed, ref, quick = args
    t0 = time.time()
    T = test_windows(seed)
    n_gen = 600 if quick else N_GEN
    g = make(gen_name, length=L, **_gen_kwargs(gen_name, quick))
    if size == "inf":
        n_inf = 5000 if quick else N_INF
        Wfit = TrueMarket().reference_windows(n_inf, L, np.random.default_rng(3000 + seed))
        g.fit_windows(Wfit, seed=seed)
        W, train_info = Wfit[:20000], dict(train_vol_ratio=1.0, train_stress=TrueMarket().stress_fraction)
    else:
        r, s = history(seed, size)
        g.fit(r, seed=seed)
        W = windows(r, L)
        train_info = dict(train_vol_ratio=float(r.std() / ref.std), train_stress=float(s.mean()))
    t_fit = time.time() - t0
    G = g.sample(n_gen, np.random.default_rng(4000 + seed))
    scores, curves = ev.score(G, ref, T[:n_gen], W, np.random.default_rng(5000 + seed),
                              n_mmd=min(1000, n_gen // 2), n_perm=20 if quick else 100)
    out = dict(gen=gen_name, size=size, seed=seed, fit_seconds=t_fit, seconds=time.time() - t0,
               scores=scores, **train_info)
    if seed == 0:
        out["curves"] = curves
        out["examples"] = G[:12].tolist()
    if hasattr(g, "losses"):
        out["losses"] = np.asarray(g.losses)[:: max(1, len(g.losses) // 250)].tolist()
    if gen_name == "garch":
        out["garch_params"] = {k: float(v) for k, v in g.params.items()}
    return out


def task_curve(args):
    """E3: one diffusion model trained for long, scored at several snapshots."""
    seed, size, ref, quick = args
    t0 = time.time()
    steps = (20, 40) if quick else CURVE_STEPS
    from .generators.ddpm import DDPM

    r, _ = history(seed, size)
    g = DDPM(length=L, steps=max(steps), checkpoints=steps).fit(r, seed=seed)
    T = test_windows(seed)
    W = windows(r, L)
    n = 600 if quick else 3000
    rows = []
    for st in steps:
        G = g.sample_snapshot(st, n, np.random.default_rng(6000 + st))
        mem = ev.memorisation(G[:2000] / ref.std, T[:2000] / ref.std, W / ref.std)
        a = ev.acf_abs(G)
        rows.append(dict(step=st, copy_rate=mem["copy_rate"], nn_ratio=mem["nn_ratio"],
                         vol_ratio=float(G.std() / r.std()),
                         acf_abs_mean=float(np.mean(a[:10])),
                         train_loss=float(np.mean(g.losses[max(0, st - 100):st]))))
    return dict(kind="curve", seed=seed, size=size, rows=rows, seconds=time.time() - t0,
                train_acf_abs_mean=float(np.mean(ev.acf_abs(W)[:10])))


def _key(task, args):
    if task == "score":
        return f"score_{args[0]}_{args[1]}_{args[2]}"
    return f"curve_{args[1]}_{args[0]}"


def run(seeds=range(5), workers=4, quick=False, cache_dir=None, curve_seeds=(0, 1)):
    t0 = time.time()
    cache_dir = cache_dir or os.path.join(".cache", "quick" if quick else "full")
    os.makedirs(cache_dir, exist_ok=True)
    ref = reference(cache_dir)
    tasks = []
    # slowest first, so the pool is not left waiting on one long job at the end
    for s in curve_seeds:
        tasks.append(("curve", (s, "5y", ref, quick)))
    for size in ["inf", "20y", "5y"]:
        for name in ["sigsde", "ddpm"]:
            for s in seeds:
                tasks.append(("score", (name, size, s, ref, quick)))
    for size in ["20y", "5y"]:
        for name in ["truth"] + CLASSIC:
            for s in seeds:
                tasks.append(("score", (name, size, s, ref, quick)))
    results, todo = [], []
    for task, args in tasks:
        p = os.path.join(cache_dir, _key(task, args) + ".json")
        if os.path.exists(p):
            with open(p) as f:
                results.append(json.load(f))
        else:
            todo.append((task, args, p))
    print(f"{len(results)} cached, {len(todo)} to run", flush=True)
    fns = dict(score=task_score, curve=task_curve)
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        futs = {ex.submit(fns[t], a): (t, a, p) for t, a, p in todo}
        for fut in as_completed(futs):
            t, a, p = futs[fut]
            res = fut.result()
            with open(p, "w") as f:
                json.dump(res, f)
            results.append(res)
            print(f"[{time.time() - t0:7.0f}s] {_key(t, a)} done in {res['seconds']:.0f}s", flush=True)
    ref_summary = dict(std=ref.std, var99=ref.var99, es975=ref.es975, mdd95=ref.mdd95,
                       acf_abs=ref.acf_abs.tolist(), leverage=ref.leverage.tolist(), acf=ref.acf.tolist(),
                       q_daily=ref.q_daily[::20].tolist())
    return dict(results=results, reference=ref_summary, seeds=list(seeds), quick=quick,
                elapsed_seconds=time.time() - t0, window=L, sizes=SIZES)
