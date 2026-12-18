# Can a diffusion model fake the stock market?

[![tests](https://github.com/aliislamali/synthetic-market-generators/actions/workflows/ci.yml/badge.svg)](https://github.com/aliislamali/synthetic-market-generators/actions/workflows/ci.yml)

**Market generators** are models that learn from one history of prices and then produce
as many new, realistic-looking scenarios as you like, for risk management, stress
testing and training trading or hedging models on more data than history provides.
Deep generative models (GANs, diffusion models, neural SDEs) are the fashionable way to
build them. Their papers usually show that the fake paths "look real".

That is hard to judge on real data, because nobody knows what the market *could* have
done. This repo builds a market whose true law is known (a regime-switching GARCH with
fat tails, volatility clustering, the leverage effect and rare crises), shows each
generator **one** history of 5 or 20 years, as in real life, and then scores the
generated paths against unlimited fresh paths from the truth. It compares a
**diffusion model** (DDPM), a **neural SDE trained with signature MMD**, a fitted
**GJR-GARCH**, and three **bootstraps**, with path signatures, MMD and a classifier
all written from scratch.

![](figures/scorecard.png)

![](figures/examples.png)

**Headline results** (5 seeds per configuration; 4,000 generated windows of 64 trading
days per run, each scored against 4,000 fresh true windows):

1. **With unlimited data, the diffusion model is the best generator here.** Trained on
   200,000 fresh true windows, a classifier can barely tell its samples from real ones
   (test AUC **0.53**; the true process itself scores 0.50) and it gets volatility
   clustering and the leverage effect right. It still makes windows **10% too quiet**
   and puts the 64-day expected shortfall **21% too low**: the deepest tail is the
   hardest part to learn.
2. **With one history, the same model falls apart.** On 20 years it is easy to spot
   (AUC 0.62) and 20% too quiet; on 5 years AUC is 0.92, volatility is 43% too low and
   **14% of its samples are near-copies of training windows**. Training longer makes
   it worse: from 250 to 10,000 steps on 5 years, the copy rate rises from 3% to 18% and
   volatility falls from 1.35 to 0.50 of the truth. The limit is the data (about 20
   independent quarters in 5 years), not the method.
3. **A 6-parameter GARCH beats every neural network on real-sized data.** It is the
   hardest to detect (AUC **0.55** on 20 years, 0.61 on 5), never copies, and gets
   volatility clustering and leverage right. Its weakness is the crash tail: with one
   regime instead of two, it puts the expected shortfall 20-29% too low.
4. **The neural SDE passes its own exam and fails an independent one.** Trained to
   minimise signature MMD, with unlimited data it passes that test in 4 of 5 seeds, yet
   a classifier still separates its samples (AUC **0.79**) and its leverage effect is
   several times too strong. A generator must not be judged only by the statistic
   it was trained on.
5. **The history matters more than the method.** On 5 years, the 64-day ES error of
   the *same* generator ranges from about -80% to +110% depending on how many crises the
   history happened to contain (figure below). Averaged over histories, historical
   simulation is nearly unbiased (-6%), but in any single history it can be badly
   wrong, and every sample is a copy.
6. **Even the real history "fails" the test.** The windows of a 20-year history are
   rejected by the signature-MMD test against the true process in 5 of 5 seeds, and a
   classifier spots them with AUC 0.93. Twenty years is about 80 independent quarters.
   A generator that reproduces its training data perfectly inherits exactly this gap.

---

## Contents

1. [What a market generator is, and why anyone wants one](#1-what-a-market-generator-is-and-why-anyone-wants-one)
2. [The trick: a market whose true law is known](#2-the-trick-a-market-whose-true-law-is-known)
3. [The generators](#3-the-generators)
4. [Path signatures in five minutes](#4-path-signatures-in-five-minutes)
5. [Comparing distributions of paths: MMD](#5-comparing-distributions-of-paths-mmd)
6. [How the generators are scored](#6-how-the-generators-are-scored)
7. [Results](#7-results)
8. [Lessons](#8-lessons)
9. [What this does not show](#9-what-this-does-not-show)
10. [Code map, tests, how to run](#10-code-map-tests-how-to-run)
11. [Questions to be able to answer](#11-questions-to-be-able-to-answer)

---

## 1. What a market generator is, and why anyone wants one

A bank or fund has **one** history of the market. Everything it wants to estimate (the
chance of losing 20% in a quarter, how a hedging rule behaves in a crash, whether a
trading signal is luck) needs many more scenarios than that one history. A **market
generator** is a model that, after looking at the history, produces as many new
scenarios ("synthetic paths") as you like, which should look like paths the real market
*could* have taken.

Three families are compared here:

* **Resampling** (no model): cut the history into pieces and shuffle them. Historical
  simulation, the i.i.d. bootstrap and the block bootstrap.
* **Econometric models**: write down a formula with a few parameters and fit it by
  maximum likelihood. Here, a GJR-GARCH(1,1) with Student-t shocks.
* **Deep generative models**: a neural network with thousands of parameters learns the
  distribution of whole windows. Here, a **diffusion model** (the method behind image
  generators such as Stable Diffusion) and a **neural SDE trained with signature MMD**.

The papers on the third family usually show that the samples "look realistic" and that
they reproduce a few stylised facts. That is hard to judge, because real data cannot
tell you what the right answer was. You never see the paths the market did *not* take.

## 2. The trick: a market whose true law is known

So this repo replaces the real market with a stochastic process whose law we know
exactly ([`market.py`](mktgen/market.py)): a two-regime Markov-switching GJR-GARCH with
Student-t shocks. In the calm regime (91% of days) volatility is about 14% a year; in
the stressed regime (9% of days, spells of 50 days on average) it is about 41% a year,
the drift is negative and the tails are heavier. The process has all the textbook
stylised facts: fat tails (median excess kurtosis about 8 on a 20-year path), volatility
clustering (the autocorrelation of |r| is 0.25 at lag 1 and still 0.17 at lag 20), the leverage effect,
and almost no autocorrelation in returns themselves.

The experiment then mimics reality exactly:

1. simulate **one** history of 5 or 20 years of daily returns (1,260 or 5,040 days);
2. fit each generator on that history, as one would on real data;
3. draw 4,000 windows of 64 trading days (about a quarter) from the generator;
4. compare them with 4,000 **fresh** windows from the true process, and with a reference
   sample of 100,000 true windows.

Step 4 is impossible with real data. It lets us separate three things that real-data
studies mix up: what the *method* can represent, what *one history* can teach it, and
what is just *sampling noise*. Every score is also computed for the true process itself,
which shows the noise floor. A generator cannot beat the truth.

A second experiment removes the data limit. The two neural generators are trained once
more on **200,000 fresh windows** from the true process. If a generator still fails with
unlimited data, the method is the problem. If it only fails with one history, the data
is.

## 3. The generators

**Historical windows.** Pick a random 64-day stretch of the history. Every sample is a
verbatim copy of the data. This is the baseline a learned generator must beat: if it does
no better than this, it learned nothing the raw data did not already contain.

**i.i.d. bootstrap.** Draw 64 days independently, with replacement. The one-day
distribution is exactly the history's, but all dependence between days is destroyed:
no volatility clustering, no leverage.

**Stationary block bootstrap** (Politis and Romano, 1994). Glue together blocks of
consecutive days. Each block starts at a random day and has a geometric length with
mean 20 days. Dependence survives inside blocks and is cut at the joins.

**GJR-GARCH(1,1)-t** ([`garch.py`](mktgen/generators/garch.py)), fitted by maximum
likelihood:

    r_t = mu + e_t,   e_t = sqrt(h_t) z_t,   z_t ~ Student-t(nu), scaled to variance 1
    h_t = omega + (alpha + gamma 1[e_{t-1} < 0]) e_{t-1}^2 + beta h_{t-1}

Six parameters. It is *close* to the truth but misspecified: one regime instead of two.
The fit matches the `arch` package (tested).

**Diffusion model (DDPM)** ([`ddpm.py`](mktgen/generators/ddpm.py)). Take a training
window x_0 (64 standardised returns) and destroy it in K = 100 small steps by adding
Gaussian noise:

    x_k = sqrt(abar_k) x_0 + sqrt(1 - abar_k) eps,   eps ~ N(0, I),

where abar_k falls from 1 to 0 (a cosine schedule), so x_100 is pure noise. A network
eps_theta(x_k, k) is trained to guess the noise from the noisy window, by least squares:

    loss = E || eps_theta(x_k, k) - eps ||^2.

Guessing the noise is the same as estimating the score, the gradient of log p_k(x_k)
(Tweedie's formula), which is what one needs to run the noising process backwards.
Generation starts from pure noise and applies 100 denoising steps
(ancestral sampling); the result is a new window. The network is a 1-d convolutional
residual net with dilations 1, 2, 4, 8, 16 (so it sees the whole window) and an
embedding of the step k. About 50,000 parameters, 2,500 training steps of 256 windows,
weights averaged by an exponential moving average.

One design detail mattered a lot (see [Lessons](#8-lessons)). The standard diffusion
architecture uses **GroupNorm** layers, which rescale the features of every window to
unit size. For images that is harmless. For returns it deletes the most important fact
about a window, *how volatile it is*. In pilot runs on a 20-year history, the GroupNorm
version produced windows with 34-47% too little volatility (23% without it). The
denoiser here has no normalisation layers.

**Neural SDE trained by signature MMD** ([`sigsde.py`](mktgen/generators/sigsde.py)).
A recurrent model in the form of a discretised stochastic differential equation:

    r_t = mu(h_{t-1}) + sigma(h_{t-1}) eps_t          (drift + diffusion, one day = one step)
    h_t = GRU([r_t, xi_t], h_{t-1}),   h_0 = tanh(A z_0)

The hidden state h can carry a volatility level, react to past returns (as GARCH does)
and switch through its own noise xi (as regimes do), so this class contains the true
model and much more. It is trained **without a discriminator**: the loss is the MMD
between the *signatures* of generated and real windows (next two sections). No
adversarial game, so training is stable.

## 4. Path signatures in five minutes

Think of a window of returns as a path: the cumulative log-price X_t over 64 days. The
**signature** of a path is the collection of its iterated integrals:

    level 1:  S^i       = int dX^i                       (total increments)
    level 2:  S^{ij}    = int_{s<t} dX^i_s dX^j_t        (areas: what moved first)
    level 3:  S^{ijk}   = int_{s<t<u} dX^i_s dX^j_t dX^k_u
    ...

Two facts make it the natural feature map for paths:

1. **The signature determines the path** (up to retracing steps, which adding a time
   channel removes), and the **expected signature determines the law** of a random path
   (under mild conditions). So two generators with the same expected signature produce
   the same distribution of paths.
2. **Universality**: any continuous function of the path is approximately a *linear*
   function of its signature, the same way a smooth function is approximately a
   polynomial.

For a path made of straight segments the signature is computed exactly. One segment
with increment D has signature exp(D) = (1, D, D⊗D/2!, D⊗D⊗D/3!, ...), and **Chen's
identity** says the signature of two paths joined end to end is the tensor product of
their signatures. [`signature.py`](mktgen/signature.py) implements this in torch, so it
can be differentiated, and the tests check it against the `iisignature` library to
1e-12.

One more transform matters for finance. A plain signature of the price path barely sees
volatility. The **lead-lag** transform doubles the path into (X_lead, X_lag), where the
lead moves first and the lag catches up. The signed area between lead and lag equals
half the **quadratic variation**, i.e. the realised variance. So the feature map here is
the depth-4 signature of (time, lead, lag): 3 + 9 + 27 + 81 = 120 numbers per window.

## 5. Comparing distributions of paths: MMD

The **maximum mean discrepancy** between laws P and Q, for a kernel k, is

    MMD^2(P, Q) = E k(X, X') + E k(Y, Y') - 2 E k(X, Y),   X, X' ~ P,  Y, Y' ~ Q.

With a characteristic kernel (here a Gaussian kernel, a mixture of three bandwidths,
applied to the 120 signature features) it is zero exactly when P = Q. It has an unbiased
estimator from two samples, and a **permutation test** turns it into a p-value: shuffle
the pooled sample many times, recompute, and see how extreme the real value is.

The neural SDE minimises this quantity between a batch of generated windows and a batch
of real windows. Because the same statistic is one of the scores, the neural SDE is
"marked by its own examiner" on that score; the other scores are independent checks.

## 6. How the generators are scored

All scores are computed on 4,000 generated windows and 4,000 fresh true windows
([`evaluate.py`](mktgen/evaluate.py)):

| group | score | what it checks |
|---|---|---|
| marginal | vol ratio; Wasserstein-1 distance of one-day returns; 0.5% quantile ratio | scale and tails of daily returns |
| dependence | RMSE of the autocorrelation of abs(r), lags 1-20 | volatility clustering |
| | RMSE of corr(r_t, r_{t+k}^2), lags 1-10 | leverage effect |
| | RMSE of the autocorrelation of r, lags 1-5 | no spurious predictability |
| risk | errors in 64-day VaR 99% and ES 97.5%, max-drawdown 95% quantile, distribution of realised vol | what a risk manager would use it for |
| whole path | signature MMD and its permutation test | is the law of the whole window right? |
| | **discriminator AUC**: a gradient-boosted classifier, trained to tell generated from true windows, scored on held-out windows | 0.5 means it cannot tell them apart |
| memorisation | **copy rate**: share of generated windows closer to some training window than 99% of fresh true windows are | is it creating, or copying? |

The copy-rate distance is |g - w|^2 / (|g|^2 + |w|^2), minimised over all training
windows w. It is about 1 for unrelated windows whatever their volatility and 0 for a
copy, so a generator that only makes quiet windows is not mistaken for a copier.

## 7. Results

### Scorecard

The full tables are in [`results/summary_table.md`](results/summary_table.md) (all
numbers below come from it). Abbreviated, for **20 years** of history:

| generator | vol ratio | vol-clustering err | leverage err | ES 97.5% err | disc. AUC | copy rate |
|---|---:|---:|---:|---:|---:|---:|
| true process (floor) | 1.00 | 0.014 | 0.015 | -4% | 0.50 | 1% |
| historical windows | 0.96 | 0.038 | 0.026 | -8% | 0.93 | 100% |
| i.i.d. bootstrap | 0.96 | 0.210 | 0.027 | -39% | 0.89 | 2% |
| block bootstrap | 0.96 | 0.104 | 0.019 | -21% | 0.74 | 52% |
| GJR-GARCH-t | 0.93 | 0.048 | 0.017 | -29% | **0.55** | 1% |
| diffusion (DDPM) | 0.80 | 0.125 | 0.016 | -33% | 0.62 | 3% |
| neural SDE (sig-MMD) | 0.97 | 0.058 | 0.056 | -1% | 0.79 | 1% |

and for **5 years**, and for the neural generators with **unlimited** data:

| generator | data | vol ratio | vol-clustering err | ES 97.5% err | disc. AUC | copy rate |
|---|---|---:|---:|---:|---:|---:|
| GJR-GARCH-t | 5y | 0.96 | 0.051 | -20% | **0.61** | 1% |
| diffusion (DDPM) | 5y | 0.57 | 0.172 | -49% | 0.92 | 14% |
| neural SDE (sig-MMD) | 5y | 0.92 | 0.096 | -22% | 0.82 | 1% |
| historical windows | 5y | 0.94 | 0.093 | -6% | 1.00 | 100% |
| diffusion (DDPM) | unlimited | 0.90 | 0.049 | -21% | **0.53** | 1% |
| neural SDE (sig-MMD) | unlimited | 0.98 | 0.070 | +26% | 0.79 | 2% |

"vol-clustering err" is the RMSE of the autocorrelation of |r| over lags 1-20 (the
autocorrelation itself is about 0.25 at lag 1); "leverage err" is the RMSE of
corr(r_t, r_{t+k}^2) over lags 1-10. The true process's own row is the noise floor. Its
ES error of -4% is the sampling error of a 97.5% tail estimate from 4,000 windows.

### Stylised facts

![](figures/stylised_facts.png)

On one 20-year history: the i.i.d. bootstrap has no volatility clustering at all (by
construction), the block bootstrap loses it beyond its block length, the diffusion
model has about half of it, GARCH matches it. The neural SDE overshoots clustering at
short lags and has a leverage effect several times too strong, while its one-day left
tail is too heavy. The diffusion model's left tail is far too thin: a 1-in-4,000 day is
about 4 standard deviations instead of 8.

### Memorisation

![](figures/memorisation.png)

Left: one long training run of the diffusion model on 5 years, sampled at snapshots.
The copy rate climbs from 3% to 18% while the volatility of its samples collapses to
half the truth. Middle: its volatility clustering stays far below the true process
(black); for seed 0 it never reaches even that of its own training history (dotted). Right: the distance from each sample to its nearest training
window. Fresh true windows (black) set the reference; historical windows sit at 0, the
block bootstrap has a long tail of near-copies, and the diffusion model has a visible
group of samples closer to the training set than any true window would be.

### The luck of the history

![](figures/history_luck.png)

Each dot is one generator fitted on one history. The x-axis is how volatile that
history happened to be compared with the truth. The tail-risk error of *every*
generator moves with it: a calm history gives every method a calm idea of the world.
On 5 years the spread between histories (about -80% to +110%) is much larger than the
spread between methods.

### Training

![](figures/training_losses.png)

## 8. Lessons

1. **Evaluate generators where the truth is known.** On real data you cannot see
   copying, cannot tell sampling noise from model error, and cannot tell what the
   method could do from what one history allows. A simulated market answers all three.
2. **Deep generators are data-hungry; one history is small data.** The same diffusion
   model goes from almost indistinguishable (AUC 0.53) to easy to spot (0.92) when it
   is shown 5 years instead of unlimited data. Overlapping windows look like thousands
   of samples, but 5 years hold about 20 independent quarters.
3. **Longer training on a small history means copying.** The minimum of the training
   loss on a finite sample is the empirical distribution. Early stopping is the only
   thing between a diffusion model and historical simulation with extra steps.
4. **Image-model defaults are not neutral for returns.** GroupNorm rescales each window
   to unit size and erases its volatility, the most informative thing about it. In pilot
   runs, removing it cut the volatility shortfall on a 20-year history from 34-47% to
   23%. Diffusion with Gaussian noise also thins the tails.
5. **Never judge a generator only by its training loss.** The neural SDE drives
   signature MMD to the level of the true process and still fails a classifier and the
   leverage check. Use at least one test the model was not trained on.
6. **Structure beats flexibility when data is scarce.** Six well-chosen GARCH
   parameters beat 50,000 network weights on every dependence score and on
   detectability. A neural generator should be compared with a fitted econometric model,
   not only with bootstraps.
7. **Nobody can generate the crisis the history did not contain.** Tail-risk errors are
   driven by how many stress episodes were in the history. A generator is a way of
   interpolating the data, not of adding information to it.
8. **Bounded dynamics for recurrent generators.** Two of fifteen first-version neural
   SDE runs blew up to NaN through the feedback return -> state -> volatility. A soft
   clip at 25 standard deviations and skipping non-finite batches fixed it on every
   seed.

## 9. What this does not show

* **One true market.** The truth here is a regime-switching GARCH. A generator with the
  right inductive bias for this process (GARCH) has a head start. Real markets have
  features this process lacks (jumps, intraday seasonality, cross-asset dependence,
  structural breaks), and a flexible model could win on those.
* **One asset, one window length.** Multi-asset generation (correlations, contagion) is
  where deep generators are most often proposed, and also where data is scarcest per
  parameter.
* **Small networks, CPU budget.** About 50k parameters and a few minutes of training
  per model. Bigger diffusion models, longer training, data augmentation or
  heavy-tailed noise (there is recent work on diffusion with Student-t noise) might do
  better. The memorisation experiment suggests that with one history, "bigger and
  longer" mostly buys more copying.
* **No GANs or VAEs.** Quant GANs and TimeGAN are the best-known alternatives; they
  were left out because adversarial training is hard to make reliable on a CPU budget,
  and the point here is the evaluation method, which applies to them unchanged.
* **Conditional generation is not tested.** Generating "the next quarter given today's
  state" is a different (and more useful) problem than generating unconditional
  windows.

## 10. Code map, tests, how to run

```
mktgen/
  market.py            the true process: 2-regime GJR-GARCH-t, stationary windows
  signature.py         path signatures from scratch (Chen's identity), lead-lag, time
  mmd.py               Gaussian-kernel MMD (torch or numpy), median heuristic, permutation test
  evaluate.py          every score: stylised facts, VaR/ES/drawdown, sig-MMD, discriminator, copy rate
  generators/
    bootstrap.py       historical windows, i.i.d. bootstrap, stationary block bootstrap
    garch.py           GJR-GARCH(1,1)-t: likelihood, MLE, simulation
    ddpm.py            diffusion model: cosine schedule, dilated conv denoiser, ancestral sampler
    sigsde.py          neural SDE generator trained by signature MMD
    truth.py           the true process as a generator (the floor)
  experiment.py        E1-E3, resumable per-task cache
  report.py            markdown tables
scripts/
  run_experiments.py   everything in results/
  make_figures.py      everything in figures/
tests/                 pytest suite
```

The tests check the pieces against exact answers or reference libraries:

* signatures: straight line = tensor exponential, reparametrisation invariance, Chen's
  identity, the unit square's Levy area, lead-lag area = half the quadratic variation,
  agreement with `iisignature` to 1e-12, gradients flow;
* MMD: unbiased under the null, permutation p-values roughly uniform under the null,
  power against a variance change, torch = numpy;
* GARCH: parameter recovery on a long simulated path, agreement with the `arch` package;
* diffusion: with the *exact* denoiser for Gaussian data (known in closed form), the
  sampler returns the right scale; GroupNorm provably erases a window's scale;
* scores: drawdown and VaR/ES on hand-computed cases, the copy rate flags copies and not
  louder unrelated windows, the discriminator gives 0.5 for identical laws, the true
  process scores at the floor.

```bash
pip install -r requirements.txt      # numpy scipy scikit-learn matplotlib torch arch pytest
pytest -q                            # about 1 minute
python scripts/run_experiments.py --cache .cache/full    # about 1 hour on 4 cores
python scripts/make_figures.py
python scripts/run_experiments.py --quick --seeds 1      # 1-minute smoke run
```

The unlimited-data tasks simulate 200,000 windows at once and need about 4 GB of memory
each; on a machine with less than 16 GB use `--workers 2`. Results are cached per task, so
an interrupted run resumes where it stopped.

Using a generator on your own data:

```python
import numpy as np
from mktgen.generators import make

returns = np.loadtxt("my_daily_log_returns.txt")
gen = make("garch", length=64).fit(returns)          # or "ddpm", "sigsde", "block", ...
scenarios = gen.sample(10_000, np.random.default_rng(0))   # (10000, 64) daily returns
```

## 11. Questions to be able to answer

1. *Why can't a paper that trains a generator on S&P 500 data tell you whether it
   worked?* Because there is only one history: you cannot compare the generator with
   the paths the market did not take. Stylised facts check a few summaries; they cannot
   tell creating from copying, or say whether the tails are right.
2. *What is the signature of a path, and why is it a good feature map?* The collection
   of iterated integrals. It determines the path (with a time channel), its expectation
   determines the law, and functions of the path are close to linear in it.
3. *Why the lead-lag transform?* The area between lead and lag is half the quadratic
   variation, so the signature sees realised volatility, which a plain price-path
   signature barely does.
4. *What does a diffusion model learn, and how does it generate?* A network that predicts
   the noise added to a sample, which is equivalent to the score of the noised
   distribution. Generation runs the noising backwards from pure noise.
5. *Why did GroupNorm break the diffusion model?* It rescales every window to unit size,
   deleting its volatility level, which is the most informative thing about a window of
   returns. Image-model defaults are not neutral for financial data.
6. *Why does the diffusion model get worse (and copy more) the longer it trains on
   5 years?* A 5-year history has about 20 independent quarters. A flexible model fitted
   long enough reproduces its training set; the optimum of the training loss on a finite
   sample is the empirical distribution, which is copying.
7. *The neural SDE passes the signature-MMD test but a classifier still separates its
   samples. How?* It was trained to make that statistic small; with a fixed kernel and
   a finite batch, the statistic has blind spots. An independent test does not share
   them. Never evaluate a generator only with the loss it was trained on.
8. *Why is a 6-parameter GARCH so hard to beat?* Its structure (volatility clustering
   with a leverage term, fat-tailed shocks) is exactly what matters here, so it needs
   little data. A neural network has to learn that structure from the same few
   independent quarters.
9. *Why does every generator get the 64-day tail risk wrong?* Because the history
   decides it. A history with few stress episodes produces generators that think crises
   are rare; no method can invent what the data does not show. The spread between
   histories is larger than the spread between methods.
10. *How would you check a generator on real data, given all this?* Hold out the most
    recent years; test with statistics the model was not trained on (a discriminator);
    measure copying against the training set; and, if possible, repeat the whole exercise
    on a simulated market where the answer is known, as here.
