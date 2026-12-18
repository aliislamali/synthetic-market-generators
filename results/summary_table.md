### 5 years of history (5 seeds; mean, with the seed standard deviation for errors)

| generator | vol ratio | W1 daily | ACF abs err | leverage err | VaR99 err | ES97.5 err | sig-MMD | MMD rejects | disc. AUC | copy rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| true process (floor) | 1.00 | 0.006 | 0.014 | 0.015 | -6% | -4% | 0.000 | 0% | 0.50 | 1% |
| historical windows | 0.94 | 0.100 | 0.093 | 0.040 | +2% | -6% | 0.044 | 100% | 1.00 | 100% |
| i.i.d. bootstrap | 0.93 | 0.094 | 0.209 | 0.027 | -38% | -40% | 0.090 | 100% | 0.93 | 2% |
| block bootstrap | 0.93 | 0.095 | 0.126 | 0.032 | -18% | -22% | 0.044 | 100% | 0.91 | 56% |
| GJR-GARCH-t | 0.96 | 0.081 | 0.051 | 0.011 | -22% | -20% | 0.030 | 80% | 0.61 | 1% |
| diffusion (DDPM) | 0.57 | 0.263 | 0.172 | 0.028 | -47% | -49% | 0.129 | 100% | 0.92 | 14% |
| neural SDE (sig-MMD) | 0.92 | 0.090 | 0.096 | 0.026 | -18% | -22% | 0.029 | 100% | 0.82 | 1% |

### 20 years of history (5 seeds; mean, with the seed standard deviation for errors)

| generator | vol ratio | W1 daily | ACF abs err | leverage err | VaR99 err | ES97.5 err | sig-MMD | MMD rejects | disc. AUC | copy rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| true process (floor) | 1.00 | 0.006 | 0.014 | 0.015 | -6% | -4% | 0.000 | 0% | 0.50 | 1% |
| historical windows | 0.96 | 0.037 | 0.038 | 0.026 | -3% | -8% | 0.011 | 100% | 0.93 | 100% |
| i.i.d. bootstrap | 0.96 | 0.037 | 0.210 | 0.027 | -36% | -39% | 0.041 | 100% | 0.89 | 2% |
| block bootstrap | 0.96 | 0.036 | 0.104 | 0.019 | -15% | -21% | 0.010 | 80% | 0.74 | 52% |
| GJR-GARCH-t | 0.93 | 0.040 | 0.048 | 0.017 | -29% | -29% | 0.006 | 80% | 0.55 | 1% |
| diffusion (DDPM) | 0.80 | 0.099 | 0.125 | 0.016 | -30% | -33% | 0.016 | 100% | 0.62 | 3% |
| neural SDE (sig-MMD) | 0.97 | 0.066 | 0.058 | 0.056 | -1% | -1% | 0.010 | 80% | 0.79 | 1% |

### unlimited data (200k fresh true windows) (5 seeds; mean, with the seed standard deviation for errors)

| generator | vol ratio | W1 daily | ACF abs err | leverage err | VaR99 err | ES97.5 err | sig-MMD | MMD rejects | disc. AUC | copy rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| true process (floor) | 1.00 | 0.006 | 0.014 | 0.015 | -6% | -4% | 0.000 | 0% | 0.50 | 1% |
| diffusion (DDPM) | 0.90 | 0.047 | 0.049 | 0.006 | -20% | -21% | 0.002 | 40% | 0.53 | 1% |
| neural SDE (sig-MMD) | 0.98 | 0.044 | 0.070 | 0.066 | +27% | +26% | 0.002 | 20% | 0.79 | 2% |

### Diffusion model on 5 years: snapshots during one long training run

| training steps | copy rate | NN distance ratio | vol ratio | mean ACF abs (lags 1-10) |
|---:|---:|---:|---:|---:|
| 250 | 3.1% | 0.98 | 1.35 | 0.019 |
| 500 | 3.0% | 0.97 | 1.03 | 0.081 |
| 1000 | 5.9% | 0.94 | 0.73 | 0.069 |
| 2500 | 14.3% | 0.92 | 0.58 | 0.072 |
| 5000 | 17.4% | 0.92 | 0.52 | 0.085 |
| 10000 | 18.5% | 0.92 | 0.50 | 0.090 |

Training data's own mean ACF abs: 0.125; true process: 0.227.
