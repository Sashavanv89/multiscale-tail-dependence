# Multi-Scale Tail Dependence: Wavelet Decomposition, Extreme Value Theory & Copulas

A modular quantitative risk-research pipeline in Python investigating how joint crash dependence shifts across time horizons—combining **AR(1)-GARCH(1,1) volatility filtering**, **DWT vs. MODWT/MRA wavelet decomposition**, **semi-parametric Extreme Value Theory (EVT)**, **4D Archimedean & Regular Vine (R-Vine) copulas**, and **out-of-sample VaR/CVaR backtesting**.

The repository evaluates every stage on two parallel panels:
1. **Test A — Synthetic Ground-Truth Panel (`T = 4,096`):** 4 assets constructed with known multi-scale dependence (Clayton lower-tail crash coupling at high frequency via Gamma-frailty Laplace inversion, Student-$t$ at medium frequency, Gaussian at low frequency) wrapped in GARCH(1,1) volatility clustering.
2. **Test B — Public Multi-Asset Market Panel (`T = 4,773` trading days, 2008–2026):** **`SPY`** (U.S. Equities), **`HYG`** (High-Yield Credit), **`TLT`** (Long-Duration Treasuries), and **`GLD`** (Gold).

---

## Executive Findings

* **Gaussian Copulas Fail Exactly Where Risk Managers Need Them Most (99% Market VaR):** On the 2,386-day out-of-sample market window (`2017-06` to `2026-12`), all models pass at the moderate 95% threshold. At the **99% extreme tail**, `Gaussian_4D` fails both Kupiec POF (`p_uc = 0.0124`) and Conditional Coverage (`p_cc = 0.0383`, 37 breaches = `1.55%`), whereas **`RVine_4D` passes every test cleanly** (`31` breaches = `1.30%`, `p_uc = 0.1602`, `p_ind = 0.4210`, `p_cc = 0.2699`).
* **Exchangeable 4D Archimedean Copulas Collapse on Mixed-Sign Portfolios:** In 4 dimensions, `Clayton_4D` and `Gumbel_4D` enforce a single positive parameter $\theta$ across all 6 asset pairs. Because `SPY-TLT` carries negative dependence ($\tau = -0.168$), exchangeable Clayton/Gumbel log-likelihood collapses (`~230–354` vs. `2,050–2,351` for Gaussian/Vine). **Regular Vines (`RVine_4D`)** resolve this via pair-copula construction and beat `Gaussian_4D` and `StudentT_4D` on AIC across **every** wavelet scale.
* **Decimated DWT Starves Coarse-Scale EVT Tails:** At scales `D4` and `S4`, standard decimated DWT shrinks the 5% tail down to **13–15 observations**—far too small for stable Generalized Pareto MLE. Undecimated **MODWT/SWT** preserves **194–228 boundary-free tail observations** per scale while conserving exact variance.
* **Linear Orthogonality != Tail Independence (`MRA_recon` Discovery):** Simulating `HF`, `MF`, and `LF` copulas *independently* and summing them (`MRA_recon`) under-prices 99% Market VaR (`1.28%` vs. `1.42%` for single-scale `raw_z` R-Vine, failing Kupiec at `p_uc = 0.0043`). Although wavelet MRA subspaces are $L^2$-orthogonal, extreme market crashes exhibit **cross-scale phase alignment**—short-, medium-, and long-horizon shocks fire simultaneously rather than diversifying away.

---

## Architecture & Mathematical Framing

~~~text
Log Returns r_{i,t}
   |
   v  [Stage 1] AR(1)-GARCH(1,1)-t Filtering + DWT vs MODWT-MRA (sym4, J=4)
Standardized Innovations z_{i,t} = HF (2-8d) + MF (8-32d) + LF (>32d)
   |
   v  [Stage 2] Sklar's Theorem: ECDF Interior + 10% POT GPD Tails (Interior Only)
Pseudo-Uniforms U_{i,t} in (0, 1)^4  +  MRL / Parameter-Stability Diagnostics
   |
   v  [Stage 3] 4D Copula Shootout (Gaussian, Student-t, Clayton, Gumbel, R-Vine)
AIC / BIC Ranking + Multi-Scale Pairwise Tail Dependence Matrix (lambda_L, lambda_U)
   |
   v  [Stage 4] Monte Carlo Portfolio VaR / CVaR (25,000 paths/day)
Kupiec POF (LR_uc) + Christoffersen Independence (LR_ind) + Conditional Coverage (LR_cc)
~~~

### Stage 1 — GARCH Filtering & Wavelet Multiresolution (`src/stage1_garch_wavelets.py`)

Daily financial returns exhibit severe volatility clustering, violating the i.i.d. assumption required by Peaks-Over-Threshold EVT. Fitting a univariate **AR(1)-GARCH(1,1)** with Student-$t$ innovations isolates approximately i.i.d. standardized shocks $z_{i,t} = (r_{i,t} - \hat{\mu}_{i,t}) / \hat{\sigma}_{i,t}$.

Each $z_i$ is decomposed across $J = 4$ scales using a near-symmetric `sym4` wavelet ($L = 8$) via both:
* **DWT (`pywt.wavedec`):** Decimated dyadic baseline demonstrating tail sample-size collapse.
* **MODWT/SWT (`pywt.swt`, `norm=True`, `trim_approx=True`) & MODWT-MRA (`pywt.mra(..., transform="swt")`):** Undecimated, zero-phase subspaces satisfying exact additivity ($z_{i,t} = \text{HF} + \text{MF} + \text{LF}$, reconstruction error $< 10^{-10}$) and exact variance conservation.
* **Boundary Handling:** Symmetric reflection padding of width $L_4 = (2^4 - 1)(L - 1) + 1 = 106$ days on each end prevents circular wrap-around bleed between 2008 and 2026; edge indices are explicitly flagged (`boundary_flag`) and excluded from Stage 2–3 estimation.

#### Market Stage 1 Diagnostics (`SPY`, `HYG`, `TLT`, `GLD`)

| Asset | Obs | $\alpha_1$ | $\beta_1$ | Persistence | $t$-df ($\nu$) | Raw $r_t^2$ LB(10) $p$ | Resid $z_t^2$ LB(10) $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SPY** | 4,772 | 0.1522 | 0.8447 | 0.9969 | 5.38 | 0.0000 | 0.1890 |
| **HYG** | 4,772 | 0.1540 | 0.8460 | 1.0000 | 5.26 | 0.0000 | 0.0000 |
| **TLT** | 4,772 | 0.0546 | 0.9349 | 0.9895 | 15.49 | 0.0000 | 0.1682 |
| **GLD** | 4,772 | 0.0475 | 0.9471 | 0.9946 | 5.21 | 0.0000 | 0.0205 |

#### DWT vs. MODWT Sample-Size Preservation (Market `SPY`)

| Scale | Horizon Band | DWT $N$ | DWT 5% Tail $N$ | MODWT Interior $N$ | MODWT 5% Tail $N$ | Mean Energy Share (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `D1` | 2–4d (HF) | 2,389 | 119 | 4,560 | 228 | 48.60 |
| `D2` | 4–8d (HF) | 1,198 | 59 | 4,560 | 228 | 25.25 |
| `D3` | 8–16d (MF) | 602 | 30 | 4,560 | 228 | 13.40 |
| `D4` | 16–32d (MF) | 304 | **15** | 4,560 | **228** | 6.36 |
| `S4` | >32d (LF) | 304 | **15** | 4,560 | **228** | 6.40 |

![Market Wavelet Scales](artifacts/fig1_market_wavelet_scales.png)

---

### Stage 2 — Semi-Parametric EVT Marginals (`src/stage2_evt_marginals.py`)

By **Sklar's Theorem**, any continuous joint CDF decomposes into marginal distributions and a unique copula:
$$F(x_1,\dots,x_4) = C\big(F_1(x_1),\dots,F_4(x_4)\big).$$

For each interior asset-scale series, $\hat{F}_{i,s}$ is constructed semi-parametrically:
* **Interior (10%–90%):** Continuous rank-interpolated empirical CDF.
* **Lower & Upper Tails (bottom/top 10%):** Peaks-Over-Threshold **Generalized Pareto Distribution (GPD)** fitted via MLE on exceedances $y = \vert{}x\vert{} - u > 0$:
  $$G_{\xi,\beta}(y) = 1 - \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}.$$
* **Calibration:** All 32 asset-scale transforms map cleanly to $U(0,1)$ (`u_mean = 0.5000`, `u_std = 0.2887`). On real market `raw_z` innovations, `SPY` ($\hat{\xi}_L = +0.042$ vs. $\hat{\xi}_U = -0.050$), `HYG` ($+0.115$ vs. $+0.059$), and `GLD` ($+0.071$ vs. $+0.012$) confirm heavier left-tail crash risk than right-tail surges, while coarse wavelet smoothing (`MF`/`LF`) drives $\hat{\xi}$ negative via temporal aggregation.

---

### Stage 3 — Copula Shootout & The Bernstein / Laplace Connection (`src/stage3_copulas.py`)

#### Analytical Link: Archimedean Generators as Laplace Transforms
A $d$-dimensional Archimedean copula takes the form $C(u_1,\dots,u_d) = \psi\big(\psi^{-1}(u_1) + \dots + \psi^{-1}(u_d)\big)$. By **Bernstein's Theorem** (Kimberling; McNeil & Neslehova), $\psi$ generates a valid copula in *all* dimensions $d \ge 2$ if and only if $\psi$ is **completely monotone**—meaning it is the **Laplace transform** of a strictly positive latent frailty/shock factor $V$:
$$\psi(s) = \mathcal{L}_V(s) = \mathbb{E}\big[e^{-sV}\big].$$
* **Clayton Copula:** $\psi(s) = (1 + s)^{-1/\theta}$ is the Laplace transform of $V \sim \text{Gamma}(1/\theta, 1)$, generating asymmetric lower-tail crash clustering ($\lambda_L = 2^{-1/\theta},\; \lambda_U = 0$).
* **Gumbel Copula:** $\psi(s) = \exp(-s^{1/\theta})$ is the Laplace transform of a positive $(1/\theta)$-stable random variable, generating asymmetric upper-tail surges ($\lambda_L = 0,\; \lambda_U = 2 - 2^{1/\theta}$).

#### Market 4D Copula Shootout (Lower AIC / BIC = Better Fit)

| Scale | Gaussian AIC | Student-$t$ AIC | Clayton AIC | Gumbel AIC | **R-Vine AIC** | **R-Vine BIC** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`raw_z`** | -4,091.6 | -4,484.8 | -670.9 | -545.0 | **-4,569.4** | **-4,498.7** |
| **`HF` (2–8d)** | -4,248.9 | -4,630.5 | -564.9 | -473.0 | **-4,679.7** | **-4,609.0** |
| **`MF` (8–32d)** | -3,837.0 | -4,010.0 | -568.4 | -455.9 | **-4,032.0** | -3,954.9 |
| **`LF` (>32d)** | -3,546.7 | -3,597.6 | -706.7 | -461.5 | **-3,898.5** | **-3,847.0** |

* **Multi-Scale Shift on Market Pairs:** `SPY-HYG` lower-tail asymmetry ($\hat{\lambda}_L - \hat{\lambda}_U$ at 5%) widens sharply from `+0.044` at `HF` to `+0.075` at `MF` and **`+0.145` at `LF`**—showing sustained credit-equity drawdowns compound asymmetrically over multi-week horizons. Meanwhile `SPY-TLT` transitions from symmetric Student-$t$ hedging at `HF` to rotated Clayton (`clayton_rot270`) at `LF`.
* **Synthetic Ground-Truth Check:** All 6 synthetic pairs recover strong lower-tail crash asymmetry at `HF` ($\hat{\lambda}_L \in [0.500, 0.551]$ vs. $\hat{\lambda}_U \in [0.299, 0.340]$).

![Market Multi-Scale Tail Dependence Heatmap](artifacts/fig2_market_tail_heatmap.png)

---

### Stage 4 — Out-of-Sample VaR & CVaR Backtest (`src/stage4_backtest.py`)

For an equal-weighted 4-asset portfolio (`25%` each), we simulate `25,000` joint scenarios per day from each fitted copula, invert through Stage 2 EVT marginals, scale by daily GARCH volatilities $\hat{\sigma}_{i,t}$, and evaluate 95% and 99% VaR/CVaR breaches via **Kupiec POF (`p_uc`)**, **Christoffersen Independence (`p_ind`)**, and **Conditional Coverage (`p_cc`)**.

#### Market Out-of-Sample Backtest (`2017-06-27` to `2026-12-22`, `2,386` days)

| Scale | Family | $\alpha$ | Breaches | Emp. Rate | Kupiec $p_{uc}$ | Christ. $p_{ind}$ | Cond. $p_{cc}$ | Mean VaR | Mean CVaR | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `raw_z` | `Gaussian_4D` | 5% | 135 | 5.66% | 0.1483 | 0.8914 | 0.3484 | 0.85% | 1.14% | Pass |
| `raw_z` | `StudentT_4D` | 5% | 137 | 5.74% | 0.1040 | 0.9608 | 0.2663 | 0.84% | 1.18% | Pass |
| `raw_z` | `RVine_4D` | 5% | 139 | 5.83% | 0.0710 | 0.7413 | 0.1856 | 0.83% | 1.21% | Pass |
| `raw_z` | `Gaussian_4D` | **1%** | **37** | **1.55%** | **0.0124** | 0.6045 | **0.0383** | 1.33% | 1.62% | **FAIL** |
| `raw_z` | `StudentT_4D` | **1%** | 33 | 1.38% | 0.0755 | 0.4797 | 0.1605 | 1.40% | 1.75% | Pass |
| `raw_z` | **`RVine_4D`** | **1%** | **31** | **1.30%** | **0.1602** | **0.4210** | **0.2699** | **1.42%** | **1.85%** | **PASS** |
| `HF` | `RVine_4D` | 1% | 38 | 1.59% | 0.0074 | 0.6368 | 0.0248 | 1.31% | 1.62% | Fail (ablation) |
| `MRA_recon` | `RVine_4D` | 1% | 39 | 1.63% | 0.0043 | 0.6696 | 0.0156 | 1.28% | 1.58% | Fail (indep. bands) |

![Market OOS 95% VaR Backtest](artifacts/fig3_market_var95_backtest.png)

---

## Methodological Caveats & Failure Modes

1. **IGARCH Boundary in High-Yield Credit (`HYG`):** `HYG` hits `alpha1 + beta1 = 1.000` with residual squared autocorrelation (`p = 0.000`) due to 2008 and March 2020 ETF liquidity-discount spikes; extending Stage 1 to GJR-GARCH or EGARCH would capture credit leverage effects more cleanly.
2. **Cross-Scale Tail Alignment vs. Independent Band Simulation:** `MRA_recon` confirms that fitting separate copulas per band and sampling them independently understates 99% VaR (`1.28%` vs. `1.42%`). Modeling cross-scale tail synchronization requires either a joint 12D vine across `(asset, band)` pairs or conditional scale-coupling.
3. **Two-Sided Wavelet Look-Ahead:** Standard MODWT-MRA is a zero-phase symmetric filter suited for *structural multi-scale dependence analysis*; production causal VaR forecasting should use `raw_z` R-Vine (as validated above) or strictly causal one-sided wavelet filters.
4. **Synthetic Serial Correlation:** Smoothing synthetic `MF` (11-day MA) and `LF` (45-day MA) layers prior to GARCH wrapping introduces multi-day mean autocorrelation beyond lag 1, causing Christoffersen breach clustering (`p_ind = 0.0`) on the synthetic panel even as `RVine_4D` reduces 99% breaches from `48` (Gaussian) to `40`.

---

## Repository Structure

~~~text
multiscale-tail-dependence/
├── src/
│   ├── data_synthetic.py        # 4-asset multi-scale synthetic ground-truth generator
│   ├── data_market.py           # Yahoo Finance pull (SPY, HYG, TLT, GLD) + Parquet cache
│   ├── stage1_garch_wavelets.py # AR(1)-GARCH(1,1)-t + DWT vs MODWT/SWT & MRA
│   ├── stage2_evt_marginals.py  # Semi-parametric EVT (ECDF + 10% POT GPD) & MRL diagnostics
│   ├── stage3_copulas.py        # 4D Gaussian, Student-t, Clayton, Gumbel & R-Vine shootout
│   ├── stage4_backtest.py       # 25k-path MC VaR/CVaR + Kupiec & Christoffersen tests
│   └── plots.py                 # Diagnostic matplotlib figures
├── tests/
│   └── test_synthetic_recovery.py # Automated regression tests for Stages 1-4
├── artifacts/                   # Saved CSV summaries & PNG research figures
├── requirements.txt
└── README.md
~~~

---

## Quickstart

~~~bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/data_synthetic.py
python src/data_market.py
python src/stage1_garch_wavelets.py
python src/stage2_evt_marginals.py
python src/stage3_copulas.py
python src/stage4_backtest.py
python src/plots.py
pytest -v
~~~
