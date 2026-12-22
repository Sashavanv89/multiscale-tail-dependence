"""
src/stage4_backtest.py
Stage 4: Out-of-Sample Multi-Scale Tail-Risk Backtest (VaR & CVaR).

Compares equal-weighted 4-asset portfolio tail risk across:
  - Gaussian_4D (baseline, zero asymptotic tail dependence)
  - StudentT_4D (symmetric heavy-tail baseline)
  - RVine_4D    (pair-copula vine selected in Stage 3)

Across three scale specifications:
  - raw_z     : Single-scale standardized GARCH innovations
  - HF        : High-frequency ablation (2-8d band only)
  - MRA_recon : Multi-scale wavelet reconstruction (HF + MF + LF summed at natural EVT scales)

Evaluates 95% and 99% VaR/CVaR exceedances with:
  - Kupiec POF (LR_uc)
  - Christoffersen Independence (LR_ind)
  - Conditional Coverage (LR_cc)

Outputs:
  - artifacts/stage4_{dataset}_var_summary.csv
  - artifacts/stage4_{dataset}_backtest_tests.csv
  - data/processed/{dataset}_var_series.parquet
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyvinecopulib as pv
from scipy import stats

from stage2_evt_marginals import inverse_evt_cdf

ALPHAS = (0.05, 0.01)  # 95% and 99% VaR/CVaR
N_SIM = 25000
SEED = 2026
MRA_BANDS = ("HF", "MF", "LF")


def _sample_copula_u(
    model_spec: dict[str, Any],
    family: str,
    n_sim: int,
    d: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n_sim x d uniform samples from a fitted Stage 3 copula specification."""
    if family == "Gaussian_4D":
        corr = np.asarray(model_spec["corr"], dtype=float)
        z = rng.multivariate_normal(np.zeros(d), corr, size=n_sim)
        return np.clip(stats.norm.cdf(z), 1e-6, 1.0 - 1e-6)

    if family == "StudentT_4D":
        corr = np.asarray(model_spec["corr"], dtype=float)
        nu = float(model_spec["nu"])
        z = rng.multivariate_normal(np.zeros(d), corr, size=n_sim)
        chi2 = rng.chisquare(df=nu, size=(n_sim, 1))
        t_draws = z / np.sqrt(chi2 / nu)
        return np.clip(stats.t.cdf(t_draws, df=nu), 1e-6, 1.0 - 1e-6)

    if family == "RVine_4D":
        vine = pv.Vinecop.from_json(model_spec["vine_json"])
        seeds = [int(rng.integers(1, 1_000_000)) for _ in range(d)]
        u = vine.sample(n_sim, seeds=seeds)
        return np.clip(np.asarray(u, dtype=float), 1e-6, 1.0 - 1e-6)

    raise ValueError(f"Unsupported Stage 4 simulation family: {family}")


def _simulate_innovations(
    scale: str,
    family: str,
    assets: list[str],
    copula_models: dict[str, Any],
    evt_params: dict[str, Any],
    n_sim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulate n_sim x d standardized innovations for either a single scale
    ('raw_z', 'HF') or full additive multi-scale reconstruction ('MRA_recon').
    """
    d = len(assets)

    if scale == "MRA_recon":
        z_total = np.zeros((n_sim, d), dtype=float)
        for band in MRA_BANDS:
            u_band = _sample_copula_u(copula_models[band][family], family, n_sim, d, rng)
            z_band = np.column_stack(
                [inverse_evt_cdf(u_band[:, j], evt_params[band][assets[j]]) for j in range(d)]
            )
            z_total += z_band
        z_sim = z_total
    else:
        u_sim = _sample_copula_u(copula_models[scale][family], family, n_sim, d, rng)
        z_sim = np.column_stack(
            [inverse_evt_cdf(u_sim[:, j], evt_params[scale][assets[j]]) for j in range(d)]
        )

    # Re-standardize simulated innovations so scale-variance matches GARCH sigma_t
    return (z_sim - z_sim.mean(axis=0)) / np.maximum(z_sim.std(axis=0, ddof=1), 1e-8)


def kupiec_christoffersen_tests(hits: np.ndarray, alpha: float) -> dict[str, float]:
    """
    Compute Kupiec POF (LR_uc), Christoffersen Independence (LR_ind),
    and Conditional Coverage (LR_cc) likelihood-ratio tests.
    """
    hits = np.asarray(hits, dtype=int)
    n = len(hits)
    n1 = int(hits.sum())
    n0 = n - n1
    pi_hat = np.clip(n1 / max(n, 1), 1e-9, 1.0 - 1e-9)

    # Kupiec POF (unconditional coverage)
    if n1 == 0 or n1 == n:
        lr_uc = 2.0 * n * np.log(1.0 / (1.0 - alpha))
    else:
        lr_uc = -2.0 * (
            n0 * np.log(1.0 - alpha)
            + n1 * np.log(alpha)
            - n0 * np.log(1.0 - pi_hat)
            - n1 * np.log(pi_hat)
        )
    p_uc = float(1.0 - stats.chi2.cdf(max(lr_uc, 0.0), df=1))

    # Christoffersen Markov independence test
    h0 = hits[:-1]
    h1 = hits[1:]
    n00 = int(np.sum((h0 == 0) & (h1 == 0)))
    n01 = int(np.sum((h0 == 0) & (h1 == 1)))
    n10 = int(np.sum((h0 == 1) & (h1 == 0)))
    n11 = int(np.sum((h0 == 1) & (h1 == 1)))

    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi_any = (n01 + n11) / max(n - 1, 1)

    def _safe_term(k: int, p: float) -> float:
        if k == 0 or p <= 0.0 or p >= 1.0:
            return 0.0
        return k * np.log(p)

    ll_ind_alt = (
        _safe_term(n00, 1.0 - pi01)
        + _safe_term(n01, pi01)
        + _safe_term(n10, 1.0 - pi11)
        + _safe_term(n11, pi11)
    )
    ll_ind_null = _safe_term(n00 + n10, 1.0 - pi_any) + _safe_term(n01 + n11, pi_any)
    lr_ind = max(0.0, -2.0 * (ll_ind_null - ll_ind_alt))
    p_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))

    lr_cc = lr_uc + lr_ind
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    return {
        "n_obs": n,
        "n_breaches": n1,
        "emp_rate_pct": round(100.0 * n1 / max(n, 1), 2),
        "nom_rate_pct": round(100.0 * alpha, 2),
        "lr_uc": round(float(lr_uc), 3),
        "p_uc": round(p_uc, 4),
        "lr_ind": round(float(lr_ind), 3),
        "p_ind": round(p_ind, 4),
        "lr_cc": round(float(lr_cc), 3),
        "p_cc": round(p_cc, 4),
    }


def run_stage4(
    dataset: str,
    proc_dir: Path | str = "data/processed",
    art_dir: Path | str = "artifacts",
) -> None:
    """Run Stage 4 Monte Carlo VaR/CVaR backtest across copulas and scales."""
    proc_path = Path(proc_dir)
    art_path = Path(art_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    returns = pd.read_parquet(proc_path / f"{dataset}_returns.parquet")
    vol = pd.read_parquet(proc_path / f"{dataset}_garch_vol.parquet")
    evt_params = json.loads((proc_path / f"{dataset}_evt_params.json").read_text())
    copula_models = json.loads((proc_path / f"{dataset}_copula_models.json").read_text())

    assets = list(returns.columns)
    d = len(assets)
    weights = np.full(d, 1.0 / d)

    # Align on GARCH interior dates (last 50% as out-of-sample evaluation window)
    common_idx = returns.index.intersection(vol.index)
    ret_aligned = returns.loc[common_idx, assets]
    vol_aligned = vol.loc[common_idx, assets]
    port_ret = ret_aligned.to_numpy(dtype=float) @ weights

    oos_start = len(common_idx) // 2
    oos_dates = common_idx[oos_start:]
    oos_port_ret = port_ret[oos_start:]
    oos_vol = vol_aligned.iloc[oos_start:].to_numpy(dtype=float)

    rng = np.random.default_rng(SEED)
    families = ("Gaussian_4D", "StudentT_4D", "RVine_4D")
    scales = ("raw_z", "HF", "MRA_recon")

    print(f"\n================ STAGE 4 (VaR/CVaR BACKTEST): {dataset.upper()} ================")
    print(f"OOS window: {oos_dates[0].date()} to {oos_dates[-1].date()} ({len(oos_dates)} days)")

    test_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    series_frames: list[pd.DataFrame] = []

    for scale in scales:
        for fam in families:
            z_sim = _simulate_innovations(
                scale=scale,
                family=fam,
                assets=assets,
                copula_models=copula_models,
                evt_params=evt_params,
                n_sim=N_SIM,
                rng=rng,
            )

            # Time-varying portfolio return scenarios: r_{t,s} = sum_j w_j * sigma_{t,j} * z_{s,j}
            sim_port = (oos_vol * weights) @ z_sim.T

            for alpha in ALPHAS:
                losses_sim = -sim_port
                var_t = np.quantile(losses_sim, 1.0 - alpha, axis=1)
                cvar_t = np.array(
                    [
                        losses_sim[t, losses_sim[t] >= var_t[t]].mean()
                        if np.any(losses_sim[t] >= var_t[t])
                        else var_t[t]
                        for t in range(len(oos_dates))
                    ]
                )

                realized_loss = -oos_port_ret
                hits = (realized_loss > var_t).astype(int)

                stats_dict = kupiec_christoffersen_tests(hits, alpha)
                mean_var_pct = float(np.mean(var_t) * 100.0)
                mean_cvar_pct = float(np.mean(cvar_t) * 100.0)
                breach_losses = realized_loss[hits == 1]
                mean_tail_loss_pct = float(np.mean(breach_losses) * 100.0) if len(breach_losses) else 0.0

                test_rows.append(
                    {
                        "scale": scale,
                        "family": fam,
                        "alpha": alpha,
                        **stats_dict,
                        "mean_var_pct": round(mean_var_pct, 2),
                        "mean_cvar_pct": round(mean_cvar_pct, 2),
                        "mean_breach_loss_pct": round(mean_tail_loss_pct, 2),
                    }
                )

                if alpha == 0.05:
                    summary_rows.append(
                        {
                            "scale": scale,
                            "family": fam,
                            "var95_pct": round(mean_var_pct, 2),
                            "cvar95_pct": round(mean_cvar_pct, 2),
                            "breaches_95": stats_dict["n_breaches"],
                            "p_uc_95": stats_dict["p_uc"],
                            "p_ind_95": stats_dict["p_ind"],
                        }
                    )

                series_frames.append(
                    pd.DataFrame(
                        {
                            "date": oos_dates,
                            "scale": scale,
                            "family": fam,
                            "alpha": alpha,
                            "realized_loss": realized_loss,
                            "var": var_t,
                            "cvar": cvar_t,
                            "breach": hits.astype(bool),
                        }
                    )
                )

    tests_df = pd.DataFrame(test_rows)
    summary_df = pd.DataFrame(summary_rows)
    var_series_df = pd.concat(series_frames, ignore_index=True)

    tests_df.to_csv(art_path / f"stage4_{dataset}_backtest_tests.csv", index=False)
    summary_df.to_csv(art_path / f"stage4_{dataset}_var_summary.csv", index=False)
    var_series_df.to_parquet(proc_path / f"{dataset}_var_series.parquet", index=False)

    print("\n--- Kupiec POF & Christoffersen Independence Backtest ---")
    print(tests_df.to_string(index=False))


if __name__ == "__main__":
    for ds in ("synthetic", "market"):
        run_stage4(ds)
