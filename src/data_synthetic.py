"""
src/data_synthetic.py
Generates a 4-asset synthetic daily return panel (T = 4,096 = 2^12) with KNOWN
multi-scale tail dependence and GARCH(1,1) volatility clustering.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ASSETS = ["Asset_1", "Asset_2", "Asset_3", "Asset_4"]


def _sample_clayton(n: int, d: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    """Exact d-dimensional exchangeable Clayton copula via Gamma frailty / Laplace transform."""
    if theta <= 0:
        raise ValueError("Clayton theta must be strictly positive.")
    v = rng.gamma(shape=1.0 / theta, scale=1.0, size=(n, 1))
    e = rng.exponential(scale=1.0, size=(n, d))
    return (1.0 + e / v) ** (-1.0 / theta)


def _sample_student_t(
    n: int, corr: np.ndarray, df: float, rng: np.random.Generator
) -> np.ndarray:
    """Multivariate Student-t copula mapped to uniform [0, 1]^d marginals."""
    d = corr.shape[0]
    z = rng.multivariate_normal(np.zeros(d), corr, size=n)
    chi2 = rng.chisquare(df=df, size=(n, 1))
    t_draws = z / np.sqrt(chi2 / df)
    return stats.t.cdf(t_draws, df=df)


def _sample_gaussian(n: int, corr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Multivariate Gaussian copula mapped to uniform [0, 1]^d marginals."""
    d = corr.shape[0]
    z = rng.multivariate_normal(np.zeros(d), corr, size=n)
    return stats.norm.cdf(z)


def _smooth_series(x: np.ndarray, window: int) -> np.ndarray:
    """Zero-phase symmetric moving average to place draws into slower frequency bands."""
    kernel = np.ones(window) / window
    padded = np.pad(x, (window // 2, window // 2), mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")[: len(x)]
    return (smoothed - smoothed.mean()) / smoothed.std(ddof=1)


def _apply_garch11(
    z: np.ndarray, omega: float, alpha: float, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Wrap standardized innovations z into GARCH(1,1) returns and conditional vols."""
    n = len(z)
    sigma2 = np.empty(n)
    eps = np.empty(n)
    sigma2[0] = omega / (1.0 - alpha - beta)
    eps[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * z[t]
    return eps, np.sqrt(sigma2)


def generate_synthetic_panel(
    n_obs: int = 4096,
    seed: int = 42,
    out_dir: Path | str = "data/processed",
) -> pd.DataFrame:
    """Generate and persist the 4-asset multi-scale synthetic daily return panel."""
    rng = np.random.default_rng(seed)
    d = len(ASSETS)

    clayton_theta = 2.5
    t_df = 4.0
    t_rho = 0.55
    g_rho = 0.45

    corr_t = np.full((d, d), t_rho)
    np.fill_diagonal(corr_t, 1.0)

    corr_g = np.full((d, d), g_rho)
    np.fill_diagonal(corr_g, 1.0)

    u_hf = np.clip(_sample_clayton(n_obs, d, clayton_theta, rng), 1e-6, 1 - 1e-6)
    u_mf = np.clip(_sample_student_t(n_obs, corr_t, t_df, rng), 1e-6, 1 - 1e-6)
    u_lf = np.clip(_sample_gaussian(n_obs, corr_g, rng), 1e-6, 1 - 1e-6)

    z_hf = stats.norm.ppf(u_hf)
    z_mf = stats.norm.ppf(u_mf)
    z_lf = stats.norm.ppf(u_lf)

    z_mf_smooth = np.column_stack([_smooth_series(z_mf[:, j], window=11) for j in range(d)])
    z_lf_smooth = np.column_stack([_smooth_series(z_lf[:, j], window=45) for j in range(d)])

    z_combined = 0.65 * z_hf + 0.55 * z_mf_smooth + 0.52 * z_lf_smooth
    z_combined = (z_combined - z_combined.mean(axis=0)) / z_combined.std(axis=0, ddof=1)

    garch_params = [
        (1.5e-6, 0.08, 0.90),
        (2.0e-6, 0.09, 0.89),
        (1.0e-6, 0.06, 0.92),
        (1.8e-6, 0.07, 0.91),
    ]
    returns = np.empty((n_obs, d))
    for j, (omega, alpha, beta) in enumerate(garch_params):
        eps, _ = _apply_garch11(z_combined[:, j], omega, alpha, beta)
        returns[:, j] = eps

    dates = pd.bdate_range(end="2026-12-18", periods=n_obs)
    df = pd.DataFrame(returns, index=dates, columns=ASSETS)
    df.index.name = "date"

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path / "synthetic_returns.parquet")

    lambda_l_clayton = 2.0 ** (-1.0 / clayton_theta)
    lambda_t = 2.0 * stats.t.cdf(
        -np.sqrt((t_df + 1.0) * (1.0 - t_rho) / (1.0 + t_rho)), df=t_df + 1.0
    )

    truth = {
        "n_obs": n_obs,
        "seed": seed,
        "assets": ASSETS,
        "high_freq": {
            "copula": "clayton",
            "theta": clayton_theta,
            "lambda_L": round(float(lambda_l_clayton), 4),
            "lambda_U": 0.0,
        },
        "med_freq": {
            "copula": "student_t",
            "df": t_df,
            "rho": t_rho,
            "lambda_L": round(float(lambda_t), 4),
            "lambda_U": round(float(lambda_t), 4),
        },
        "low_freq": {
            "copula": "gaussian",
            "rho": g_rho,
            "lambda_L": 0.0,
            "lambda_U": 0.0,
        },
    }
    (out_path / "synthetic_ground_truth.json").write_text(json.dumps(truth, indent=2))
    print(f"[synthetic] Saved {df.shape[0]} x {df.shape[1]} returns -> {out_path}")
    print(f"[synthetic] Ground truth: {json.dumps(truth, indent=2)}")
    return df


if __name__ == "__main__":
    generate_synthetic_panel()
