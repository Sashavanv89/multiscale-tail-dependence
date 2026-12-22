"""
src/stage2_evt_marginals.py
Stage 2: Semi-Parametric EVT Marginals (ECDF Interior + GPD Tails) & Pseudo-Uniforms.

For each dataset ('synthetic' and 'market'), each scale ('raw_z', 'HF', 'MF', 'LF'),
and each asset:
  1. Filter to strictly interior observations (boundary_flag == False) to avoid
     wavelet edge distortion in tail estimates.
  2. Fit Generalized Pareto Distribution (GPD) via Peaks-Over-Threshold (POT) MLE
     to the lower tail (q_tail = 0.10) and upper tail (1 - q_tail = 0.90).
  3. Stitch GPD tails to a continuous rank-interpolated empirical CDF in the interior,
     mapping observations to pseudo-uniforms u in (0, 1).
  4. Export Mean Residual Life (MRL) and parameter stability diagnostics across
     candidate tail quantiles (0.04 to 0.20) to justify threshold selection.

Outputs:
  - data/processed/{dataset}_pseudo_uniforms.parquet
  - data/processed/{dataset}_evt_params.json
  - artifacts/stage2_{dataset}_evt_summary.csv
  - artifacts/stage2_{dataset}_threshold_diagnostics.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SCALES = ["raw_z", "HF", "MF", "LF"]
Q_TAIL = 0.10  # 10% lower and 10% upper POT thresholds (~388-456 tail obs per scale)
CLIP_EPS = 1e-6


def fit_semi_parametric_evt(
    x: np.ndarray, q_tail: float = Q_TAIL
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Fit semi-parametric EVT marginal (GPD lower/upper tails + ECDF interior)
    and return (pseudo_uniforms, params_dict).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)

    u_lower = float(np.quantile(x, q_tail))
    u_upper = float(np.quantile(x, 1.0 - q_tail))

    exc_lower = u_lower - x[x < u_lower]
    exc_upper = x[x > u_upper] - u_upper

    p_lower = float(len(exc_lower) / n)
    p_upper = float(len(exc_upper) / n)

    # Fit GPD via MLE with fixed loc=0 on positive exceedances
    xi_l, _, beta_l = stats.genpareto.fit(exc_lower, floc=0.0)
    xi_u, _, beta_u = stats.genpareto.fit(exc_upper, floc=0.0)

    # KS goodness-of-fit p-values on the fitted GPD tails
    ks_p_l = float(stats.kstest(exc_lower, "genpareto", args=(xi_l, 0.0, beta_l)).pvalue)
    ks_p_u = float(stats.kstest(exc_upper, "genpareto", args=(xi_u, 0.0, beta_u)).pvalue)

    # Empirical CDF grid for smooth interior interpolation
    x_sorted = np.sort(x)
    ecdf_probs = (np.arange(1, n + 1) - 0.5) / n

    # Transform x -> u in (0, 1)
    u = np.empty(n, dtype=float)
    mask_l = x < u_lower
    mask_u = x > u_upper
    mask_mid = ~(mask_l | mask_u)

    # Lower tail: F(x) = p_lower * (1 - G_L(u_lower - x))
    u[mask_l] = p_lower * (1.0 - stats.genpareto.cdf(u_lower - x[mask_l], c=xi_l, loc=0.0, scale=beta_l))
    # Upper tail: F(x) = 1 - p_upper * (1 - G_U(x - u_upper))
    u[mask_u] = 1.0 - p_upper * (1.0 - stats.genpareto.cdf(x[mask_u] - u_upper, c=xi_u, loc=0.0, scale=beta_u))
    # Interior: continuous empirical CDF
    u[mask_mid] = np.interp(x[mask_mid], x_sorted, ecdf_probs)

    u = np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS)

    # Store compact 201-point interior quantile grid for exact Stage 4 inversion
    grid_probs = np.linspace(p_lower, 1.0 - p_upper, 201)
    grid_vals = np.quantile(x, grid_probs)

    params: dict[str, Any] = {
        "n_obs": int(n),
        "q_tail": float(q_tail),
        "u_lower": u_lower,
        "p_lower": p_lower,
        "n_exc_lower": int(len(exc_lower)),
        "xi_lower": float(xi_l),
        "beta_lower": float(beta_l),
        "ks_p_lower": ks_p_l,
        "u_upper": u_upper,
        "p_upper": p_upper,
        "n_exc_upper": int(len(exc_upper)),
        "xi_upper": float(xi_u),
        "beta_upper": float(beta_u),
        "ks_p_upper": ks_p_u,
        "interior_grid_p": [float(v) for v in grid_probs],
        "interior_grid_x": [float(v) for v in grid_vals],
    }
    return u, params


def inverse_evt_cdf(u: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Invert semi-parametric EVT marginal F^{-1}(u) for Stage 4 Monte Carlo simulation."""
    u = np.clip(np.asarray(u, dtype=float), CLIP_EPS, 1.0 - CLIP_EPS)
    out = np.empty_like(u)

    p_l = params["p_lower"]
    p_u = params["p_upper"]

    mask_l = u < p_l
    mask_u = u > (1.0 - p_u)
    mask_mid = ~(mask_l | mask_u)

    if np.any(mask_l):
        q_l = 1.0 - (u[mask_l] / p_l)
        exc_l = stats.genpareto.ppf(q_l, c=params["xi_lower"], loc=0.0, scale=params["beta_lower"])
        out[mask_l] = params["u_lower"] - exc_l

    if np.any(mask_u):
        q_u = 1.0 - ((1.0 - u[mask_u]) / p_u)
        exc_u = stats.genpareto.ppf(q_u, c=params["xi_upper"], loc=0.0, scale=params["beta_upper"])
        out[mask_u] = params["u_upper"] + exc_u

    if np.any(mask_mid):
        out[mask_mid] = np.interp(
            u[mask_mid],
            np.asarray(params["interior_grid_p"], dtype=float),
            np.asarray(params["interior_grid_x"], dtype=float),
        )

    return out


def compute_threshold_diagnostics(
    x: np.ndarray,
    asset: str,
    scale: str,
    tail_grid: tuple[float, ...] = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20),
) -> list[dict[str, float | int | str]]:
    """Compute Mean Residual Life (MRL) and GPD parameter stability across candidate thresholds."""
    x = np.asarray(x, dtype=float)
    rows: list[dict[str, float | int | str]] = []

    for q in tail_grid:
        for side in ("lower", "upper"):
            if side == "lower":
                thr = float(np.quantile(x, q))
                exc = thr - x[x < thr]
            else:
                thr = float(np.quantile(x, 1.0 - q))
                exc = x[x > thr] - thr

            xi, _, beta = stats.genpareto.fit(exc, floc=0.0)
            # Modified scale beta* = beta - xi * |thr| should be roughly constant above valid threshold
            beta_mod = float(beta - xi * abs(thr))
            mrl = float(np.mean(exc))
            mrl_se = float(np.std(exc, ddof=1) / np.sqrt(len(exc)))

            rows.append(
                {
                    "scale": scale,
                    "asset": asset,
                    "tail": side,
                    "q_tail": q,
                    "threshold": round(thr, 4),
                    "n_exc": int(len(exc)),
                    "mrl_mean": round(mrl, 4),
                    "mrl_se": round(mrl_se, 4),
                    "xi": round(float(xi), 4),
                    "beta": round(float(beta), 4),
                    "beta_modified": round(beta_mod, 4),
                }
            )
    return rows


def run_stage2(
    dataset: str,
    proc_dir: Path | str = "data/processed",
    art_dir: Path | str = "artifacts",
) -> None:
    """Run Stage 2 EVT marginal fitting and pseudo-uniform transformation."""
    proc_path = Path(proc_dir)
    art_path = Path(art_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    bands_file = proc_path / f"{dataset}_wavelet_bands.parquet"
    if not bands_file.exists():
        raise FileNotFoundError(f"Missing {bands_file}. Run src/stage1_garch_wavelets.py first.")

    bands_df = pd.read_parquet(bands_file)
    interior = bands_df[~bands_df["boundary_flag"]].copy()
    assets = list(interior["asset"].unique())

    print(f"\n================ STAGE 2 (EVT MARGINALS): {dataset.upper()} ================")
    print(f"Interior observations per asset: {len(interior) // len(assets)} | Tail cutoff: {int(Q_TAIL*100)}%")

    pseudo_frames: list[pd.DataFrame] = []
    evt_params_all: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, float | int | str]] = []
    diag_rows: list[dict[str, float | int | str]] = []

    for scale in SCALES:
        evt_params_all[scale] = {}
        wide = interior.pivot(index="date", columns="asset", values=scale)[assets].sort_index()
        u_df = pd.DataFrame(index=wide.index)

        for asset in assets:
            x = wide[asset].to_numpy(dtype=float, copy=True)
            u, params = fit_semi_parametric_evt(x, q_tail=Q_TAIL)
            u_df[asset] = u
            evt_params_all[scale][asset] = params

            summary_rows.append(
                {
                    "scale": scale,
                    "asset": asset,
                    "n_obs": params["n_obs"],
                    "u_lower": round(params["u_lower"], 3),
                    "xi_lower": round(params["xi_lower"], 3),
                    "ks_p_lower": round(params["ks_p_lower"], 3),
                    "u_upper": round(params["u_upper"], 3),
                    "xi_upper": round(params["xi_upper"], 3),
                    "ks_p_upper": round(params["ks_p_upper"], 3),
                    "u_mean": round(float(np.mean(u)), 4),
                    "u_std": round(float(np.std(u, ddof=1)), 4),
                }
            )
            diag_rows.extend(compute_threshold_diagnostics(x, asset=asset, scale=scale))

        u_df = u_df.reset_index()
        u_df.insert(1, "scale", scale)
        pseudo_frames.append(u_df)

    pseudo_df = pd.concat(pseudo_frames, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    diag_df = pd.DataFrame(diag_rows)

    pseudo_df.to_parquet(proc_path / f"{dataset}_pseudo_uniforms.parquet", index=False)
    (proc_path / f"{dataset}_evt_params.json").write_text(json.dumps(evt_params_all, indent=2))
    summary_df.to_csv(art_path / f"stage2_{dataset}_evt_summary.csv", index=False)
    diag_df.to_csv(art_path / f"stage2_{dataset}_threshold_diagnostics.csv", index=False)

    print("\n--- Semi-Parametric EVT Summary (GPD Shape xi & KS p-values) ---")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    for ds in ("synthetic", "market"):
        run_stage2(ds)
