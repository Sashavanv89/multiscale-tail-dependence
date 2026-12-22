"""
src/stage3_copulas.py
Stage 3: Multi-Scale Copula Shootout (Gaussian, Student-t, Clayton, Gumbel, R-Vine)
and Pairwise Tail Dependence Matrix.

Highlights the Bernstein / Laplace-transform connection for Archimedean copulas:
  - Clayton: psi(s) = (1 + s)^(-1/theta)  <-> Gamma(1/theta, 1) frailty
  - Gumbel:  psi(s) = exp(-s^(1/theta))   <-> positive (1/theta)-stable frailty

Outputs:
  - data/processed/{dataset}_copula_models.json
  - artifacts/stage3_{dataset}_copula_shootout.csv
  - artifacts/stage3_{dataset}_pairwise_tail_dep.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyvinecopulib as pv
from scipy import optimize, special, stats

SCALES = ["raw_z", "HF", "MF", "LF"]
CLIP_EPS = 1e-6


def _to_corr(mat: np.ndarray) -> np.ndarray:
    """Project symmetric matrix to a valid unit-diagonal positive-definite correlation matrix."""
    d = np.sqrt(np.diag(mat))
    corr = mat / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-6)
    corr = (eigvecs * eigvals) @ eigvecs.T
    d2 = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d2, d2)
    np.fill_diagonal(corr, 1.0)
    return corr


def fit_gaussian_4d(u: np.ndarray) -> dict[str, Any]:
    """Fit 4D Gaussian copula via normal scores MLE."""
    n, d = u.shape
    z = stats.norm.ppf(np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS))
    corr = _to_corr(np.corrcoef(z, rowvar=False))
    sign, logdet = np.linalg.slogdet(corr)
    if sign <= 0:
        raise ValueError("Gaussian copula correlation matrix not positive definite.")
    inv_corr = np.linalg.inv(corr)
    quad = np.einsum("ij,jk,ik->i", z, inv_corr - np.eye(d), z)
    ll = float(-0.5 * n * logdet - 0.5 * np.sum(quad))
    k = d * (d - 1) // 2
    return {
        "family": "Gaussian_4D",
        "loglik": ll,
        "aic": float(2 * k - 2 * ll),
        "bic": float(k * np.log(n) - 2 * ll),
        "n_params": k,
        "corr": corr.tolist(),
        "mean_rho": float(np.mean(corr[np.triu_indices(d, 1)])),
        "lambda_L": 0.0,
        "lambda_U": 0.0,
    }


def fit_student_t_4d(u: np.ndarray) -> dict[str, Any]:
    """Fit 4D Student-t copula via profile MLE over degrees of freedom nu."""
    n, d = u.shape
    u_c = np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS)

    # Kendall's tau -> robust correlation initializer: rho = sin(pi/2 * tau)
    corr_init = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            tau = stats.kendalltau(u_c[:, i], u_c[:, j]).statistic
            rho = np.sin(0.5 * np.pi * np.clip(tau, -0.98, 0.98))
            corr_init[i, j] = corr_init[j, i] = rho
    corr = _to_corr(corr_init)
    _, logdet = np.linalg.slogdet(corr)
    inv_corr = np.linalg.inv(corr)

    def neg_ll(nu: float) -> float:
        t_val = stats.t.ppf(u_c, df=nu)
        quad = np.einsum("ij,jk,ik->i", t_val, inv_corr, t_val)
        c_joint = (
            special.gammaln((nu + d) / 2.0)
            - special.gammaln(nu / 2.0)
            - 0.5 * logdet
            - 0.5 * d * np.log(nu * np.pi)
            - 0.5 * (nu + d) * np.log1p(quad / nu)
        )
        c_marg = np.sum(stats.t.logpdf(t_val, df=nu), axis=1)
        return float(-np.sum(c_joint - c_marg))

    res = optimize.minimize_scalar(neg_ll, bounds=(2.1, 60.0), method="bounded")
    nu_hat = float(res.x)
    ll = float(-res.fun)
    k = d * (d - 1) // 2 + 1

    off_diag = corr[np.triu_indices(d, 1)]
    mean_rho = float(np.mean(off_diag))
    # Average pairwise symmetric tail dependence implied by Student-t
    lam_pairs = [
        2.0 * stats.t.cdf(-np.sqrt((nu_hat + 1.0) * (1.0 - r) / (1.0 + r)), df=nu_hat + 1.0)
        for r in off_diag
    ]
    lam_avg = float(np.mean(lam_pairs))

    return {
        "family": "StudentT_4D",
        "loglik": ll,
        "aic": float(2 * k - 2 * ll),
        "bic": float(k * np.log(n) - 2 * ll),
        "n_params": k,
        "nu": nu_hat,
        "corr": corr.tolist(),
        "mean_rho": mean_rho,
        "lambda_L": lam_avg,
        "lambda_U": lam_avg,
    }


def fit_clayton_4d(u: np.ndarray) -> dict[str, Any]:
    """
    Fit 4D exchangeable Clayton copula via exact MLE.
    Laplace generator: psi(s) = (1 + s)^(-1/theta) [Gamma(1/theta, 1) frailty].
    """
    n, d = u.shape
    u_c = np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS)
    log_u = np.log(u_c)

    def neg_ll(theta: float) -> float:
        if theta <= 1e-5:
            return 1e12
        log_pref = sum(np.log(1.0 + k * theta) for k in range(d))
        s = np.sum(u_c ** (-theta), axis=1) - d + 1.0
        if np.any(s <= 0):
            return 1e12
        ll_i = log_pref - (theta + 1.0) * np.sum(log_u, axis=1) - (d + 1.0 / theta) * np.log(s)
        val = float(-np.sum(ll_i))
        return val if np.isfinite(val) else 1e12

    res = optimize.minimize_scalar(neg_ll, bounds=(1e-4, 25.0), method="bounded")
    theta_hat = float(res.x)
    ll = float(-res.fun)
    k = 1
    lam_l = float(2.0 ** (-1.0 / theta_hat)) if theta_hat > 1e-4 else 0.0

    return {
        "family": "Clayton_4D",
        "loglik": ll,
        "aic": float(2 * k - 2 * ll),
        "bic": float(k * np.log(n) - 2 * ll),
        "n_params": k,
        "theta": theta_hat,
        "lambda_L": lam_l,
        "lambda_U": 0.0,
    }


def _gumbel_poly_coeffs(d: int, alpha: float) -> np.ndarray:
    """
    Exact polynomial coefficients P_d(t) = sum_{m=1}^d c_m t^m for the d-th derivative
    of the Gumbel Laplace generator psi(s) = exp(-s^alpha):
      psi^(d)(s) = (-1)^d * s^(-d) * exp(-t) * P_d(t),  t = s^alpha.
    """
    c = np.zeros(d + 1, dtype=float)
    c[1] = alpha
    for k in range(1, d):
        c_next = np.zeros(d + 1, dtype=float)
        for m in range(1, k + 1):
            c_next[m] += (k - alpha * m) * c[m]
            c_next[m + 1] += alpha * c[m]
        c = c_next
    return c


def fit_gumbel_4d(u: np.ndarray) -> dict[str, Any]:
    """
    Fit 4D exchangeable Gumbel copula via exact MLE.
    Laplace generator: psi(s) = exp(-s^(1/theta)) [positive (1/theta)-stable frailty].
    """
    n, d = u.shape
    u_c = np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS)
    neg_log_u = -np.log(u_c)
    log_neg_log_u = np.log(neg_log_u)

    def neg_ll(theta: float) -> float:
        if theta < 1.0:
            return 1e12
        alpha = 1.0 / theta
        s = np.sum(neg_log_u**theta, axis=1)
        t = s**alpha
        coeffs = _gumbel_poly_coeffs(d, alpha)
        poly_val = np.zeros(n, dtype=float)
        for m in range(1, d + 1):
            poly_val += coeffs[m] * (t**m)
        if np.any(poly_val <= 0):
            return 1e12

        log_psi_d = -d * np.log(s) - t + np.log(poly_val)
        log_jac = d * np.log(theta) + (theta - 1.0) * np.sum(log_neg_log_u, axis=1) + np.sum(neg_log_u, axis=1)
        val = float(-np.sum(log_psi_d + log_jac))
        return val if np.isfinite(val) else 1e12

    res = optimize.minimize_scalar(neg_ll, bounds=(1.0001, 20.0), method="bounded")
    theta_hat = float(res.x)
    ll = float(-res.fun)
    k = 1
    lam_u = float(2.0 - 2.0 ** (1.0 / theta_hat))

    return {
        "family": "Gumbel_4D",
        "loglik": ll,
        "aic": float(2 * k - 2 * ll),
        "bic": float(k * np.log(n) - 2 * ll),
        "n_params": k,
        "theta": theta_hat,
        "lambda_L": 0.0,
        "lambda_U": lam_u,
    }


def fit_rvine_4d(u: np.ndarray) -> dict[str, Any]:
    """Fit 4D Regular Vine (R-Vine) via pyvinecopulib allowing pair-specific families."""
    u_c = np.ascontiguousarray(np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS), dtype=float)
    controls = pv.FitControlsVinecop(
        family_set=[
            pv.BicopFamily.indep,
            pv.BicopFamily.gaussian,
            pv.BicopFamily.student,
            pv.BicopFamily.clayton,
            pv.BicopFamily.gumbel,
            pv.BicopFamily.frank,
        ]
    )
    vine = pv.Vinecop.from_data(u_c, controls=controls)
    ll = float(vine.loglik(u_c))
    aic = float(vine.aic(u_c))
    bic = float(vine.bic(u_c))

    # Estimate R-Vine implied average pairwise tail dependence via 50k simulation at q = 0.02
    sim = vine.sample(50000, seeds=[101, 202, 303, 404])
    q = 0.02
    d = u.shape[1]
    lam_l_list, lam_u_list = [], []
    for i in range(d):
        for j in range(i + 1, d):
            lam_l_list.append(np.mean((sim[:, i] < q) & (sim[:, j] < q)) / q)
            lam_u_list.append(np.mean((sim[:, i] > 1 - q) & (sim[:, j] > 1 - q)) / q)

    return {
        "family": "RVine_4D",
        "loglik": ll,
        "aic": aic,
        "bic": bic,
        "n_params": int(round(vine.npars)),
        "lambda_L": float(np.mean(lam_l_list)),
        "lambda_U": float(np.mean(lam_u_list)),
        "vine_json": vine.to_json(),
    }


def compute_pairwise_tail_dependence(
    u_df: pd.DataFrame, assets: list[str], scale: str, q_emp: float = 0.05
) -> list[dict[str, float | str]]:
    """Compute pairwise Kendall's tau, empirical 5% tail dependence, and best-fit Bicop."""
    rows: list[dict[str, float | str]] = []
    controls = pv.FitControlsBicop(
        family_set=[
            pv.BicopFamily.gaussian,
            pv.BicopFamily.student,
            pv.BicopFamily.clayton,
            pv.BicopFamily.gumbel,
            pv.BicopFamily.frank,
        ]
    )

    for i in range(len(assets)):
        for j in range(i + 1, len(assets)):
            a1, a2 = assets[i], assets[j]
            pair_u = np.ascontiguousarray(
                np.clip(u_df[[a1, a2]].to_numpy(dtype=float), CLIP_EPS, 1.0 - CLIP_EPS)
            )
            tau = float(stats.kendalltau(pair_u[:, 0], pair_u[:, 1]).statistic)
            emp_lam_l = float(np.mean((pair_u[:, 0] < q_emp) & (pair_u[:, 1] < q_emp)) / q_emp)
            emp_lam_u = float(np.mean((pair_u[:, 0] > 1 - q_emp) & (pair_u[:, 1] > 1 - q_emp)) / q_emp)

            bicop = pv.Bicop.from_data(pair_u, controls=controls)
            fam_str = f"{bicop.family.name}_rot{bicop.rotation}"

            rows.append(
                {
                    "scale": scale,
                    "pair": f"{a1}-{a2}",
                    "kendall_tau": round(tau, 3),
                    "emp_lambda_L_5pct": round(emp_lam_l, 3),
                    "emp_lambda_U_5pct": round(emp_lam_u, 3),
                    "asym_L_minus_U": round(emp_lam_l - emp_lam_u, 3),
                    "best_bicop": fam_str,
                    "bicop_aic": round(float(bicop.aic(pair_u)), 1),
                }
            )
    return rows


def run_stage3(
    dataset: str,
    proc_dir: Path | str = "data/processed",
    art_dir: Path | str = "artifacts",
) -> None:
    """Run Stage 3 multi-scale copula shootout and pairwise tail dependence analysis."""
    proc_path = Path(proc_dir)
    art_path = Path(art_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    u_file = proc_path / f"{dataset}_pseudo_uniforms.parquet"
    if not u_file.exists():
        raise FileNotFoundError(f"Missing {u_file}. Run src/stage2_evt_marginals.py first.")

    pseudo_df = pd.read_parquet(u_file)
    assets = [c for c in pseudo_df.columns if c not in ("date", "scale")]

    print(f"\n================ STAGE 3 (COPULA SHOOTOUT): {dataset.upper()} ================")

    shootout_rows: list[dict[str, float | int | str]] = []
    pairwise_rows: list[dict[str, float | str]] = []
    saved_models: dict[str, dict[str, Any]] = {}

    for scale in SCALES:
        sub = pseudo_df[pseudo_df["scale"] == scale].sort_values("date")
        u_mat = sub[assets].to_numpy(dtype=float, copy=True)

        models = {
            "Gaussian_4D": fit_gaussian_4d(u_mat),
            "StudentT_4D": fit_student_t_4d(u_mat),
            "Clayton_4D": fit_clayton_4d(u_mat),
            "Gumbel_4D": fit_gumbel_4d(u_mat),
            "RVine_4D": fit_rvine_4d(u_mat),
        }
        saved_models[scale] = models

        for m in models.values():
            shootout_rows.append(
                {
                    "scale": scale,
                    "family": m["family"],
                    "loglik": round(m["loglik"], 1),
                    "aic": round(m["aic"], 1),
                    "bic": round(m["bic"], 1),
                    "n_params": m["n_params"],
                    "lambda_L": round(m["lambda_L"], 3),
                    "lambda_U": round(m["lambda_U"], 3),
                }
            )

        pairwise_rows.extend(compute_pairwise_tail_dependence(sub, assets, scale))

    shootout_df = pd.DataFrame(shootout_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)

    (proc_path / f"{dataset}_copula_models.json").write_text(json.dumps(saved_models, indent=2))
    shootout_df.to_csv(art_path / f"stage3_{dataset}_copula_shootout.csv", index=False)
    pairwise_df.to_csv(art_path / f"stage3_{dataset}_pairwise_tail_dep.csv", index=False)

    print("\n--- 4D Copula Shootout (Lower AIC / BIC = Better Fit) ---")
    print(shootout_df.to_string(index=False))

    print("\n--- Pairwise Multi-Scale Tail Dependence (Empirical 5% + Best Bivariate Copula) ---")
    print(pairwise_df.to_string(index=False))


if __name__ == "__main__":
    for ds in ("synthetic", "market"):
        run_stage3(ds)

